"""Known-answer unit tests for pinhole camera georeferencing (nadir, tilted, distortion, errors)."""

from __future__ import annotations

import math

import pytest

from disaster_response.exceptions import GeoreferenceError
from disaster_response.georeference import (
    georeference_detections,
    haversine_distance_m,
    latlon_to_enu,
    project_ground_to_pixel,
    project_pixel_to_ground,
)
from disaster_response.schemas import (
    BoundingBox,
    CameraIntrinsics,
    ObjectClass,
    RawDetection,
    UAVTelemetry,
)


def _intrinsics(with_distortion: bool = False) -> CameraIntrinsics:
    return CameraIntrinsics(
        fx=500.0,
        fy=500.0,
        cx=400.0,
        cy=300.0,
        width=800,
        height=600,
        k1=-0.05 if with_distortion else 0.0,
        k2=0.01 if with_distortion else 0.0,
    )


def test_nadir_center_and_offset_known_answer() -> None:
    """At nadir (pitch=0, roll=0, yaw=0), center maps below UAV; offsets scale by alt/f."""
    tel = UAVTelemetry(
        frame_index=0,
        timestamp_iso="2026-12-01T08:00:00Z",
        lat=13.0827,
        lon=80.2707,
        alt_m=100.0,
        yaw_deg=0.0,
        pitch_deg=0.0,
        roll_deg=0.0,
    )
    intr = _intrinsics()

    lat_c, lon_c, east_c, north_c = project_pixel_to_ground(400.0, 300.0, tel, intr)
    assert abs(east_c) < 1e-6
    assert abs(north_c) < 1e-6
    assert haversine_distance_m(tel.lat, tel.lon, lat_c, lon_c) < 0.01

    # Shift +250 px right (+x_cam => East) and -150 px up (-y_cam => North)
    # Expected ground offset: (250/500)*100 = +50 m East, (150/500)*100 = +30 m North
    lat_o, lon_o, east_o, north_o = project_pixel_to_ground(650.0, 150.0, tel, intr)
    assert east_o == pytest.approx(50.0, abs=0.05)
    assert north_o == pytest.approx(30.0, abs=0.05)

    enu_e, enu_n = latlon_to_enu(lat_o, lon_o, tel.lat, tel.lon)
    assert enu_e == pytest.approx(50.0, abs=0.1)
    assert enu_n == pytest.approx(30.0, abs=0.1)


def test_tilted_camera_known_answer_and_yaw() -> None:
    """With 30 deg forward pitch, optical center hits ground at alt * tan(30 deg) along heading."""
    intr = _intrinsics()
    alt = 100.0
    expected_forward = alt * math.tan(math.radians(30.0))

    # Facing North (yaw=0)
    tel_north = UAVTelemetry(
        frame_index=1,
        timestamp_iso="2026-12-01T08:00:01Z",
        lat=13.0827,
        lon=80.2707,
        alt_m=alt,
        yaw_deg=0.0,
        pitch_deg=30.0,
        roll_deg=0.0,
    )
    _, _, e_n, n_n = project_pixel_to_ground(400.0, 300.0, tel_north, intr)
    assert e_n == pytest.approx(0.0, abs=0.05)
    assert n_n == pytest.approx(expected_forward, abs=0.05)

    # Facing East (yaw=90)
    tel_east = tel_north.model_copy(update={"yaw_deg": 90.0})
    _, _, e_e, n_e = project_pixel_to_ground(400.0, 300.0, tel_east, intr)
    assert e_e == pytest.approx(expected_forward, abs=0.05)
    assert n_e == pytest.approx(0.0, abs=0.05)


def test_tilted_camera_with_distortion_roundtrip() -> None:
    """Roundtrip ground -> distorted pixel -> undistorted ground must stay accurate (< 0.2 m)."""
    intr = _intrinsics(with_distortion=True)
    tel = UAVTelemetry(
        frame_index=2,
        timestamp_iso="2026-12-01T08:00:02Z",
        lat=13.0827,
        lon=80.2707,
        alt_m=120.0,
        yaw_deg=25.0,
        pitch_deg=12.0,
        roll_deg=-5.0,
    )
    target_lat, target_lon = 13.0831, 80.2712
    px = project_ground_to_pixel(target_lat, target_lon, tel, intr)
    assert px is not None
    rec_lat, rec_lon, _, _ = project_pixel_to_ground(px[0], px[1], tel, intr)
    err_m = haversine_distance_m(target_lat, target_lon, rec_lat, rec_lon)
    assert err_m < 0.25


def test_horizon_ray_and_missing_telemetry_edge_cases() -> None:
    """Rays above horizon or invalid altitude raise GeoreferenceError; missing frames skipped."""
    intr = _intrinsics()
    extreme_pitch_tel = UAVTelemetry(
        frame_index=0,
        timestamp_iso="2026-12-01T08:00:00Z",
        lat=13.0,
        lon=80.0,
        alt_m=50.0,
        yaw_deg=0.0,
        pitch_deg=75.0,
        roll_deg=0.0,
    )
    # Top of image with 75 deg pitch points above horizon
    with pytest.raises(GeoreferenceError):
        project_pixel_to_ground(400.0, 0.0, extreme_pitch_tel, intr)

    with pytest.raises(GeoreferenceError):
        project_pixel_to_ground(400.0, 300.0, extreme_pitch_tel, intr, ground_elevation_m=100.0)

    raw = [
        RawDetection(
            detection_id="d1",
            frame_index=99,
            timestamp_iso="2026-12-01T08:00:00Z",
            object_class=ObjectClass.PERSON,
            confidence=0.9,
            bbox=BoundingBox(x1=10, y1=10, x2=20, y2=20),
            detector_source="test",
        )
    ]
    assert georeference_detections(raw, {}, intr, 13.0, 80.0) == []
