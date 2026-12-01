"""Pinhole camera georeferencing: undistortion, ray-to-ground intersection, WGS84 conversion."""

from __future__ import annotations

import math
from functools import lru_cache

import cv2
import numpy as np
import numpy.typing as npt
from pyproj import CRS, Transformer

from disaster_response.config import (
    DEFAULT_EARTH_RADIUS_M,
    DEFAULT_GROUND_ELEVATION_M,
    MAX_RAY_SLANT_RANGE_M,
    MIN_NADIR_COSINE,
)
from disaster_response.exceptions import GeoreferenceError
from disaster_response.schemas import (
    CameraIntrinsics,
    DamageLevel,
    GeoreferencedDetection,
    ObjectClass,
    RawDetection,
    UAVTelemetry,
)

# Fixed camera-to-ENU nadir alignment: +x_cam=East, +y_cam=South, +z_cam=Down
_R_NADIR: npt.NDArray[np.float64] = np.array(
    [
        [1.0, 0.0, 0.0],
        [0.0, -1.0, 0.0],
        [0.0, 0.0, -1.0],
    ],
    dtype=np.float64,
)

_DAMAGE_SCORES: dict[DamageLevel, float] = {
    DamageLevel.NONE: 0.0,
    DamageLevel.MINOR: 0.25,
    DamageLevel.MODERATE: 0.55,
    DamageLevel.SEVERE: 0.80,
    DamageLevel.DESTROYED: 1.0,
}

_DEFAULT_CLASS_DAMAGE: dict[ObjectClass, DamageLevel] = {
    ObjectClass.PERSON: DamageLevel.NONE,
    ObjectClass.VEHICLE: DamageLevel.MINOR,
    ObjectClass.BUILDING: DamageLevel.NONE,
    ObjectClass.DAMAGED_BUILDING: DamageLevel.SEVERE,
    ObjectClass.BLOCKED_ROAD: DamageLevel.SEVERE,
    ObjectClass.FLOODED_AREA: DamageLevel.MODERATE,
    ObjectClass.DEBRIS: DamageLevel.MODERATE,
}


@lru_cache(maxsize=64)
def _get_aeqd_transformers(ref_lat: float, ref_lon: float) -> tuple[Transformer, Transformer]:
    """Build cached WGS84 <-> local Azimuthal Equidistant (East/North meters) transformers."""
    wgs84 = CRS.from_epsg(4326)
    local_aeqd = CRS.from_proj4(
        f"+proj=aeqd +lat_0={ref_lat} +lon_0={ref_lon} +datum=WGS84 +units=m +no_defs"
    )
    to_enu = Transformer.from_crs(wgs84, local_aeqd, always_xy=True)
    to_wgs = Transformer.from_crs(local_aeqd, wgs84, always_xy=True)
    return to_enu, to_wgs


def latlon_to_enu(
    lat: float,
    lon: float,
    ref_lat: float,
    ref_lon: float,
) -> tuple[float, float]:
    """Convert WGS84 (lat, lon) into local (east_m, north_m) relative to reference origin."""
    to_enu, _ = _get_aeqd_transformers(round(ref_lat, 6), round(ref_lon, 6))
    east_m, north_m = to_enu.transform(lon, lat)
    return float(east_m), float(north_m)


def enu_to_latlon(
    east_m: float,
    north_m: float,
    ref_lat: float,
    ref_lon: float,
) -> tuple[float, float]:
    """Convert local (east_m, north_m) relative to reference origin into WGS84 (lat, lon)."""
    _, to_wgs = _get_aeqd_transformers(round(ref_lat, 6), round(ref_lon, 6))
    lon, lat = to_wgs.transform(east_m, north_m)
    return float(lat), float(lon)


def haversine_distance_m(lat1: float, lon1: float, lat2: float, lon2: float) -> float:
    """Compute great-circle distance in meters between two WGS84 points."""
    phi1 = math.radians(lat1)
    phi2 = math.radians(lat2)
    dphi = math.radians(lat2 - lat1)
    dlambda = math.radians(lon2 - lon1)
    a = math.sin(dphi / 2.0) ** 2 + math.cos(phi1) * math.cos(phi2) * math.sin(dlambda / 2.0) ** 2
    c = 2.0 * math.atan2(math.sqrt(a), math.sqrt(max(0.0, 1.0 - a)))
    return DEFAULT_EARTH_RADIUS_M * c


def rotation_camera_to_enu(
    yaw_deg: float, pitch_deg: float, roll_deg: float
) -> npt.NDArray[np.float64]:
    """Compute 3x3 rotation matrix mapping OpenCV camera coordinates to local ENU."""
    yaw = math.radians(yaw_deg)
    pitch = math.radians(pitch_deg)
    roll = math.radians(roll_deg)

    # Yaw clockwise from North corresponds to -yaw rotation around ENU Up axis
    cy, sy = math.cos(-yaw), math.sin(-yaw)
    r_yaw = np.array(
        [
            [cy, -sy, 0.0],
            [sy, cy, 0.0],
            [0.0, 0.0, 1.0],
        ],
        dtype=np.float64,
    )

    # Pitch forward along camera heading (around camera +x)
    cp, sp = math.cos(pitch), math.sin(pitch)
    r_pitch = np.array(
        [
            [1.0, 0.0, 0.0],
            [0.0, cp, -sp],
            [0.0, sp, cp],
        ],
        dtype=np.float64,
    )

    # Roll right (around camera +y)
    cr, sr = math.cos(roll), math.sin(roll)
    r_roll = np.array(
        [
            [cr, 0.0, sr],
            [0.0, 1.0, 0.0],
            [-sr, 0.0, cr],
        ],
        dtype=np.float64,
    )

    return np.asarray(r_yaw @ _R_NADIR @ r_pitch @ r_roll, dtype=np.float64)


def undistort_pixel_to_ray(
    pixel_x: float,
    pixel_y: float,
    intrinsics: CameraIntrinsics,
) -> npt.NDArray[np.float64]:
    """Undistort image pixel (u, v) and return normalized camera-frame direction ray."""
    camera_matrix = np.array(
        [
            [intrinsics.fx, 0.0, intrinsics.cx],
            [0.0, intrinsics.fy, intrinsics.cy],
            [0.0, 0.0, 1.0],
        ],
        dtype=np.float64,
    )
    dist_coeffs = np.array(
        [intrinsics.k1, intrinsics.k2, intrinsics.p1, intrinsics.p2, intrinsics.k3],
        dtype=np.float64,
    )
    pts = np.array([[[pixel_x, pixel_y]]], dtype=np.float64)
    undistorted = cv2.undistortPoints(pts, camera_matrix, dist_coeffs)
    xn = float(undistorted[0, 0, 0])
    yn = float(undistorted[0, 0, 1])
    ray = np.array([xn, yn, 1.0], dtype=np.float64)
    norm = float(np.linalg.norm(ray))
    if norm <= 0.0:
        raise GeoreferenceError("Degenerate camera ray")
    return np.asarray(ray / norm, dtype=np.float64)


def project_pixel_to_ground(
    pixel_x: float,
    pixel_y: float,
    telemetry: UAVTelemetry,
    intrinsics: CameraIntrinsics,
    ground_elevation_m: float = DEFAULT_GROUND_ELEVATION_M,
) -> tuple[float, float, float, float]:
    """Intersect camera pixel ray with flat ground plane and return (lat, lon, east_m, north_m)."""
    if telemetry.alt_m <= ground_elevation_m:
        raise GeoreferenceError("UAV altitude must be above ground elevation")

    ray_cam = undistort_pixel_to_ray(pixel_x, pixel_y, intrinsics)
    rot = rotation_camera_to_enu(telemetry.yaw_deg, telemetry.pitch_deg, telemetry.roll_deg)
    ray_enu = rot @ ray_cam

    # Ray must point downward (ray_enu[2] < 0) to intersect ground plane z = ground_elevation_m
    if ray_enu[2] >= -MIN_NADIR_COSINE:
        raise GeoreferenceError(
            "Camera ray points at or above horizon; cannot intersect ground plane safely"
        )

    height_above_ground = telemetry.alt_m - ground_elevation_m
    scale = height_above_ground / (-float(ray_enu[2]))
    if scale > MAX_RAY_SLANT_RANGE_M:
        raise GeoreferenceError("Ground intersection exceeds maximum slant range limit")

    east_m = float(ray_enu[0] * scale)
    north_m = float(ray_enu[1] * scale)
    lat, lon = enu_to_latlon(east_m, north_m, telemetry.lat, telemetry.lon)
    return lat, lon, east_m, north_m


def project_ground_to_pixel(
    target_lat: float,
    target_lon: float,
    telemetry: UAVTelemetry,
    intrinsics: CameraIntrinsics,
    ground_elevation_m: float = DEFAULT_GROUND_ELEVATION_M,
) -> tuple[float, float] | None:
    """Project WGS84 ground point into image pixel coordinates (or None if behind camera)."""
    east_m, north_m = latlon_to_enu(target_lat, target_lon, telemetry.lat, telemetry.lon)
    vec_enu = np.array([east_m, north_m, ground_elevation_m - telemetry.alt_m], dtype=np.float64)
    rot = rotation_camera_to_enu(telemetry.yaw_deg, telemetry.pitch_deg, telemetry.roll_deg)
    vec_cam = rot.T @ vec_enu
    if vec_cam[2] <= 0.1:
        return None

    rvec = np.zeros((3, 1), dtype=np.float64)
    tvec = np.zeros((3, 1), dtype=np.float64)
    camera_matrix = np.array(
        [
            [intrinsics.fx, 0.0, intrinsics.cx],
            [0.0, intrinsics.fy, intrinsics.cy],
            [0.0, 0.0, 1.0],
        ],
        dtype=np.float64,
    )
    dist_coeffs = np.array(
        [intrinsics.k1, intrinsics.k2, intrinsics.p1, intrinsics.p2, intrinsics.k3],
        dtype=np.float64,
    )
    pts_3d = vec_cam.reshape(1, 1, 3)
    projected, _ = cv2.projectPoints(pts_3d, rvec, tvec, camera_matrix, dist_coeffs)
    u = float(projected[0, 0, 0])
    v = float(projected[0, 0, 1])
    return u, v


def georeference_detections(
    detections: list[RawDetection],
    telemetry_by_frame: dict[int, UAVTelemetry],
    intrinsics: CameraIntrinsics,
    ref_lat: float,
    ref_lon: float,
) -> list[GeoreferencedDetection]:
    """Georeference raw pixel detections into WGS84 and local ENU coordinates."""
    results: list[GeoreferencedDetection] = []
    for det in detections:
        telemetry = telemetry_by_frame.get(det.frame_index)
        if telemetry is None:
            continue

        # Use bottom-center of bounding box for people/vehicles/buildings grounded on surface
        px_x = det.bbox.center_x
        px_y = det.bbox.center_y
        try:
            lat, lon, _, _ = project_pixel_to_ground(px_x, px_y, telemetry, intrinsics)
        except GeoreferenceError:
            continue

        east_m, north_m = latlon_to_enu(lat, lon, ref_lat, ref_lon)
        damage_level = (
            det.damage_hint
            if det.damage_hint != DamageLevel.NONE
            else _DEFAULT_CLASS_DAMAGE.get(det.object_class, DamageLevel.NONE)
        )
        damage_score = _DAMAGE_SCORES[damage_level]

        results.append(
            GeoreferencedDetection(
                detection_id=det.detection_id,
                frame_index=det.frame_index,
                timestamp_iso=det.timestamp_iso,
                object_class=det.object_class,
                confidence=det.confidence,
                bbox=det.bbox,
                lat=lat,
                lon=lon,
                ground_east_m=round(east_m, 3),
                ground_north_m=round(north_m, 3),
                damage_level=damage_level,
                damage_score=damage_score,
                detector_source=det.detector_source,
            )
        )
    return results
