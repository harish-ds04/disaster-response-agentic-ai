"""Tests for 10 m georeferencing accuracy evaluation logic."""

from __future__ import annotations

from disaster_response.evaluation import evaluate_georeferencing
from disaster_response.georeference import enu_to_latlon
from disaster_response.schemas import (
    BoundingBox,
    DamageLevel,
    GeoreferencedDetection,
    GroundTruthObject,
    ObjectClass,
)


def _det(det_id: str, frame: int, east: float, north: float) -> GeoreferencedDetection:
    lat, lon = enu_to_latlon(east, north, 13.0827, 80.2707)
    return GeoreferencedDetection(
        detection_id=det_id,
        frame_index=frame,
        timestamp_iso="2026-12-01T08:30:00Z",
        object_class=ObjectClass.PERSON,
        confidence=0.9,
        bbox=BoundingBox(x1=10, y1=10, x2=20, y2=20),
        lat=lat,
        lon=lon,
        ground_east_m=east,
        ground_north_m=north,
        damage_level=DamageLevel.NONE,
        damage_score=0.0,
        detector_source="test",
    )


def _gt(gt_id: str, frame: int, east: float, north: float) -> GroundTruthObject:
    lat, lon = enu_to_latlon(east, north, 13.0827, 80.2707)
    return GroundTruthObject(
        gt_id=gt_id,
        frame_index=frame,
        object_class=ObjectClass.PERSON,
        true_lat=lat,
        true_lon=lon,
    )


def test_evaluation_passes_within_10m_and_fails_above_10m() -> None:
    gts = [_gt("g1", 0, 0.0, 0.0), _gt("g2", 0, 50.0, 0.0)]
    accurate_dets = [_det("d1", 0, 3.0, 4.0), _det("d2", 0, 52.0, 0.0)]  # errors: 5.0 m, 2.0 m
    rep_pass = evaluate_georeferencing(accurate_dets, gts)
    assert rep_pass.evaluated_on_synthetic_gt is True
    assert rep_pass.total_matched == 2
    assert rep_pass.mean_error_m == pytest.approx(3.5, abs=0.1)
    assert rep_pass.max_error_m == pytest.approx(5.0, abs=0.1)
    assert rep_pass.passed is True

    inaccurate_dets = [_det("d1", 0, 14.0, 0.0), _det("d2", 0, 62.0, 0.0)]  # errors: 14 m, 12 m
    rep_fail = evaluate_georeferencing(inaccurate_dets, gts)
    assert rep_fail.passed is False
    assert rep_fail.mean_error_m > 10.0

    # Zero detections edge case
    rep_empty = evaluate_georeferencing([], gts)
    assert rep_empty.total_matched == 0
    assert rep_empty.passed is False


import pytest  # noqa: E402
