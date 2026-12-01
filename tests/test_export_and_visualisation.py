"""Tests for GeoJSON schema validity, CSV export, and detector edge cases."""

from __future__ import annotations

import csv
import json
from pathlib import Path

import numpy as np

from disaster_response.detection import LightweightContourDetector
from disaster_response.export import detections_to_geojson, write_detections_csv, write_geojson
from disaster_response.schemas import BoundingBox, DamageLevel, GeoreferencedDetection, ObjectClass


def test_geojson_schema_validity_and_csv_export(tmp_path: Path) -> None:
    dets = [
        GeoreferencedDetection(
            detection_id="=EVIL_ID",
            frame_index=0,
            timestamp_iso="2026-12-01T08:30:00+00:00",
            object_class=ObjectClass.PERSON,
            confidence=0.91,
            bbox=BoundingBox(x1=10.0, y1=20.0, x2=30.0, y2=45.0),
            lat=13.0827,
            lon=80.2707,
            ground_east_m=0.0,
            ground_north_m=0.0,
            damage_level=DamageLevel.NONE,
            damage_score=0.0,
            detector_source="+cmd_calc",
        )
    ]

    fc = detections_to_geojson(dets)
    assert fc["type"] == "FeatureCollection"
    assert len(fc["features"]) == 1
    feat = fc["features"][0]
    assert feat["type"] == "Feature"
    assert feat["geometry"]["type"] == "Point"
    assert feat["geometry"]["coordinates"] == [80.2707, 13.0827]
    assert feat["properties"]["object_class"] == "person"
    assert feat["properties"]["bbox"] == [10.0, 20.0, 30.0, 45.0]
    assert feat["properties"]["timestamp"] == "2026-12-01T08:30:00+00:00"

    geojson_file = write_geojson(dets, tmp_path / "detections.geojson")
    parsed = json.loads(geojson_file.read_text(encoding="utf-8"))
    assert parsed["type"] == "FeatureCollection"

    csv_file = write_detections_csv(dets, tmp_path / "detections.csv")
    with csv_file.open("r", encoding="utf-8") as handle:
        rows = list(csv.reader(handle))
    assert len(rows) == 2
    assert rows[1][0] == "'=EVIL_ID"
    assert rows[1][-1] == "'+cmd_calc"


def test_empty_frame_and_zero_detections_edge_cases(tmp_path: Path) -> None:
    detector = LightweightContourDetector()
    empty_img = np.zeros((0, 0, 3), dtype=np.uint8)
    blank_img = np.full((240, 320, 3), (80, 80, 80), dtype=np.uint8)

    assert detector.detect_batch([], [], []) == []
    assert detector.detect_batch([empty_img, blank_img], [0, 1], ["2026-12-01T00:00:00Z"] * 2) == []

    fc = detections_to_geojson([])
    assert fc == {"type": "FeatureCollection", "features": []}
    csv_file = write_detections_csv([], tmp_path / "empty.csv")
    assert len(csv_file.read_text(encoding="utf-8").splitlines()) == 1
