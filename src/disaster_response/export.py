"""GeoJSON, formula-safe CSV, and JSON report exporters."""

from __future__ import annotations

import csv
import json
from pathlib import Path
from typing import Any

from disaster_response.schemas import (
    GeoreferencedDetection,
    GeoreferenceEvalReport,
    ResponsePlanReport,
)
from disaster_response.security import sanitize_csv_cell


def detections_to_geojson(detections: list[GeoreferencedDetection]) -> dict[str, Any]:
    """Serialize georeferenced detections to a RFC 7946 compliant GeoJSON FeatureCollection."""
    features: list[dict[str, Any]] = []
    for det in detections:
        features.append(
            {
                "type": "Feature",
                "id": det.detection_id,
                "geometry": {
                    "type": "Point",
                    "coordinates": [round(det.lon, 7), round(det.lat, 7)],
                },
                "properties": {
                    "detection_id": det.detection_id,
                    "frame_index": det.frame_index,
                    "timestamp": det.timestamp_iso,
                    "object_class": det.object_class.value,
                    "confidence": det.confidence,
                    "bbox": [det.bbox.x1, det.bbox.y1, det.bbox.x2, det.bbox.y2],
                    "damage_level": det.damage_level.value,
                    "damage_score": det.damage_score,
                    "ground_east_m": det.ground_east_m,
                    "ground_north_m": det.ground_north_m,
                    "detector_source": det.detector_source,
                },
            }
        )
    return {
        "type": "FeatureCollection",
        "features": features,
    }


def write_geojson(detections: list[GeoreferencedDetection], output_path: Path) -> Path:
    """Write detections GeoJSON to disk."""
    output_path.parent.mkdir(parents=True, exist_ok=True)
    payload = detections_to_geojson(detections)
    output_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    return output_path


def write_detections_csv(detections: list[GeoreferencedDetection], output_path: Path) -> Path:
    """Write detections CSV with formula-injection neutralization on all cells."""
    output_path.parent.mkdir(parents=True, exist_ok=True)
    headers = [
        "detection_id",
        "frame_index",
        "timestamp",
        "object_class",
        "confidence",
        "bbox_x1",
        "bbox_y1",
        "bbox_x2",
        "bbox_y2",
        "lat",
        "lon",
        "damage_level",
        "damage_score",
        "detector_source",
    ]
    with output_path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(headers)
        for det in detections:
            row = [
                det.detection_id,
                det.frame_index,
                det.timestamp_iso,
                det.object_class.value,
                det.confidence,
                det.bbox.x1,
                det.bbox.y1,
                det.bbox.x2,
                det.bbox.y2,
                round(det.lat, 7),
                round(det.lon, 7),
                det.damage_level.value,
                det.damage_score,
                det.detector_source,
            ]
            writer.writerow([sanitize_csv_cell(cell) for cell in row])
    return output_path


def write_recommendations_json(plan: ResponsePlanReport, output_path: Path) -> Path:
    """Write response recommendations report to JSON."""
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(
        json.dumps(plan.model_dump(mode="json"), indent=2),
        encoding="utf-8",
    )
    return output_path


def write_evaluation_json(report: GeoreferenceEvalReport, output_path: Path) -> Path:
    """Write georeferencing evaluation report to JSON."""
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(
        json.dumps(report.model_dump(mode="json"), indent=2),
        encoding="utf-8",
    )
    return output_path
