"""End-to-end integration test running the full pipeline on synthetic mission data."""

from __future__ import annotations

import json
from pathlib import Path

from disaster_response.config import Settings
from disaster_response.pipeline import run_assessment_pipeline
from disaster_response.synthetic_data import generate_synthetic_mission


def test_full_end_to_end_synthetic_pipeline(tmp_path: Path) -> None:
    synth_dir = tmp_path / "synth"
    out_dir = tmp_path / "outputs"
    video_path, metadata_path, _ = generate_synthetic_mission(synth_dir, num_frames=24)

    settings = Settings(
        upload_dir=tmp_path / "uploads",
        output_dir=out_dir,
        frame_stride=3,
        detection_batch_size=4,
        detector_backend="lightweight",
    )

    result = run_assessment_pipeline(
        video_path=video_path,
        metadata_path=metadata_path,
        output_dir=out_dir,
        settings=settings,
        run_id="integ_test_01",
    )

    assert result.frames_processed == 8
    assert len(result.detections) > 10
    assert result.georef_eval.total_matched > 0
    assert result.georef_eval.mean_error_m <= 10.0
    assert result.georef_eval.passed is True
    assert len(result.response_plan.recommendations) >= 2

    run_dir = out_dir / "integ_test_01"
    for fname in (
        "detections.geojson",
        "detections.csv",
        "annotated_output.mp4",
        "recommendations.json",
        "georeferencing_eval.json",
    ):
        fpath = run_dir / fname
        assert fpath.is_file()
        assert fpath.stat().st_size > 0

    geojson_data = json.loads((run_dir / "detections.geojson").read_text(encoding="utf-8"))
    assert geojson_data["type"] == "FeatureCollection"
    assert len(geojson_data["features"]) == len(result.detections)
