"""Run the complete synthetic disaster pipeline from CLI and export sample outputs."""

from __future__ import annotations

import json
import shutil
import tempfile
from pathlib import Path

from disaster_response.config import Settings
from disaster_response.pipeline import run_assessment_pipeline
from disaster_response.synthetic_data import generate_synthetic_mission


def main() -> None:
    """Execute synthetic mission end to end and copy artifacts into sample_outputs/."""
    project_root = Path(__file__).resolve().parent.parent
    sample_dir = project_root / "sample_outputs"
    sample_dir.mkdir(parents=True, exist_ok=True)

    with tempfile.TemporaryDirectory() as tmp_dir_str:
        tmp_dir = Path(tmp_dir_str)
        synth_dir = tmp_dir / "synthetic"
        out_dir = tmp_dir / "outputs"

        video_path, metadata_path, _ = generate_synthetic_mission(synth_dir)
        settings = Settings(
            upload_dir=tmp_dir / "uploads",
            output_dir=out_dir,
            detector_backend="lightweight",
        )
        result = run_assessment_pipeline(
            video_path=video_path,
            metadata_path=metadata_path,
            output_dir=out_dir,
            settings=settings,
            run_id="sample_demo",
        )

        run_out = out_dir / "sample_demo"
        shutil.copy2(run_out / "detections.geojson", sample_dir / "detections.geojson")
        shutil.copy2(run_out / "detections.csv", sample_dir / "detections.csv")
        shutil.copy2(run_out / "annotated_output.mp4", sample_dir / "annotated_output.mp4")
        shutil.copy2(run_out / "recommendations.json", sample_dir / "recommendations.json")
        shutil.copy2(run_out / "georeferencing_eval.json", sample_dir / "georeferencing_eval.json")

        # Also save a compact map summary snapshot for documentation
        map_snapshot = {
            "area_name": result.area_name,
            "center": result.geo_context.center.model_dump(mode="json"),
            "detections_count": len(result.detections),
            "road_segments": [s.model_dump(mode="json") for s in result.geo_context.road_segments],
            "facilities": [f.model_dump(mode="json") for f in result.geo_context.facilities],
            "recommendations": [
                r.model_dump(mode="json") for r in result.response_plan.recommendations
            ],
        }
        (sample_dir / "map_view_snapshot.json").write_text(
            json.dumps(map_snapshot, indent=2),
            encoding="utf-8",
        )

        print(f"Run ID: {result.run_id}")
        print(f"Frames processed: {result.frames_processed}/{result.frames_total}")
        print(f"Detections georeferenced: {len(result.detections)}")
        print(
            f"Georef eval (synthetic GT): mean={result.georef_eval.mean_error_m}m, "
            f"median={result.georef_eval.median_error_m}m, max={result.georef_eval.max_error_m}m, "
            f"passed={result.georef_eval.passed}"
        )
        print(f"Recommendations: {len(result.response_plan.recommendations)}")
        print(f"Artifacts saved to: {sample_dir}")


if __name__ == "__main__":
    main()
