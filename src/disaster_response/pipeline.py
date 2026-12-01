"""End-to-end disaster assessment and emergency response pipeline."""

from __future__ import annotations

import logging
import uuid
from functools import lru_cache
from pathlib import Path

import numpy as np
import numpy.typing as npt

from disaster_response.agents import AgentOrchestrator, LLMClient, build_llm_client
from disaster_response.config import Settings, get_settings
from disaster_response.detection import ObjectDetector, build_detector
from disaster_response.evaluation import evaluate_georeferencing
from disaster_response.export import (
    write_detections_csv,
    write_evaluation_json,
    write_geojson,
    write_recommendations_json,
)
from disaster_response.georeference import georeference_detections
from disaster_response.ingestion import (
    inspect_video_properties,
    load_mission_metadata,
    stream_sampled_frames,
)
from disaster_response.schemas import PipelineArtifacts, PipelineResult, RawDetection
from disaster_response.security import ensure_within_sandbox, validate_safe_identifier
from disaster_response.visualisation import render_annotated_video

logger = logging.getLogger(__name__)


@lru_cache(maxsize=2)
def get_cached_detector(backend: str, model_path: str) -> ObjectDetector:
    """Load and cache detector model once across requests."""
    return build_detector(backend=backend, yolo_model_path=model_path)


def run_assessment_pipeline(
    video_path: Path,
    metadata_path: Path,
    output_dir: Path,
    settings: Settings | None = None,
    detector: ObjectDetector | None = None,
    llm_client: LLMClient | None = None,
    run_id: str | None = None,
) -> PipelineResult:
    """Execute ingest -> batched detection -> georeference -> agents -> export -> eval."""
    cfg = settings or get_settings()
    active_run_id = validate_safe_identifier(run_id or uuid.uuid4().hex[:12], "run_id")

    run_output_dir = ensure_within_sandbox(output_dir / active_run_id, output_dir)
    run_output_dir.mkdir(parents=True, exist_ok=True)

    metadata = load_mission_metadata(metadata_path)
    _, _, _, total_frames_reported = inspect_video_properties(video_path)

    active_detector = detector or get_cached_detector(cfg.detector_backend, cfg.yolo_model_path)
    api_key = cfg.gemini_api_key.get_secret_value() if cfg.gemini_api_key else None
    active_llm = llm_client or build_llm_client(api_key=api_key, model=cfg.gemini_model)

    telemetry_by_frame = {t.frame_index: t for t in metadata.telemetry}

    # Stream frames with stride skipping and batched inference (edge-friendly memory profile)
    raw_detections: list[RawDetection] = []
    batch_frames: list[npt.NDArray[np.uint8]] = []
    batch_indices: list[int] = []
    batch_timestamps: list[str] = []
    frames_processed = 0

    for frame_idx, frame in stream_sampled_frames(
        video_path=video_path,
        frame_stride=cfg.frame_stride,
        max_frames=cfg.max_video_frames,
    ):
        tel = telemetry_by_frame.get(frame_idx)
        ts = tel.timestamp_iso if tel else metadata.telemetry[0].timestamp_iso
        batch_frames.append(frame)
        batch_indices.append(frame_idx)
        batch_timestamps.append(ts)
        frames_processed += 1

        if len(batch_frames) >= cfg.detection_batch_size:
            raw_detections.extend(
                active_detector.detect_batch(batch_frames, batch_indices, batch_timestamps)
            )
            batch_frames.clear()
            batch_indices.clear()
            batch_timestamps.clear()

    if batch_frames:
        raw_detections.extend(
            active_detector.detect_batch(batch_frames, batch_indices, batch_timestamps)
        )

    georef_detections = georeference_detections(
        detections=raw_detections,
        telemetry_by_frame=telemetry_by_frame,
        intrinsics=metadata.intrinsics,
        ref_lat=metadata.geo_context.center.lat,
        ref_lon=metadata.geo_context.center.lon,
    )

    orchestrator = AgentOrchestrator(active_llm)
    (
        image_report,
        damage_report,
        spatial_report,
        prioritisation_report,
        response_plan,
        network,
    ) = orchestrator.run(
        detections=georef_detections,
        frames_analyzed=frames_processed,
        geo_context=metadata.geo_context,
    )

    # Update geo_context with hazard-aware effective road conditions for map visualisation
    effective_geo_context = metadata.geo_context.model_copy(
        update={"road_segments": network.effective_segments}
    )

    georef_eval = evaluate_georeferencing(
        detections=georef_detections,
        ground_truth=metadata.ground_truth,
    )

    geojson_path = write_geojson(georef_detections, run_output_dir / "detections.geojson")
    csv_path = write_detections_csv(georef_detections, run_output_dir / "detections.csv")
    rec_path = write_recommendations_json(response_plan, run_output_dir / "recommendations.json")
    eval_path = write_evaluation_json(georef_eval, run_output_dir / "georeferencing_eval.json")
    video_out_path = render_annotated_video(
        source_video_path=video_path,
        output_video_path=run_output_dir / "annotated_output.mp4",
        detections=georef_detections,
        max_frames=cfg.max_video_frames,
    )

    artifacts = PipelineArtifacts(
        geojson_url=f"/api/runs/{active_run_id}/artifacts/{geojson_path.name}",
        csv_url=f"/api/runs/{active_run_id}/artifacts/{csv_path.name}",
        annotated_video_url=f"/api/runs/{active_run_id}/artifacts/{video_out_path.name}",
        recommendations_url=f"/api/runs/{active_run_id}/artifacts/{rec_path.name}",
        eval_report_url=f"/api/runs/{active_run_id}/artifacts/{eval_path.name}",
    )

    logger.info(
        "Completed run %s: frames=%d/%d detections=%d mean_geo_err=%.2fm passed=%s",
        active_run_id,
        frames_processed,
        total_frames_reported,
        len(georef_detections),
        georef_eval.mean_error_m,
        georef_eval.passed,
    )

    return PipelineResult(
        run_id=active_run_id,
        mission_id=metadata.mission_id,
        area_name=effective_geo_context.area_name,
        frames_total=max(total_frames_reported, frames_processed),
        frames_processed=frames_processed,
        detector_used=active_detector.name,
        reasoning_backend=response_plan.reasoning_backend,
        detections=georef_detections,
        geo_context=effective_geo_context,
        image_report=image_report,
        damage_report=damage_report,
        spatial_report=spatial_report,
        prioritisation_report=prioritisation_report,
        response_plan=response_plan,
        georef_eval=georef_eval,
        artifacts=artifacts,
    )
