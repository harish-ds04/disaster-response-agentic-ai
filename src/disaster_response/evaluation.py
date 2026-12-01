"""Georeferencing accuracy evaluation against synthetic ground truth (10 m target)."""

from __future__ import annotations

import math
import statistics

from disaster_response.config import GT_MATCH_MAX_DISTANCE_M, TARGET_GEOREF_ERROR_M
from disaster_response.georeference import haversine_distance_m
from disaster_response.schemas import (
    GeoreferencedDetection,
    GeoreferenceEvalReport,
    GroundTruthObject,
    ObjectGeoError,
)


def evaluate_georeferencing(
    detections: list[GeoreferencedDetection],
    ground_truth: list[GroundTruthObject],
    target_threshold_m: float = TARGET_GEOREF_ERROR_M,
    max_match_distance_m: float = GT_MATCH_MAX_DISTANCE_M,
) -> GeoreferenceEvalReport:
    """Match georeferenced detections to per-frame synthetic GT and compute error statistics."""
    gt_by_frame: dict[int, list[GroundTruthObject]] = {}
    for gt in ground_truth:
        gt_by_frame.setdefault(gt.frame_index, []).append(gt)

    dets_by_frame: dict[int, list[GeoreferencedDetection]] = {}
    for det in detections:
        dets_by_frame.setdefault(det.frame_index, []).append(det)

    # Evaluate only frames that were actually sampled/processed
    sampled_frames = sorted(dets_by_frame.keys()) if dets_by_frame else sorted(gt_by_frame.keys())
    sampled_gt_count = sum(len(gt_by_frame.get(f, ())) for f in sampled_frames)

    per_object_errors: list[ObjectGeoError] = []

    for frame_idx in sampled_frames:
        frame_gts = list(gt_by_frame.get(frame_idx, ()))
        frame_dets = list(dets_by_frame.get(frame_idx, ()))
        used_gt_ids: set[str] = set()

        for det in frame_dets:
            best_gt: GroundTruthObject | None = None
            best_dist = float("inf")
            for gt in frame_dets_candidates(frame_gts, det, used_gt_ids):
                dist = haversine_distance_m(det.lat, det.lon, gt.true_lat, gt.true_lon)
                if dist < best_dist and dist <= max_match_distance_m:
                    best_dist = dist
                    best_gt = gt

            if best_gt is not None:
                used_gt_ids.add(best_gt.gt_id)
                per_object_errors.append(
                    ObjectGeoError(
                        detection_id=det.detection_id,
                        gt_id=best_gt.gt_id,
                        object_class=det.object_class,
                        error_m=round(best_dist, 3),
                    )
                )

    errors = [item.error_m for item in per_object_errors]
    if errors:
        mean_err = statistics.fmean(errors)
        median_err = statistics.median(errors)
        max_err = max(errors)
        rmse = math.sqrt(statistics.fmean(e * e for e in errors))
        passed = mean_err <= target_threshold_m
    else:
        mean_err = 0.0
        median_err = 0.0
        max_err = 0.0
        rmse = 0.0
        passed = False

    return GeoreferenceEvalReport(
        evaluated_on_synthetic_gt=True,
        total_ground_truth=sampled_gt_count,
        total_matched=len(per_object_errors),
        unmatched_gt=max(0, sampled_gt_count - len(per_object_errors)),
        mean_error_m=round(mean_err, 3),
        median_error_m=round(median_err, 3),
        max_error_m=round(max_err, 3),
        rmse_m=round(rmse, 3),
        target_threshold_m=target_threshold_m,
        passed=passed,
        assumptions=[
            "Evaluated exclusively on synthetic ground-truth targets "
            "(not a labelled real disaster dataset).",
            "Assumes locally flat ground terrain at elevation 0 m relative to mission datum.",
            "Assumes calibrated pinhole camera intrinsics and small GNSS/attitude sensor noise.",
        ],
        per_object_errors=per_object_errors,
    )


def frame_dets_candidates(
    frame_gts: list[GroundTruthObject],
    det: GeoreferencedDetection,
    used_gt_ids: set[str],
) -> list[GroundTruthObject]:
    """Prefer matching same object class first, falling back to any unused GT in frame."""
    same_class = [
        gt
        for gt in frame_gts
        if gt.gt_id not in used_gt_ids and gt.object_class == det.object_class
    ]
    if same_class:
        return same_class
    return [gt for gt in frame_gts if gt.gt_id not in used_gt_ids]
