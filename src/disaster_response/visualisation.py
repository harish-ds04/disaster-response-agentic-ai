"""Streamed annotated video rendering for operator review."""

from __future__ import annotations

from pathlib import Path

import cv2

from disaster_response.exceptions import IngestionError
from disaster_response.schemas import DamageLevel, GeoreferencedDetection, ObjectClass

_BOX_COLORS: dict[ObjectClass, tuple[int, int, int]] = {
    ObjectClass.PERSON: (0, 140, 255),
    ObjectClass.VEHICLE: (0, 220, 255),
    ObjectClass.BUILDING: (200, 190, 40),
    ObjectClass.DAMAGED_BUILDING: (40, 40, 240),
    ObjectClass.BLOCKED_ROAD: (220, 50, 220),
    ObjectClass.FLOODED_AREA: (230, 110, 30),
    ObjectClass.DEBRIS: (140, 140, 220),
}


def render_annotated_video(
    source_video_path: Path,
    output_video_path: Path,
    detections: list[GeoreferencedDetection],
    max_frames: int = 120,
) -> Path:
    """Stream source video frame-by-frame and write annotated output video with geocoordinates."""
    output_video_path.parent.mkdir(parents=True, exist_ok=True)
    dets_by_frame: dict[int, list[GeoreferencedDetection]] = {}
    for det in detections:
        dets_by_frame.setdefault(det.frame_index, []).append(det)

    capture = cv2.VideoCapture(str(source_video_path))
    if not capture.isOpened():
        raise IngestionError("Unable to open source video for annotation rendering")

    width = int(capture.get(cv2.CAP_PROP_FRAME_WIDTH)) or 960
    height = int(capture.get(cv2.CAP_PROP_FRAME_HEIGHT)) or 600
    fps = float(capture.get(cv2.CAP_PROP_FPS)) or 10.0

    # Try mp4v when target is .mp4, fallback to MJPG .avi if codec unavailable
    fourcc = cv2.VideoWriter.fourcc(*("mp4v" if output_video_path.suffix == ".mp4" else "MJPG"))
    writer = cv2.VideoWriter(str(output_video_path), fourcc, fps, (width, height))
    if not writer.isOpened():
        capture.release()
        raise IngestionError("Unable to open VideoWriter for annotated output")

    frame_idx = 0
    active_dets: list[GeoreferencedDetection] = []
    try:
        while frame_idx < max_frames:
            ok, frame = capture.read()
            if not ok:
                break

            if frame_idx in dets_by_frame:
                active_dets = dets_by_frame[frame_idx]

            for det in active_dets:
                color = _BOX_COLORS.get(det.object_class, (220, 220, 220))
                x1, y1 = int(det.bbox.x1), int(det.bbox.y1)
                x2, y2 = int(det.bbox.x2), int(det.bbox.y2)
                cv2.rectangle(frame, (x1, y1), (x2, y2), color, 2)

                dmg_tag = (
                    f" [{det.damage_level.value}]" if det.damage_level != DamageLevel.NONE else ""
                )
                label = f"{det.object_class.value}{dmg_tag} {det.confidence:.2f}"
                coord_label = f"({det.lat:.5f}, {det.lon:.5f})"

                cv2.putText(
                    frame,
                    label,
                    (x1, max(18, y1 - 18)),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.45,
                    color,
                    1,
                    cv2.LINE_AA,
                )
                cv2.putText(
                    frame,
                    coord_label,
                    (x1, max(32, y1 - 4)),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.38,
                    (240, 240, 240),
                    1,
                    cv2.LINE_AA,
                )

            cv2.putText(
                frame,
                f"Annotated Detections: {len(active_dets)}",
                (16, height - 18),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.55,
                (245, 245, 245),
                2,
                cv2.LINE_AA,
            )
            writer.write(frame)
            frame_idx += 1
    finally:
        capture.release()
        writer.release()

    return output_video_path
