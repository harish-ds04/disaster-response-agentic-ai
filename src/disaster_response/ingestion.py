"""Streamed video ingestion and validated GIS metadata loading."""

from __future__ import annotations

import json
from collections.abc import Iterator
from pathlib import Path

import cv2
import numpy as np
import numpy.typing as npt
from pydantic import ValidationError

from disaster_response.exceptions import IngestionError
from disaster_response.schemas import MissionMetadata


def load_mission_metadata(metadata_path: Path) -> MissionMetadata:
    """Load and strictly validate UAV telemetry and GIS context from JSON."""
    try:
        raw_text = metadata_path.read_text(encoding="utf-8")
        raw_obj = json.loads(raw_text)
    except (OSError, UnicodeDecodeError, json.JSONDecodeError) as exc:
        raise IngestionError("Failed to parse mission metadata JSON") from exc

    try:
        return MissionMetadata.model_validate(raw_obj)
    except ValidationError as exc:
        raise IngestionError(
            f"Mission metadata failed schema validation: {exc.error_count()} errors"
        ) from exc


def stream_sampled_frames(
    video_path: Path,
    frame_stride: int = 3,
    max_frames: int = 120,
) -> Iterator[tuple[int, npt.NDArray[np.uint8]]]:
    """Stream video frames lazily from disk using stride skipping (never loads whole video)."""
    if frame_stride < 1:
        raise IngestionError("frame_stride must be >= 1")
    if max_frames < 1:
        raise IngestionError("max_frames must be >= 1")

    capture = cv2.VideoCapture(str(video_path))
    if not capture.isOpened():
        raise IngestionError("Unable to open uploaded video stream")

    frame_index = 0
    yielded = 0
    try:
        while frame_index < max_frames:
            ok, frame = capture.read()
            if not ok:
                break
            if frame_index % frame_stride == 0:
                yield frame_index, np.asarray(frame, dtype=np.uint8)
                yielded += 1
            frame_index += 1
    finally:
        capture.release()

    if frame_index == 0 and yielded == 0:
        raise IngestionError("Video contains zero readable frames")


def inspect_video_properties(video_path: Path) -> tuple[int, int, float, int]:
    """Read (width, height, fps, total_frames) metadata without buffering frames."""
    capture = cv2.VideoCapture(str(video_path))
    if not capture.isOpened():
        raise IngestionError("Unable to inspect video properties")
    try:
        width = int(capture.get(cv2.CAP_PROP_FRAME_WIDTH))
        height = int(capture.get(cv2.CAP_PROP_FRAME_HEIGHT))
        fps = float(capture.get(cv2.CAP_PROP_FPS)) or 10.0
        total_frames = int(capture.get(cv2.CAP_PROP_FRAME_COUNT))
        return width, height, fps, total_frames
    finally:
        capture.release()
