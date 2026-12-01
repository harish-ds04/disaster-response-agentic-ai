"""Object detection abstraction with optional Ultralytics YOLO and edge lightweight fallback."""

from __future__ import annotations

import logging
from abc import ABC, abstractmethod
from collections.abc import Sequence

import cv2
import numpy as np
import numpy.typing as npt

from disaster_response.schemas import BoundingBox, DamageLevel, ObjectClass, RawDetection

logger = logging.getLogger(__name__)

# Color-coded HSV ranges for the lightweight edge contour detector (clearly labelled fallback)
_HSV_PROFILES: tuple[
    tuple[ObjectClass, DamageLevel, tuple[int, int, int], tuple[int, int, int], float, float],
    ...,
] = (
    # High-visibility orange/bright-red safety vests -> person
    (ObjectClass.PERSON, DamageLevel.NONE, (5, 160, 150), (18, 255, 255), 80.0, 2500.0),
    # Bright yellow/gold -> vehicle
    (ObjectClass.VEHICLE, DamageLevel.MINOR, (22, 140, 140), (35, 255, 255), 250.0, 9000.0),
    # Deep crimson/red -> damaged building / collapse
    (
        ObjectClass.DAMAGED_BUILDING,
        DamageLevel.SEVERE,
        (168, 130, 100),
        (179, 255, 255),
        900.0,
        45000.0,
    ),
    # Intact cyan/teal roof -> building
    (ObjectClass.BUILDING, DamageLevel.NONE, (85, 110, 110), (105, 255, 255), 900.0, 45000.0),
    # Magenta/purple road barricade -> blocked road
    (
        ObjectClass.BLOCKED_ROAD,
        DamageLevel.SEVERE,
        (135, 110, 110),
        (160, 255, 255),
        350.0,
        20000.0,
    ),
    # Deep blue water pool -> flooded area
    (
        ObjectClass.FLOODED_AREA,
        DamageLevel.MODERATE,
        (108, 130, 90),
        (128, 255, 255),
        1200.0,
        90000.0,
    ),
)

_YOLO_CLASS_MAP: dict[str, tuple[ObjectClass, DamageLevel]] = {
    "person": (ObjectClass.PERSON, DamageLevel.NONE),
    "car": (ObjectClass.VEHICLE, DamageLevel.MINOR),
    "truck": (ObjectClass.VEHICLE, DamageLevel.MINOR),
    "bus": (ObjectClass.VEHICLE, DamageLevel.MINOR),
    "motorcycle": (ObjectClass.VEHICLE, DamageLevel.MINOR),
}


class ObjectDetector(ABC):
    """Interface for batched edge-friendly object detection."""

    @property
    @abstractmethod
    def name(self) -> str:
        """Human-readable identifier of the detector backend."""

    @abstractmethod
    def detect_batch(
        self,
        frames: Sequence[npt.NDArray[np.uint8]],
        frame_indices: Sequence[int],
        timestamps: Sequence[str],
    ) -> list[RawDetection]:
        """Run batched inference over sampled BGR frames."""


class LightweightContourDetector(ObjectDetector):
    """Edge-friendly OpenCV HSV/contour fallback detector (no deep learning weights required).

    Honesty note: This is a deterministic colour/shape heuristic intended for
    synthetic/calibrated UAV test imagery and offline fallback when pretrained
    YOLO weights are unavailable. It is not trained on real disaster datasets.
    """

    def __init__(self, confidence_base: float = 0.82) -> None:
        self._confidence_base = confidence_base

    @property
    def name(self) -> str:
        return "lightweight-hsv-contour-fallback"

    def detect_batch(
        self,
        frames: Sequence[npt.NDArray[np.uint8]],
        frame_indices: Sequence[int],
        timestamps: Sequence[str],
    ) -> list[RawDetection]:
        detections: list[RawDetection] = []
        det_counter = 0

        for frame, frame_idx, ts in zip(frames, frame_indices, timestamps, strict=True):
            if frame.size == 0:
                continue
            hsv = cv2.cvtColor(frame, cv2.COLOR_BGR2HSV)
            height, width = frame.shape[:2]

            for obj_cls, dmg, lower, upper, min_area, max_area in _HSV_PROFILES:
                mask = cv2.inRange(
                    hsv, np.array(lower, dtype=np.uint8), np.array(upper, dtype=np.uint8)
                )
                kernel = np.ones((3, 3), dtype=np.uint8)
                mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, kernel)
                contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

                for cnt in contours:
                    area = cv2.contourArea(cnt)
                    if area < min_area or area > max_area:
                        continue
                    x, y, w, h = cv2.boundingRect(cnt)
                    x1 = float(max(0, x))
                    y1 = float(max(0, y))
                    x2 = float(min(width, x + w))
                    y2 = float(min(height, y + h))
                    if x2 <= x1 or y2 <= y1:
                        continue

                    det_counter += 1
                    conf = min(0.97, self._confidence_base + min(0.12, area / (max_area * 4.0)))
                    detections.append(
                        RawDetection(
                            detection_id=f"det-{frame_idx:04d}-{det_counter:04d}",
                            frame_index=frame_idx,
                            timestamp_iso=ts,
                            object_class=obj_cls,
                            confidence=round(conf, 3),
                            bbox=BoundingBox(x1=x1, y1=y1, x2=x2, y2=y2),
                            damage_hint=dmg,
                            detector_source=self.name,
                        )
                    )
        return detections


class YOLODetector(ObjectDetector):
    """Pretrained Ultralytics YOLO wrapper (loaded once; optional dependency)."""

    def __init__(self, model_path: str = "yolov8n.pt", conf_threshold: float = 0.25) -> None:
        from ultralytics import YOLO

        self._model = YOLO(model_path)
        self._conf_threshold = conf_threshold
        self._model_path = model_path

    @property
    def name(self) -> str:
        return f"ultralytics-yolo ({self._model_path})"

    def detect_batch(
        self,
        frames: Sequence[npt.NDArray[np.uint8]],
        frame_indices: Sequence[int],
        timestamps: Sequence[str],
    ) -> list[RawDetection]:
        if not frames:
            return []

        results = self._model.predict(list(frames), conf=self._conf_threshold, verbose=False)
        detections: list[RawDetection] = []
        counter = 0

        for res, frame_idx, ts in zip(results, frame_indices, timestamps, strict=True):
            names = res.names
            for box in res.boxes:
                cls_id = int(box.cls[0].item())
                raw_label = str(names.get(cls_id, "")).lower()
                mapped = _YOLO_CLASS_MAP.get(raw_label)
                if mapped is None:
                    continue
                obj_cls, dmg = mapped
                xyxy = box.xyxy[0].tolist()
                conf = float(box.conf[0].item())
                if xyxy[2] <= xyxy[0] or xyxy[3] <= xyxy[1]:
                    continue
                counter += 1
                detections.append(
                    RawDetection(
                        detection_id=f"det-{frame_idx:04d}-{counter:04d}",
                        frame_index=frame_idx,
                        timestamp_iso=ts,
                        object_class=obj_cls,
                        confidence=round(conf, 3),
                        bbox=BoundingBox(
                            x1=float(xyxy[0]),
                            y1=float(xyxy[1]),
                            x2=float(xyxy[2]),
                            y2=float(xyxy[3]),
                        ),
                        damage_hint=dmg,
                        detector_source=self.name,
                    )
                )
        return detections


def build_detector(backend: str = "auto", yolo_model_path: str = "yolov8n.pt") -> ObjectDetector:
    """Instantiate configured detector, falling back safely to lightweight edge detector."""
    normalized = backend.strip().lower()
    if normalized == "lightweight":
        return LightweightContourDetector()

    if normalized in ("auto", "yolo"):
        try:
            detector = YOLODetector(model_path=yolo_model_path)
            logger.info("Loaded Ultralytics YOLO detector from %s", yolo_model_path)
            return detector
        except Exception as exc:
            if normalized == "yolo":
                logger.warning(
                    "Requested YOLO backend unavailable (%s); falling back to lightweight detector",
                    type(exc).__name__,
                )
            else:
                logger.info(
                    "Ultralytics YOLO unavailable (%s); using lightweight contour fallback",
                    type(exc).__name__,
                )
            return LightweightContourDetector()

    logger.warning("Unknown detector backend '%s'; using lightweight fallback", backend)
    return LightweightContourDetector()
