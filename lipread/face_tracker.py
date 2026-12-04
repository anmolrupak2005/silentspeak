"""MediaPipe Tasks Face Landmarker wrapper and mouth drawing utilities."""

from __future__ import annotations

import time
from pathlib import Path
from typing import Any

import cv2
import mediapipe as mp
import numpy as np
from mediapipe.tasks import python as mp_python
from mediapipe.tasks.python import vision

from lipread.config import FACE_LANDMARKER_PATH, INNER_LIP_IDX, OUTER_LIP_IDX


class FaceTracker:
    """Tracks a single face using MediaPipe Face Landmarker (Tasks API, VIDEO mode)."""

    def __init__(
        self,
        model_path: str | Path | None = None,
        min_face_detection_confidence: float = 0.5,
        min_face_presence_confidence: float = 0.5,
        min_tracking_confidence: float = 0.5,
    ) -> None:
        resolved = Path(model_path) if model_path is not None else FACE_LANDMARKER_PATH
        if not resolved.exists():
            raise FileNotFoundError(
                f"Face Landmarker model not found at {resolved}. "
                "Run `python download_models.py` first."
            )

        base_options = mp_python.BaseOptions(model_asset_path=str(resolved))
        options = vision.FaceLandmarkerOptions(
            base_options=base_options,
            running_mode=vision.RunningMode.VIDEO,
            num_faces=1,
            output_face_blendshapes=True,
            output_facial_transformation_matrixes=False,
            min_face_detection_confidence=min_face_detection_confidence,
            min_face_presence_confidence=min_face_presence_confidence,
            min_tracking_confidence=min_tracking_confidence,
        )
        self._landmarker = vision.FaceLandmarker.create_from_options(options)
        self._last_timestamp_ms: int = -1

    def _next_timestamp_ms(self, timestamp_ms: int | None) -> int:
        """Return a strictly increasing integer timestamp in milliseconds."""
        ts = int(time.perf_counter() * 1000) if timestamp_ms is None else int(timestamp_ms)
        if ts <= self._last_timestamp_ms:
            ts = self._last_timestamp_ms + 1
        self._last_timestamp_ms = ts
        return ts

    def process(
        self,
        frame_bgr: np.ndarray,
        timestamp_ms: int | None = None,
    ) -> dict[str, Any] | None:
        """Run Face Landmarker on a BGR frame.

        Returns None when no face is detected, or a dict with:
            - "points": np.ndarray of shape (478, 2), float32 pixel coordinates
            - "blendshapes": dict[str, float] mapping blendshape name to score
        """
        if frame_bgr is None or frame_bgr.size == 0:
            return None

        h, w = frame_bgr.shape[:2]
        rgb = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)
        if not rgb.flags["C_CONTIGUOUS"]:
            rgb = np.ascontiguousarray(rgb)

        mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)
        ts_ms = self._next_timestamp_ms(timestamp_ms)
        result = self._landmarker.detect_for_video(mp_image, ts_ms)

        if not result.face_landmarks:
            return None

        landmarks = result.face_landmarks[0]
        points = np.array(
            [[lm.x * w, lm.y * h] for lm in landmarks],
            dtype=np.float32,
        )

        blendshapes: dict[str, float] = {}
        if result.face_blendshapes:
            for category in result.face_blendshapes[0]:
                blendshapes[category.category_name] = float(category.score)

        return {"points": points, "blendshapes": blendshapes}

    def close(self) -> None:
        """Release underlying MediaPipe resources."""
        if getattr(self, "_landmarker", None) is not None:
            self._landmarker.close()
            self._landmarker = None

    def __enter__(self) -> FaceTracker:
        return self

    def __exit__(self, exc_type: Any, exc_val: Any, exc_tb: Any) -> None:
        self.close()


def draw_mouth(
    frame_bgr: np.ndarray,
    points: np.ndarray,
    outline_color: tuple[int, int, int] = (0, 255, 140),
    point_color: tuple[int, int, int] = (255, 220, 0),
    box_color: tuple[int, int, int] = (0, 200, 255),
    pad: int = 14,
) -> tuple[int, int, int, int]:
    """Draw the outer lip outline, all 40 lip points, and a bounding box around the mouth.

    Modifies frame_bgr in-place and returns the mouth box (x1, y1, x2, y2).
    """
    h, w = frame_bgr.shape[:2]
    outer_pts = np.round(points[list(OUTER_LIP_IDX)]).astype(np.int32)
    inner_pts = np.round(points[list(INNER_LIP_IDX)]).astype(np.int32)

    # Outer lip closed outline
    cv2.polylines(
        frame_bgr,
        [outer_pts.reshape(-1, 1, 2)],
        isClosed=True,
        color=outline_color,
        thickness=2,
        lineType=cv2.LINE_AA,
    )

    # Lip landmark points (outer + inner)
    for x, y in outer_pts:
        cv2.circle(frame_bgr, (int(x), int(y)), 2, point_color, -1, lineType=cv2.LINE_AA)
    for x, y in inner_pts:
        cv2.circle(frame_bgr, (int(x), int(y)), 2, (100, 255, 255), -1, lineType=cv2.LINE_AA)

    # Bounding box around the mouth
    x1 = max(0, int(outer_pts[:, 0].min()) - pad)
    y1 = max(0, int(outer_pts[:, 1].min()) - pad)
    x2 = min(w - 1, int(outer_pts[:, 0].max()) + pad)
    y2 = min(h - 1, int(outer_pts[:, 1].max()) + pad)
    cv2.rectangle(frame_bgr, (x1, y1), (x2, y2), box_color, 2, lineType=cv2.LINE_AA)

    return x1, y1, x2, y2
