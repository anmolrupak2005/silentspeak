"""Lip-activity-gated live predictor (VAD-style word segmentation + centered classification)."""

from __future__ import annotations

import time
from collections import deque
from dataclasses import dataclass

import numpy as np
import torch

from lipread.features import PUCKER_ACTIVITY_WEIGHT, combined_lip_activity
from lipread.model import ModelBundle


@dataclass(frozen=True)
class PredictorStep:
    """Per-frame output returned by LivePredictor.update()."""

    state: str  # "still" | "speaking" | "waiting"
    activity: float
    fired_command: str | None
    fired_confidence: float
    last_probs: np.ndarray | None
    last_prediction: str | None
    last_confidence: float


class LivePredictor:
    """Segments silently mouthed words by lip activity and classifies one centered clip.

    Algorithm:
      - activity = combined std of (mouth_open_ratio, mouth_width_ratio, pucker)
        over the last 0.30 s.
      - activity > gate (default 0.015) starts a word ("speaking").
      - 0.35 s of continuous stillness (activity <= gate) ends the word.
      - Words shorter than 0.20 s or movement longer than 2.50 s are discarded.
      - Once enough post-word frames exist, classifies ONE clip_seconds (1.5 s)
        window CENTRED on the detected word.
      - Fires nothing for "idle" or confidence < threshold (default 0.75).
      - Enforces a 0.80 s cooldown after firing a command.
    """

    def __init__(
        self,
        bundle: ModelBundle,
        gate: float = 0.015,
        threshold: float = 0.75,
        activity_window_s: float = 0.30,
        still_end_s: float = 0.35,
        min_word_s: float = 0.20,
        max_word_s: float = 2.50,
        cooldown_s: float = 0.80,
        idle_label: str = "idle",
        pucker_weight: float = PUCKER_ACTIVITY_WEIGHT,
    ) -> None:
        self.bundle = bundle
        if hasattr(self.bundle, "model") and self.bundle.model is not None:
            self.bundle.model.eval()
        self.gate = float(gate)
        self.threshold = float(threshold)
        self.activity_window_s = float(activity_window_s)
        self.still_end_s = float(still_end_s)
        self.min_word_s = float(min_word_s)
        self.max_word_s = float(max_word_s)
        self.cooldown_s = float(cooldown_s)
        self.idle_label = idle_label
        self.pucker_weight = float(pucker_weight)

        self._clip_seconds = float(bundle.clip_seconds)
        self._max_history_s = self.max_word_s + self._clip_seconds + 2.5
        # Each entry: (timestamp, features, open_ratio, width_ratio, pucker)
        self._history: deque[tuple[float, np.ndarray, float, float, float]] = deque()

        self._state: str = "still"
        self._word_start_t: float = 0.0
        self._last_active_t: float = 0.0
        self._too_long: bool = False
        self._window_start_t: float = 0.0
        self._window_end_t: float = 0.0
        self._cooldown_until: float = -1.0

        self._last_probs: np.ndarray | None = None
        self._last_prediction: str | None = None
        self._last_confidence: float = 0.0

    @property
    def state(self) -> str:
        return self._state

    @property
    def class_names(self) -> list[str]:
        return self.bundle.class_names

    def reset(self) -> None:
        """Reset transient word-tracking state (e.g. after prolonged face loss)."""
        self._state = "still"
        self._word_start_t = 0.0
        self._last_active_t = 0.0
        self._too_long = False
        self._window_start_t = 0.0
        self._window_end_t = 0.0

    def _compute_activity(self, now: float) -> float:
        cutoff = now - self.activity_window_s
        opens: list[float] = []
        widths: list[float] = []
        puckers: list[float] = []
        for t, _, r_open, r_width, puck in self._history:
            if t >= cutoff:
                opens.append(r_open)
                widths.append(r_width)
                puckers.append(puck)
        return combined_lip_activity(opens, widths, puckers, pucker_weight=self.pucker_weight)

    def _trim_history(self, now: float) -> None:
        cutoff = now - self._max_history_s
        while self._history and self._history[0][0] < cutoff:
            self._history.popleft()

    def _classify_centered_window(self, now: float) -> tuple[str | None, float]:
        """Extract the centered clip window from history and run the model once."""
        window_frames = [
            feat
            for t, feat, _, _, _ in self._history
            if self._window_start_t <= t <= self._window_end_t
        ]
        if len(window_frames) < 2:
            return None, 0.0

        arr = np.stack(window_frames, axis=0).astype(np.float32)
        if hasattr(self.bundle, "model") and self.bundle.model is not None:
            self.bundle.model.eval()
        with torch.no_grad():
            probs = self.bundle.predict_proba(arr)
        best_idx = int(np.argmax(probs))
        best_name = self.bundle.class_names[best_idx]
        best_conf = float(probs[best_idx])

        self._last_probs = probs
        self._last_prediction = best_name
        self._last_confidence = best_conf

        if best_name == self.idle_label or best_conf < self.threshold:
            return None, best_conf

        self._cooldown_until = now + self.cooldown_s
        return best_name, best_conf

    def update(
        self,
        features: np.ndarray,
        open_ratio: float,
        timestamp: float | None = None,
        width_ratio: float = 0.0,
        pucker: float = 0.0,
    ) -> PredictorStep:
        """Process one tracked frame and return the current VAD state & any fired command."""
        now = time.perf_counter() if timestamp is None else float(timestamp)
        feat = np.asarray(features, dtype=np.float32)
        self._history.append((now, feat, float(open_ratio), float(width_ratio), float(pucker)))
        self._trim_history(now)

        activity = self._compute_activity(now)
        fired_command: str | None = None
        fired_confidence = 0.0

        if self._state == "still":
            if now >= self._cooldown_until and activity > self.gate:
                self._state = "speaking"
                self._word_start_t = now
                self._last_active_t = now
                self._too_long = False

        elif self._state == "speaking":
            if activity > self.gate:
                self._last_active_t = now
                if (now - self._word_start_t) > self.max_word_s:
                    self._too_long = True
            else:
                still_duration = now - self._last_active_t
                if still_duration >= self.still_end_s:
                    word_duration = self._last_active_t - self._word_start_t
                    if (
                        self._too_long
                        or word_duration < self.min_word_s
                        or word_duration > self.max_word_s
                    ):
                        # Discard too-short twitches or continuous talking
                        self._state = "still"
                        self._too_long = False
                    else:
                        # Compensate for backward activity window lag (~activity_window_s / 2)
                        lag = 0.5 * self.activity_window_s
                        word_center = 0.5 * (self._word_start_t + self._last_active_t) - lag
                        half_clip = 0.5 * self._clip_seconds
                        self._window_start_t = word_center - half_clip
                        self._window_end_t = word_center + half_clip

                        if now >= self._window_end_t:
                            fired_command, fired_confidence = self._classify_centered_window(now)
                            self._state = "still"
                        else:
                            self._state = "waiting"

        elif self._state == "waiting":
            if now >= self._window_end_t:
                fired_command, fired_confidence = self._classify_centered_window(now)
                self._state = "still"

        return PredictorStep(
            state=self._state,
            activity=activity,
            fired_command=fired_command,
            fired_confidence=fired_confidence,
            last_probs=self._last_probs,
            last_prediction=self._last_prediction,
            last_confidence=self._last_confidence,
        )
