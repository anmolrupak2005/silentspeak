"""Geometric and blendshape feature extraction, normalisation, and augmentation."""

from __future__ import annotations

from typing import Mapping

import numpy as np

from lipread.config import (
    INNER_LIP_IDX,
    LEFT_EYE_CORNER_IDX,
    LEFT_MOUTH_CORNER_IDX,
    LIP_IDX,
    LOWER_INNER_LIP_IDX,
    OUTER_LIP_IDX,
    RIGHT_EYE_CORNER_IDX,
    RIGHT_MOUTH_CORNER_IDX,
    UPPER_INNER_LIP_IDX,
)

# 27 mouth/jaw blendshapes in a fixed order
BLENDSHAPE_NAMES: tuple[str, ...] = (
    "jawOpen",
    "jawForward",
    "jawLeft",
    "jawRight",
    "mouthClose",
    "mouthFunnel",
    "mouthPucker",
    "mouthLeft",
    "mouthRight",
    "mouthSmileLeft",
    "mouthSmileRight",
    "mouthFrownLeft",
    "mouthFrownRight",
    "mouthDimpleLeft",
    "mouthDimpleRight",
    "mouthStretchLeft",
    "mouthStretchRight",
    "mouthRollLower",
    "mouthRollUpper",
    "mouthShrugLower",
    "mouthShrugUpper",
    "mouthPressLeft",
    "mouthPressRight",
    "mouthLowerDownLeft",
    "mouthLowerDownRight",
    "mouthUpperUpLeft",
    "mouthUpperUpRight",
)

NUM_LIP_POINTS = len(LIP_IDX)  # 40
NUM_COORD_FEATURES = NUM_LIP_POINTS * 2  # 80
NUM_BLENDSHAPE_FEATURES = len(BLENDSHAPE_NAMES)  # 27
FRAME_FEATURE_DIM = NUM_COORD_FEATURES + NUM_BLENDSHAPE_FEATURES  # 107
SEQUENCE_FEATURE_DIM = FRAME_FEATURE_DIM * 2  # 214

_LIP_IDX_ARRAY = np.array(LIP_IDX, dtype=np.int64)


def _ring_mirror_order(ring_size: int = 20) -> list[int]:
    """Mirror permutation for a 20-point lip ring: i -> 10-i (i<=10), i -> 30-i (i>10)."""
    return [10 - i if i <= 10 else 30 - i for i in range(ring_size)]


_RING_MIRROR = _ring_mirror_order(20)
_LIP_MIRROR_ORDER = np.array(
    _RING_MIRROR + [20 + j for j in _RING_MIRROR],
    dtype=np.int64,
)

_BLENDSHAPE_INDEX = {name: idx for idx, name in enumerate(BLENDSHAPE_NAMES)}
_LR_BLENDSHAPE_PAIRS: tuple[tuple[int, int], ...] = tuple(
    (_BLENDSHAPE_INDEX[left], _BLENDSHAPE_INDEX[right])
    for left, right in (
        ("jawLeft", "jawRight"),
        ("mouthLeft", "mouthRight"),
        ("mouthSmileLeft", "mouthSmileRight"),
        ("mouthFrownLeft", "mouthFrownRight"),
        ("mouthDimpleLeft", "mouthDimpleRight"),
        ("mouthStretchLeft", "mouthStretchRight"),
        ("mouthPressLeft", "mouthPressRight"),
        ("mouthLowerDownLeft", "mouthLowerDownRight"),
        ("mouthUpperUpLeft", "mouthUpperUpRight"),
    )
)


def _eye_vector_and_distance(points: np.ndarray) -> tuple[np.ndarray, float]:
    vec = np.asarray(points[RIGHT_EYE_CORNER_IDX], dtype=np.float64) - np.asarray(
        points[LEFT_EYE_CORNER_IDX], dtype=np.float64
    )
    dist = float(np.linalg.norm(vec))
    return vec, max(dist, 1e-6)


PUCKER_ACTIVITY_WEIGHT = 0.15


def mouth_open_ratio(points: np.ndarray) -> float:
    """Return distance between inner lip landmarks 13 and 14 divided by eye distance."""
    _, eye_dist = _eye_vector_and_distance(points)
    p13 = np.asarray(points[UPPER_INNER_LIP_IDX], dtype=np.float64)
    p14 = np.asarray(points[LOWER_INNER_LIP_IDX], dtype=np.float64)
    return float(np.linalg.norm(p13 - p14) / eye_dist)


def mouth_width_ratio(points: np.ndarray) -> float:
    """Return distance between outer mouth corners 61 and 291 divided by eye distance."""
    _, eye_dist = _eye_vector_and_distance(points)
    p61 = np.asarray(points[LEFT_MOUTH_CORNER_IDX], dtype=np.float64)
    p291 = np.asarray(points[RIGHT_MOUTH_CORNER_IDX], dtype=np.float64)
    return float(np.linalg.norm(p61 - p291) / eye_dist)


def lip_activity_signals(
    points: np.ndarray,
    blendshapes: Mapping[str, float] | None = None,
) -> tuple[float, float, float]:
    """Return (mouth_open_ratio, mouth_width_ratio, mouthPucker) for lip VAD."""
    open_r = mouth_open_ratio(points)
    width_r = mouth_width_ratio(points)
    pucker = float((blendshapes or {}).get("mouthPucker", 0.0))
    return open_r, width_r, pucker


def combined_lip_activity(
    open_ratios: list[float] | np.ndarray,
    width_ratios: list[float] | np.ndarray,
    puckers: list[float] | np.ndarray,
    pucker_weight: float = PUCKER_ACTIVITY_WEIGHT,
) -> float:
    """Combine vertical opening, horizontal width, and pucker std over a window."""
    if len(open_ratios) < 2:
        return 0.0
    std_open = float(np.std(open_ratios))
    std_width = float(np.std(width_ratios))
    std_pucker = float(np.std(puckers)) * float(pucker_weight)
    return float(np.sqrt(std_open * std_open + std_width * std_width + std_pucker * std_pucker))


def frame_features(
    points: np.ndarray,
    blendshapes: Mapping[str, float] | None = None,
) -> np.ndarray:
    """Extract 107 invariant per-frame features (80 normalised lip coords + 27 blendshapes)."""
    pts = np.asarray(points, dtype=np.float64)
    eye_vec, eye_dist = _eye_vector_and_distance(pts)

    # Rotate by -theta so the eye line is horizontal along +x
    theta = float(np.arctan2(eye_vec[1], eye_vec[0]))
    c, s = np.cos(-theta), np.sin(-theta)
    rot_t = np.array([[c, s], [-s, c]], dtype=np.float64)  # R^T for row vectors

    lip = pts[_LIP_IDX_ARRAY]  # (40, 2)
    lip = lip - lip.mean(axis=0, keepdims=True)
    lip = (lip @ rot_t) / eye_dist
    coord_feats = lip.reshape(-1)  # (80,)

    bs_map = blendshapes or {}
    bs_feats = np.array(
        [float(bs_map.get(name, 0.0)) for name in BLENDSHAPE_NAMES],
        dtype=np.float64,
    )

    return np.concatenate([coord_feats, bs_feats]).astype(np.float32)


def _resample_time(frames: np.ndarray, seq_len: int) -> np.ndarray:
    """Linearly interpolate (N, D) frames along time axis to (seq_len, D)."""
    arr = np.asarray(frames, dtype=np.float32)
    if arr.ndim != 2:
        raise ValueError(f"Expected 2D frames array (N, D), got shape {arr.shape}")
    n_frames, feat_dim = arr.shape
    if n_frames == 0:
        raise ValueError("Cannot resample an empty sequence of frames.")
    if n_frames == 1:
        return np.repeat(arr, seq_len, axis=0)
    if n_frames == seq_len:
        return arr.copy()

    src_t = np.linspace(0.0, 1.0, num=n_frames, dtype=np.float64)
    dst_t = np.linspace(0.0, 1.0, num=seq_len, dtype=np.float64)

    # Vectorised linear interpolation along axis 0
    idx_hi = np.searchsorted(src_t, dst_t, side="right")
    idx_hi = np.clip(idx_hi, 1, n_frames - 1)
    idx_lo = idx_hi - 1
    denom = src_t[idx_hi] - src_t[idx_lo]
    alpha = ((dst_t - src_t[idx_lo]) / denom)[:, None].astype(np.float32)
    out = (1.0 - alpha) * arr[idx_lo] + alpha * arr[idx_hi]
    return out.astype(np.float32)


def build_sequence(frames: np.ndarray, seq_len: int = 30) -> np.ndarray:
    """Build a (seq_len, 214) sequence from raw (N, 107) per-frame features.

    Steps:
      1. Linearly resample in time to seq_len steps.
      2. Subtract the clip's temporal mean from all 107 features (80 lip coordinates
         and 27 blendshapes) to remove static resting-pose and session drift.
      3. Append frame-to-frame deltas across all 107 features.
    """
    seq = _resample_time(frames, seq_len=seq_len)
    if seq.shape[1] != FRAME_FEATURE_DIM:
        raise ValueError(
            f"Expected {FRAME_FEATURE_DIM} features per frame, got {seq.shape[1]}"
        )

    # Speaker & resting-pose normalisation across all 107 channels (80 coords + 27 blendshapes)
    seq -= seq.mean(axis=0, keepdims=True)

    # Frame-to-frame deltas (zero at t=0)
    deltas = np.zeros_like(seq, dtype=np.float32)
    if seq_len > 1:
        deltas[1:] = seq[1:] - seq[:-1]

    return np.concatenate([seq, deltas], axis=1).astype(np.float32)


def std_floor() -> np.ndarray:
    """Per-feature minimum standard deviation (shape 214) for standardisation.

    - Coordinates (0..80) and coordinate deltas (107..187): 1e-3
    - Blendshape values (80..107): 2e-2
    - Blendshape deltas (187..214): 5e-3
    """
    floor = np.empty(SEQUENCE_FEATURE_DIM, dtype=np.float32)
    floor[:NUM_COORD_FEATURES] = 1e-3
    floor[NUM_COORD_FEATURES:FRAME_FEATURE_DIM] = 2e-2
    floor[FRAME_FEATURE_DIM : FRAME_FEATURE_DIM + NUM_COORD_FEATURES] = 1e-3
    floor[FRAME_FEATURE_DIM + NUM_COORD_FEATURES :] = 5e-3
    return floor


def mirror(frames: np.ndarray) -> np.ndarray:
    """Horizontally mirror per-frame features (shape (107,) or (N, 107)).

    Flips x coordinates, reorders each 20-point lip ring (i -> 10-i for i<=10,
    i -> 30-i for i>10), and swaps all Left/Right blendshape pairs.
    """
    arr = np.asarray(frames, dtype=np.float32)
    is_1d = arr.ndim == 1
    if is_1d:
        arr = arr[None, :]
    elif arr.ndim != 2:
        raise ValueError(f"Expected 1D or 2D array, got shape {arr.shape}")

    if arr.shape[1] != FRAME_FEATURE_DIM:
        raise ValueError(
            f"Expected {FRAME_FEATURE_DIM} features, got {arr.shape[1]}"
        )

    out = arr.copy()
    coords = out[:, :NUM_COORD_FEATURES].reshape(-1, NUM_LIP_POINTS, 2)
    coords[:, :, 0] = -coords[:, :, 0]
    coords = coords[:, _LIP_MIRROR_ORDER, :]
    out[:, :NUM_COORD_FEATURES] = coords.reshape(-1, NUM_COORD_FEATURES)

    bs = out[:, NUM_COORD_FEATURES:].copy()
    for left_i, right_i in _LR_BLENDSHAPE_PAIRS:
        bs[:, left_i], bs[:, right_i] = (
            out[:, NUM_COORD_FEATURES + right_i],
            out[:, NUM_COORD_FEATURES + left_i],
        )
    out[:, NUM_COORD_FEATURES:] = bs

    return out[0] if is_1d else out


def _speed_warp(frames: np.ndarray, alpha: float) -> np.ndarray:
    """Smoothly warp playback speed along time via monotonic quadratic mapping.

    Maps t in [0, 1] -> t + alpha * t * (1 - t) (strictly increasing for |alpha| < 1),
    speeding up the first half and slowing the second half (or vice versa).
    """
    n_frames = len(frames)
    if n_frames <= 2 or abs(alpha) < 1e-6:
        return frames
    src_t = np.linspace(0.0, 1.0, num=n_frames, dtype=np.float64)
    dst_t = np.clip(src_t + alpha * src_t * (1.0 - src_t), 0.0, 1.0)
    idx_hi = np.clip(np.searchsorted(src_t, dst_t, side="right"), 1, n_frames - 1)
    idx_lo = idx_hi - 1
    denom = src_t[idx_hi] - src_t[idx_lo]
    w = ((dst_t - src_t[idx_lo]) / denom)[:, None].astype(np.float32)
    return ((1.0 - w) * frames[idx_lo] + w * frames[idx_hi]).astype(np.float32)


def augment(
    frames: np.ndarray,
    rng: np.random.Generator | None = None,
) -> np.ndarray:
    """Apply realistic temporal and geometric augmentations to an (N, 107) clip.

    - Crop up to 10% from each end
    - Smooth monotonic speed-warp along time
    - Randomly drop ~10% of frames
    - Scale lip coordinates by 0.92..1.08
    - Add small Gaussian noise
    - Mirror horizontally with 50% probability
    """
    if rng is None:
        rng = np.random.default_rng()

    out = np.asarray(frames, dtype=np.float32).copy()
    n = len(out)
    if n == 0:
        return out

    # 1. Crop up to 10% from each end
    max_crop = int(np.floor(0.10 * n))
    if max_crop > 0 and n > 2:
        start = int(rng.integers(0, max_crop + 1))
        end = n - int(rng.integers(0, max_crop + 1))
        if end - start >= 2:
            out = out[start:end]

    # 2. Smooth speed-warp along time (faster onset / slower offset or vice versa)
    if len(out) > 3:
        warp_alpha = float(rng.uniform(-0.35, 0.35))
        out = _speed_warp(out, warp_alpha)

    # 3. Randomly drop ~10% of frames
    if len(out) > 3:
        keep_mask = rng.random(len(out)) >= 0.10
        if int(keep_mask.sum()) >= 2:
            out = out[keep_mask]

    # 4. Scale coordinates by 0.92..1.08
    scale = float(rng.uniform(0.92, 1.08))
    out[:, :NUM_COORD_FEATURES] *= scale

    # 5. Add small Gaussian noise
    coord_noise = rng.normal(0.0, 0.003, size=out[:, :NUM_COORD_FEATURES].shape).astype(
        np.float32
    )
    bs_noise = rng.normal(0.0, 0.008, size=out[:, NUM_COORD_FEATURES:].shape).astype(
        np.float32
    )
    out[:, :NUM_COORD_FEATURES] += coord_noise
    out[:, NUM_COORD_FEATURES:] = np.clip(out[:, NUM_COORD_FEATURES:] + bs_noise, 0.0, 1.0)

    # 6. Mirror with 50% chance
    if rng.random() < 0.5:
        out = mirror(out)

    return out.astype(np.float32)
