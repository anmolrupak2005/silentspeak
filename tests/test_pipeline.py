"""SilentSpeak Phase 6: End-to-end synthetic pipeline tests (no camera needed).

Run with:
    python -m tests.test_pipeline
"""

from __future__ import annotations

import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np

from lipread.config import (
    COMMANDS_PATH,
    INNER_LIP_IDX,
    LEFT_EYE_CORNER_IDX,
    OUTER_LIP_IDX,
    PROJECT_ROOT,
    RIGHT_EYE_CORNER_IDX,
    load_config,
)
from lipread.features import (
    BLENDSHAPE_NAMES,
    FRAME_FEATURE_DIM,
    SEQUENCE_FEATURE_DIM,
    augment,
    build_sequence,
    frame_features,
    lip_activity_signals,
    mirror,
    mouth_open_ratio,
    std_floor,
)
from lipread.model import load_bundle
from lipread.predictor import LivePredictor
from collect import save_clip
from live import classify_clip, format_top3, save_debug_clip

NUM_LANDMARKS = 478
_RING_ANGLES = np.array([np.pi - i * (2.0 * np.pi / 20.0) for i in range(20)], dtype=np.float64)


def _command_kinematics(command: str, u: float) -> tuple[float, float, float, dict[str, float]]:
    """Return (openness, width_scale, lip_thickness, blendshapes) at normalised time u in [0, 1].

    Active word motion is concentrated in u in [0.20, 0.80] so that a 1.5 s window
    centred on a word matches the live VAD segmentation used by LivePredictor.
    """
    bs: dict[str, float] = {name: 0.0 for name in BLENDSHAPE_NAMES}

    # Smooth window s in [0, 1] inside u in [0.20, 0.80]
    if 0.20 <= u <= 0.80:
        s = (u - 0.20) / 0.60
        env = float(np.sin(np.pi * s))
    else:
        s = 0.0
        env = 0.0

    # Base resting geometry (in eye-distance units)
    openness = 0.014  # half-height of inner lip opening (mouth_open_ratio = 2 * openness)
    width_scale = 1.0
    lip_thickness = 0.042

    if command == "idle":
        # Subtle resting micro-movements (well below motion gate)
        micro = 0.0012 * float(np.sin(2.0 * np.pi * u))
        openness = 0.014 + micro
        width_scale = 1.0 + 0.015 * float(np.cos(2.0 * np.pi * u))
        bs["mouthClose"] = 0.20
        bs["mouthSmileLeft"] = 0.05
        bs["mouthSmileRight"] = 0.05
        return openness, width_scale, lip_thickness, bs

    if command == "open":
        # Tall oval opening peaking early-mid
        peak = float(np.exp(-0.5 * ((s - 0.38) / 0.18) ** 2)) * env
        openness += 0.085 * peak
        width_scale -= 0.08 * peak
        bs["jawOpen"] = 0.78 * peak
        bs["mouthFunnel"] = 0.35 * peak
        bs["mouthLowerDownLeft"] = 0.30 * peak
        bs["mouthLowerDownRight"] = 0.30 * peak

    elif command == "close":
        # Early funnel opening followed by firm lip press and roll
        early = float(np.exp(-0.5 * ((s - 0.28) / 0.15) ** 2)) * env
        late = float(np.exp(-0.5 * ((s - 0.72) / 0.16) ** 2)) * env
        openness += 0.050 * early
        width_scale -= 0.10 * early
        lip_thickness -= 0.012 * late
        bs["jawOpen"] = 0.32 * early
        bs["mouthFunnel"] = 0.45 * early
        bs["mouthClose"] = 0.65 * late
        bs["mouthPressLeft"] = 0.70 * late
        bs["mouthPressRight"] = 0.70 * late
        bs["mouthRollLower"] = 0.55 * late
        bs["mouthRollUpper"] = 0.50 * late

    elif command == "next":
        # Crisp wide horizontal stretch with medium-high centre opening
        peak = float(np.exp(-0.5 * ((s - 0.50) / 0.17) ** 2)) * env
        openness += 0.068 * peak
        width_scale += 0.26 * peak
        bs["jawOpen"] = 0.45 * peak
        bs["mouthStretchLeft"] = 0.78 * peak
        bs["mouthStretchRight"] = 0.78 * peak
        bs["mouthSmileLeft"] = 0.52 * peak
        bs["mouthSmileRight"] = 0.52 * peak

    elif command == "back":
        # Late wide jaw drop with upper/lower lip pull
        peak = float(np.exp(-0.5 * ((s - 0.64) / 0.17) ** 2)) * env
        openness += 0.092 * peak
        width_scale += 0.14 * peak
        bs["jawOpen"] = 0.85 * peak
        bs["mouthLowerDownLeft"] = 0.68 * peak
        bs["mouthLowerDownRight"] = 0.68 * peak
        bs["mouthUpperUpLeft"] = 0.60 * peak
        bs["mouthUpperUpRight"] = 0.60 * peak

    elif command == "play":
        # Brief initial bilabial press then wide smiling burst
        press = float(np.exp(-0.5 * ((s - 0.18) / 0.10) ** 2)) * env
        burst = float(np.exp(-0.5 * ((s - 0.58) / 0.18) ** 2)) * env
        openness += 0.062 * burst - 0.008 * press
        width_scale += 0.28 * burst - 0.06 * press
        bs["mouthPressLeft"] = 0.65 * press
        bs["mouthPressRight"] = 0.65 * press
        bs["jawOpen"] = 0.42 * burst
        bs["mouthSmileLeft"] = 0.82 * burst
        bs["mouthSmileRight"] = 0.82 * burst
        bs["mouthDimpleLeft"] = 0.45 * burst
        bs["mouthDimpleRight"] = 0.45 * burst

    elif command == "stop":
        # Early narrow sibilant, mid deep drop, sharp final press
        sibilant = float(np.exp(-0.5 * ((s - 0.18) / 0.10) ** 2)) * env
        drop = float(np.exp(-0.5 * ((s - 0.50) / 0.14) ** 2)) * env
        close_p = float(np.exp(-0.5 * ((s - 0.82) / 0.10) ** 2)) * env
        openness += 0.080 * drop + 0.018 * sibilant - 0.008 * close_p
        width_scale += 0.10 * sibilant - 0.12 * close_p
        bs["mouthStretchLeft"] = 0.40 * sibilant
        bs["mouthStretchRight"] = 0.40 * sibilant
        bs["jawOpen"] = 0.72 * drop
        bs["mouthPressLeft"] = 0.78 * close_p
        bs["mouthPressRight"] = 0.78 * close_p
        bs["mouthClose"] = 0.62 * close_p

    elif command == "up":
        # Fast early jaw open transitioning into tight rounded pucker + shrug
        early = float(np.exp(-0.5 * ((s - 0.30) / 0.14) ** 2)) * env
        puck = float(np.exp(-0.5 * ((s - 0.68) / 0.16) ** 2)) * env
        openness += 0.072 * early + 0.012 * puck
        width_scale -= 0.28 * puck
        lip_thickness += 0.015 * puck
        bs["jawOpen"] = 0.60 * early
        bs["mouthPucker"] = 0.82 * puck
        bs["mouthShrugUpper"] = 0.68 * puck
        bs["mouthShrugLower"] = 0.62 * puck

    elif command == "down":
        # Big forward jaw drop followed by deep rounded frown/funnel
        drop = float(np.exp(-0.5 * ((s - 0.36) / 0.16) ** 2)) * env
        funnel = float(np.exp(-0.5 * ((s - 0.72) / 0.16) ** 2)) * env
        openness += 0.095 * drop + 0.025 * funnel
        width_scale -= 0.24 * funnel
        bs["jawOpen"] = 0.82 * drop
        bs["jawForward"] = 0.65 * drop
        bs["mouthFunnel"] = 0.78 * funnel
        bs["mouthFrownLeft"] = 0.64 * funnel
        bs["mouthFrownRight"] = 0.64 * funnel

    elif command == "yes":
        # Two-pulse smiling/stretching oscillation
        pulse1 = float(np.exp(-0.5 * ((s - 0.30) / 0.11) ** 2)) * env
        pulse2 = float(np.exp(-0.5 * ((s - 0.68) / 0.11) ** 2)) * env
        dual = pulse1 + 0.85 * pulse2
        openness += 0.056 * dual
        width_scale += 0.30 * env
        bs["jawOpen"] = 0.40 * dual
        bs["mouthSmileLeft"] = 0.75 * env
        bs["mouthSmileRight"] = 0.75 * env
        bs["mouthDimpleLeft"] = 0.60 * env
        bs["mouthDimpleRight"] = 0.60 * env
        bs["mouthStretchLeft"] = 0.45 * dual
        bs["mouthStretchRight"] = 0.45 * dual

    elif command == "no":
        # Sustained strong lip rounding / pucker peaking late
        round_env = float(np.exp(-0.5 * ((s - 0.60) / 0.22) ** 2)) * env
        openness += 0.054 * round_env
        width_scale -= 0.34 * round_env
        lip_thickness += 0.018 * round_env
        bs["jawOpen"] = 0.36 * round_env
        bs["mouthPucker"] = 0.88 * round_env
        bs["mouthFunnel"] = 0.74 * round_env
        bs["mouthRollUpper"] = 0.45 * round_env

    else:
        raise ValueError(f"Unknown synthetic command: {command!r}")

    return openness, width_scale, lip_thickness, bs


def generate_synthetic_face(
    openness: float,
    width_scale: float = 1.0,
    lip_thickness: float = 0.042,
    center: tuple[float, float] = (320.0, 240.0),
    eye_dist: float = 140.0,
    tilt_rad: float = 0.0,
    noise_std: float = 0.0,
    rng: np.random.Generator | None = None,
) -> np.ndarray:
    """Generate a synthetic (478, 2) face with eye corners and two 20-point lip ellipse rings."""
    pts = np.zeros((NUM_LANDMARKS, 2), dtype=np.float64)

    # Canonical eye corners (distance = 1.0, horizontal along +x)
    pts[LEFT_EYE_CORNER_IDX] = np.array([-0.5, -0.35], dtype=np.float64)
    pts[RIGHT_EYE_CORNER_IDX] = np.array([0.5, -0.35], dtype=np.float64)

    # Canonical mouth ellipse parameters
    mouth_cy = 0.26
    inner_rx = max(0.10, 0.24 * width_scale)
    inner_ry = max(0.006, openness)
    outer_rx = inner_rx + 0.055 * width_scale
    outer_ry = inner_ry + lip_thickness

    cos_a = np.cos(_RING_ANGLES)
    sin_a = np.sin(_RING_ANGLES)

    outer_xy = np.stack([outer_rx * cos_a, mouth_cy + outer_ry * sin_a], axis=1)
    inner_xy = np.stack([inner_rx * cos_a, mouth_cy + inner_ry * sin_a], axis=1)

    pts[list(OUTER_LIP_IDX)] = outer_xy
    pts[list(INNER_LIP_IDX)] = inner_xy

    # Apply random/configured scale, rotation (tilt), and translation
    c, s = np.cos(tilt_rad), np.sin(tilt_rad)
    rot_t = np.array([[c, s], [-s, c]], dtype=np.float64)
    pts = (pts * eye_dist) @ rot_t + np.array(center, dtype=np.float64)

    if noise_std > 0.0:
        gen = rng if rng is not None else np.random.default_rng()
        pts += gen.normal(0.0, noise_std, size=pts.shape)

    return pts.astype(np.float32)


def generate_synthetic_clip(
    command: str,
    rng: np.random.Generator,
    clip_seconds: float = 1.5,
    fps: float = 24.0,
    return_ratios: bool = False,
) -> tuple[np.ndarray, float] | tuple[np.ndarray, float, np.ndarray]:
    """Generate one synthetic clip of (N, 107) frame features with random pose/scale/noise."""
    n_frames = max(10, int(round(clip_seconds * fps)))
    # Random per-clip head pose, scale, and small timing/amplitude jitter
    center = (
        float(rng.uniform(220.0, 420.0)),
        float(rng.uniform(170.0, 310.0)),
    )
    eye_dist = float(rng.uniform(100.0, 190.0))
    tilt_rad = float(rng.uniform(-0.30, 0.30))
    amp_jitter = float(rng.uniform(0.90, 1.12))
    time_shift = float(rng.uniform(-0.04, 0.04))

    frames = np.empty((n_frames, FRAME_FEATURE_DIM), dtype=np.float32)
    ratios = np.empty(n_frames, dtype=np.float32)

    for i in range(n_frames):
        u = float(np.clip(i / max(n_frames - 1, 1) + time_shift, 0.0, 1.0))
        openness, width_scale, lip_thickness, bs = _command_kinematics(command, u)
        if command != "idle":
            openness = 0.014 + (openness - 0.014) * amp_jitter
            width_scale = 1.0 + (width_scale - 1.0) * amp_jitter

        # Small per-frame head drift + landmark noise
        frame_center = (
            center[0] + float(rng.normal(0.0, 1.2)),
            center[1] + float(rng.normal(0.0, 1.2)),
        )
        frame_tilt = tilt_rad + float(rng.normal(0.0, 0.008))
        pts = generate_synthetic_face(
            openness=openness,
            width_scale=width_scale,
            lip_thickness=lip_thickness,
            center=frame_center,
            eye_dist=eye_dist,
            tilt_rad=frame_tilt,
            noise_std=0.25,
            rng=rng,
        )

        noisy_bs = {
            k: float(np.clip(v + rng.normal(0.0, 0.015), 0.0, 1.0))
            for k, v in bs.items()
        }
        frames[i] = frame_features(pts, noisy_bs)
        ratios[i] = mouth_open_ratio(pts)

    if return_ratios:
        return frames, float(fps), ratios
    return frames, float(fps)


class TestSilentSpeakPipeline(unittest.TestCase):
    """End-to-end test suite covering features, training subprocess, and LivePredictor."""

    def test_feature_invariance_mirror_and_sequence_shape(self) -> None:
        """Features must be invariant to tilt/scale/position; mirror(mirror(x))==x; shape 30x214."""
        bs = {name: (idx + 1) / (len(BLENDSHAPE_NAMES) + 1) for idx, name in enumerate(BLENDSHAPE_NAMES)}

        base_pts = generate_synthetic_face(
            openness=0.075,
            width_scale=1.18,
            center=(320.0, 240.0),
            eye_dist=140.0,
            tilt_rad=0.0,
            noise_std=0.0,
        )
        transformed_pts = generate_synthetic_face(
            openness=0.075,
            width_scale=1.18,
            center=(512.7, 133.4),
            eye_dist=235.0,
            tilt_rad=0.47,
            noise_std=0.0,
        )

        f_base = frame_features(base_pts, bs)
        f_trans = frame_features(transformed_pts, bs)

        self.assertEqual(f_base.shape, (FRAME_FEATURE_DIM,))
        self.assertEqual(f_trans.shape, (FRAME_FEATURE_DIM,))
        np.testing.assert_allclose(f_base, f_trans, atol=1e-5)

        # mouth_open_ratio invariance
        r_base = mouth_open_ratio(base_pts)
        r_trans = mouth_open_ratio(transformed_pts)
        self.assertAlmostEqual(r_base, r_trans, places=5)
        self.assertAlmostEqual(r_base, 2.0 * 0.075, places=5)

        # mirror(mirror(x)) == x for both 1D (107,) and 2D (N, 107)
        rng = np.random.default_rng(123)
        vec = rng.standard_normal(FRAME_FEATURE_DIM).astype(np.float32)
        np.testing.assert_allclose(mirror(mirror(vec)), vec, atol=1e-6)

        clip, _ = generate_synthetic_clip("next", rng)
        np.testing.assert_allclose(mirror(mirror(clip)), clip, atol=1e-6)

        # Verify mirror actually changes asymmetric blendshapes & x coords
        asym = vec.copy()
        asym[80 + BLENDSHAPE_NAMES.index("mouthSmileLeft")] = 0.9
        asym[80 + BLENDSHAPE_NAMES.index("mouthSmileRight")] = 0.1
        mirrored = mirror(asym)
        self.assertAlmostEqual(float(mirrored[80 + BLENDSHAPE_NAMES.index("mouthSmileLeft")]), 0.1, places=5)
        self.assertAlmostEqual(float(mirrored[80 + BLENDSHAPE_NAMES.index("mouthSmileRight")]), 0.9, places=5)

        # Sequence shape, static-offset invariance, & std_floor checks
        seq = build_sequence(clip, seq_len=30)
        self.assertEqual(seq.shape, (30, SEQUENCE_FEATURE_DIM))
        # Adding a constant resting blendshape drift must not change build_sequence()
        drifted_clip = clip.copy()
        drifted_clip[:, 80:] += 0.15
        np.testing.assert_allclose(build_sequence(drifted_clip, seq_len=30), seq, atol=1e-5)
        # Any completely static clip must produce all zeros (zero movement)
        static_clip = np.repeat(clip[:1], 30, axis=0)
        np.testing.assert_allclose(build_sequence(static_clip, seq_len=30), 0.0, atol=1e-6)

        floor = std_floor()
        self.assertEqual(floor.shape, (SEQUENCE_FEATURE_DIM,))
        self.assertAlmostEqual(float(floor[0]), 1e-3, places=7)
        self.assertAlmostEqual(float(floor[80]), 2e-2, places=7)
        self.assertAlmostEqual(float(floor[107]), 1e-3, places=7)
        self.assertAlmostEqual(float(floor[187]), 5e-3, places=7)

        # Augmentation preserves feature dim and produces finite values
        aug = augment(clip, rng)
        self.assertEqual(aug.ndim, 2)
        self.assertEqual(aug.shape[1], FRAME_FEATURE_DIM)
        self.assertTrue(np.all(np.isfinite(aug)))

    def test_train_subprocess_and_live_predictor_stream(self) -> None:
        """Train on 30 synthetic clips/class via train.py subprocess, then test LivePredictor stream."""
        cfg = load_config(COMMANDS_PATH)
        rng = np.random.default_rng(2025)
        clips_per_class = 30

        with tempfile.TemporaryDirectory(prefix="silentspeak_test_") as tmp:
            tmp_path = Path(tmp)
            data_dir = tmp_path / "data"
            model_out = tmp_path / "models" / "lipreader.pt"
            outputs_dir = tmp_path / "outputs"

            for cmd in cfg.class_names:
                cmd_dir = data_dir / cmd
                cmd_dir.mkdir(parents=True, exist_ok=True)
                for idx in range(clips_per_class):
                    frames, fps = generate_synthetic_clip(
                        cmd,
                        rng=rng,
                        clip_seconds=cfg.clip_seconds,
                        fps=24.0,
                    )
                    np.savez_compressed(
                        cmd_dir / f"clip_{idx:03d}.npz",
                        frames=frames,
                        fps=np.float32(fps),
                    )

            # Run train.py as a subprocess
            cmd_line = [
                sys.executable,
                str(PROJECT_ROOT / "train.py"),
                "--data-dir",
                str(data_dir),
                "--commands",
                str(COMMANDS_PATH),
                "--model-out",
                str(model_out),
                "--outputs-dir",
                str(outputs_dir),
                "--epochs",
                "30",
                "--patience",
                "12",
                "--seed",
                "42",
                "--device",
                "cpu",
            ]
            proc = subprocess.run(
                cmd_line,
                cwd=str(PROJECT_ROOT),
                capture_output=True,
                text=True,
                check=False,
            )
            if proc.returncode != 0:
                self.fail(
                    f"train.py exited with code {proc.returncode}\n"
                    f"STDOUT:\n{proc.stdout}\nSTDERR:\n{proc.stderr}"
                )

            # Verify model and all training outputs were saved
            self.assertTrue(model_out.exists(), "Model bundle lipreader.pt was not saved.")
            self.assertTrue((outputs_dir / "confusion_matrix.png").exists())
            self.assertTrue((outputs_dir / "training_curves.png").exists())
            report_path = outputs_dir / "training_report.txt"
            self.assertTrue(report_path.exists())
            self.assertIn("BiLSTM + Attention", report_path.read_text(encoding="utf-8"))

            # Load trained bundle and run LivePredictor on:
            # "still, next, still, still, up, still, still"
            bundle = load_bundle(model_out, device="cpu")
            self.assertEqual(bundle.class_names, cfg.class_names)
            self.assertEqual(bundle.seq_len, cfg.seq_len)
            self.assertAlmostEqual(bundle.clip_seconds, cfg.clip_seconds, places=5)
            self.assertFalse(bundle.model.training)

            # Verify live.classify_clip matches bundle.predict_proba deterministically
            probe_frames, _ = generate_synthetic_clip("next", rng=np.random.default_rng(11))
            p_live_1 = classify_clip(bundle, probe_frames)
            p_live_2 = classify_clip(bundle, probe_frames)
            p_bundle = bundle.predict_proba(probe_frames)
            np.testing.assert_allclose(p_live_1, p_live_2, atol=0.0)
            np.testing.assert_allclose(p_live_1, p_bundle, atol=1e-6)
            self.assertIn("%", format_top3(p_live_1, bundle.class_names))
            dbg_path = save_debug_clip(tmp_path / "debug_clips", probe_frames, 24.0, p_live_1, bundle.class_names)
            self.assertTrue(dbg_path.exists())

            predictor = LivePredictor(bundle=bundle, gate=0.015, threshold=0.75)
            stream_segments = ["idle", "next", "idle", "idle", "up", "idle", "idle"]
            fps = 24.0
            dt = 1.0 / fps
            t = 0.0
            fired: list[str] = []

            stream_rng = np.random.default_rng(777)
            for seg in stream_segments:
                seg_frames, _, seg_ratios = generate_synthetic_clip(
                    seg,
                    rng=stream_rng,
                    clip_seconds=cfg.clip_seconds,
                    fps=fps,
                    return_ratios=True,
                )
                pucker_idx = 80 + BLENDSHAPE_NAMES.index("mouthPucker")
                for feat, ratio in zip(seg_frames, seg_ratios):
                    width_r = float(np.linalg.norm(feat[0:2] - feat[20:22]))
                    pucker = float(feat[pucker_idx])
                    step = predictor.update(
                        feat,
                        float(ratio),
                        timestamp=t,
                        width_ratio=width_r,
                        pucker=pucker,
                    )
                    if step.fired_command is not None:
                        fired.append(step.fired_command)
                    t += dt

            self.assertEqual(
                fired,
                ["next", "up"],
                f"Expected LivePredictor to fire exactly ['next', 'up'], got {fired}",
            )

    def test_collect_save_clip_and_predictor_guards(self) -> None:
        """Verify collect.save_clip 60% face gate and LivePredictor duration/idle/threshold guards."""
        rng = np.random.default_rng(99)
        sample_frames = [rng.standard_normal(FRAME_FEATURE_DIM).astype(np.float32) for _ in range(10)]

        with tempfile.TemporaryDirectory(prefix="silentspeak_collect_test_") as tmp:
            data_dir = Path(tmp)
            # 10 / 20 = 50% < 60% -> discarded
            saved_low, ratio_low = save_clip(data_dir, "next", sample_frames, total_frames=20, duration_s=1.5)
            self.assertIsNone(saved_low)
            self.assertAlmostEqual(ratio_low, 0.50, places=5)

            # 10 / 15 = 66.7% >= 60% -> saved with frames and fps
            saved_ok, ratio_ok = save_clip(data_dir, "next", sample_frames, total_frames=15, duration_s=1.5)
            self.assertIsNotNone(saved_ok)
            assert saved_ok is not None
            self.assertTrue(saved_ok.exists())
            self.assertGreaterEqual(ratio_ok, 0.60)
            with np.load(saved_ok) as npz:
                self.assertEqual(npz["frames"].shape, (10, FRAME_FEATURE_DIM))
                self.assertAlmostEqual(float(npz["fps"]), 10.0, places=3)

        # Mock bundle returning high-confidence "next" to test LivePredictor duration guards
        class _DummyBundle:
            class_names = ["idle", "next"]
            clip_seconds = 1.5

            def __init__(self, probs: np.ndarray) -> None:
                self._probs = probs

            def predict_proba(self, frames: np.ndarray) -> np.ndarray:
                return self._probs

        dummy_feat = np.zeros(FRAME_FEATURE_DIM, dtype=np.float32)
        fps = 20.0
        dt = 1.0 / fps

        # 1. Continuous movement > 2.5 s (normal talking) must NOT fire
        pred_long = LivePredictor(bundle=_DummyBundle(np.array([0.02, 0.98], dtype=np.float32)))
        t = 0.0
        fired_long: list[str] = []
        # 1 s still, 3.2 s oscillating talking, 1.5 s still
        for i in range(int(1.0 * fps)):
            step = pred_long.update(dummy_feat, 0.02, timestamp=t)
            if step.fired_command:
                fired_long.append(step.fired_command)
            t += dt
        for i in range(int(3.2 * fps)):
            r = 0.02 + 0.08 * (1.0 if i % 2 == 0 else 0.0)
            step = pred_long.update(dummy_feat, r, timestamp=t)
            if step.fired_command:
                fired_long.append(step.fired_command)
            t += dt
        for i in range(int(1.5 * fps)):
            step = pred_long.update(dummy_feat, 0.02, timestamp=t)
            if step.fired_command:
                fired_long.append(step.fired_command)
            t += dt
        self.assertEqual(fired_long, [], "Continuous talking (>2.5 s) should not fire a command.")

        # 2. Confidence below default 0.75 threshold must NOT fire
        pred_lowconf = LivePredictor(bundle=_DummyBundle(np.array([0.30, 0.70], dtype=np.float32)))
        t = 0.0
        fired_low: list[str] = []
        for i in range(int(1.0 * fps)):
            step = pred_lowconf.update(dummy_feat, 0.02, timestamp=t)
            if step.fired_command:
                fired_low.append(step.fired_command)
            t += dt
        for i in range(int(0.7 * fps)):
            r = 0.02 + 0.08 * float(np.sin(np.pi * i / (0.7 * fps)))
            step = pred_lowconf.update(dummy_feat, r, timestamp=t)
            if step.fired_command:
                fired_low.append(step.fired_command)
            t += dt
        for i in range(int(1.5 * fps)):
            step = pred_lowconf.update(dummy_feat, 0.02, timestamp=t)
            if step.fired_command:
                fired_low.append(step.fired_command)
            t += dt
        self.assertEqual(fired_low, [], "Confidence < 0.75 should not fire a command.")

        # 3. Pure lip pucker + width change (closed jaw, open_ratio constant) MUST trigger combined VAD
        pred_pucker = LivePredictor(bundle=_DummyBundle(np.array([0.05, 0.95], dtype=np.float32)))
        t = 0.0
        fired_pucker: list[str] = []
        for i in range(int(1.0 * fps)):
            step = pred_pucker.update(dummy_feat, 0.01, timestamp=t, width_ratio=0.55, pucker=0.05)
            if step.fired_command:
                fired_pucker.append(step.fired_command)
            t += dt
        for i in range(int(0.7 * fps)):
            env = float(np.sin(np.pi * i / (0.7 * fps)))
            step = pred_pucker.update(
                dummy_feat,
                0.01,  # jaw stays closed
                timestamp=t,
                width_ratio=0.55 - 0.10 * env,
                pucker=0.05 + 0.55 * env,
            )
            if step.fired_command:
                fired_pucker.append(step.fired_command)
            t += dt
        for i in range(int(1.8 * fps)):
            step = pred_pucker.update(dummy_feat, 0.01, timestamp=t, width_ratio=0.55, pucker=0.05)
            if step.fired_command:
                fired_pucker.append(step.fired_command)
            t += dt
        self.assertEqual(
            fired_pucker,
            ["next"],
            "Combined lip activity (width + pucker) should detect closed-jaw words.",
        )

        # 4. Idle prediction must NOT fire even at 99% confidence
        pred_idle = LivePredictor(bundle=_DummyBundle(np.array([0.99, 0.01], dtype=np.float32)))
        t = 0.0
        fired_idle: list[str] = []
        for i in range(int(1.0 * fps)):
            step = pred_idle.update(dummy_feat, 0.02, timestamp=t)
            if step.fired_command:
                fired_idle.append(step.fired_command)
            t += dt
        for i in range(int(0.7 * fps)):
            r = 0.02 + 0.08 * float(np.sin(np.pi * i / (0.7 * fps)))
            step = pred_idle.update(dummy_feat, r, timestamp=t)
            if step.fired_command:
                fired_idle.append(step.fired_command)
            t += dt
        for i in range(int(1.5 * fps)):
            step = pred_idle.update(dummy_feat, 0.02, timestamp=t)
            if step.fired_command:
                fired_idle.append(step.fired_command)
            t += dt
        self.assertEqual(fired_idle, [], "Idle class should never fire a command.")


def main() -> None:
    suite = unittest.defaultTestLoader.loadTestsFromTestCase(TestSilentSpeakPipeline)
    runner = unittest.TextTestRunner(verbosity=2)
    result = runner.run(suite)
    if not result.wasSuccessful():
        sys.exit(1)


if __name__ == "__main__":
    main()
