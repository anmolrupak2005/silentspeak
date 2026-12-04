"""SilentSpeak Phase 5: Real-time lip-reading app (auto VAD mode and clip mode)."""

from __future__ import annotations

import argparse
import time
from collections import deque
from datetime import datetime
from pathlib import Path

import cv2
import numpy as np
import torch

from lipread.config import (
    COMMANDS_PATH,
    FACE_LANDMARKER_PATH,
    MODEL_BUNDLE_PATH,
    PROJECT_ROOT,
    SPOTIFY_ACTIONS,
    load_config,
    run_action,
)
from lipread.face_tracker import FaceTracker, draw_mouth
from lipread.features import (
    build_sequence,
    combined_lip_activity,
    frame_features,
    lip_activity_signals,
)
from lipread.model import ModelBundle, load_bundle
from lipread.predictor import LivePredictor

GET_READY_SECONDS = 0.8
MIN_FACE_RATIO = 0.60
DEBUG_CLIPS_DIR = PROJECT_ROOT / "debug_clips"


def classify_clip(bundle: ModelBundle, frames: np.ndarray) -> np.ndarray:
    """Classify raw (N, 107) frame features using the exact training preprocessing.

    Steps match train.py:
      1. build_sequence(frames, seq_len=bundle.seq_len) -> (30, 214)
      2. Standardise with (bundle.mean, bundle.std) saved in lipreader.pt
      3. Run LipReader with model.eval() under torch.no_grad()
    """
    seq = build_sequence(frames, seq_len=bundle.seq_len)
    normed = (seq.astype(np.float32) - bundle.mean) / bundle.std
    tensor = torch.from_numpy(normed).unsqueeze(0).to(bundle.device)
    bundle.model.eval()
    with torch.no_grad():
        logits = bundle.model(tensor)
        probs = torch.softmax(logits, dim=-1).squeeze(0).cpu().numpy()
    return probs.astype(np.float32)


def format_top3(probs: np.ndarray, class_names: list[str]) -> str:
    """Format top-3 predicted classes and percentages for console output."""
    top3 = np.argsort(probs)[::-1][:3]
    parts = [f"{class_names[int(i)]}: {float(probs[i]) * 100:.1f}%" for i in top3]
    return ", ".join(parts)


def save_debug_clip(
    debug_dir: Path,
    frames: np.ndarray,
    fps: float,
    probs: np.ndarray,
    class_names: list[str],
) -> Path:
    """Save a live-captured clip to debug_clips/ for offline inspection."""
    debug_dir.mkdir(parents=True, exist_ok=True)
    best_idx = int(np.argmax(probs))
    best_name = class_names[best_idx]
    best_conf = float(probs[best_idx])
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S_%f")
    out_path = debug_dir / f"{timestamp}_{best_name}.npz"
    np.savez_compressed(
        out_path,
        frames=frames.astype(np.float32),
        fps=np.float32(fps),
        probs=probs.astype(np.float32),
        prediction=best_name,
        confidence=np.float32(best_conf),
    )
    return out_path


def _draw_live_hud(
    canvas: np.ndarray,
    mode: str,
    control_enabled: bool,
    spotify_mode: bool,
    state: str,
    activity: float,
    gate: float,
    fps: float,
    has_face: bool,
    mouth_box: tuple[int, int, int, int] | None,
    recognized_label: str | None,
    recognized_conf: float,
    class_names: list[str],
    probs: np.ndarray | None,
    clip_stage: str | None = None,
    clip_progress: float | None = None,
    action_toast: str = "",
) -> None:
    """Draw the live inference HUD onto canvas in-place."""
    h, w = canvas.shape[:2]

    # Top bar & top-3 probability card
    overlay = canvas.copy()
    cv2.rectangle(overlay, (0, 0), (w, 64), (20, 22, 28), -1)
    card_w, card_h = 270, 145
    cv2.rectangle(overlay, (w - card_w - 14, 78), (w - 14, 78 + card_h), (20, 22, 28), -1)
    cv2.addWeighted(overlay, 0.72, canvas, 0.28, 0, canvas)

    state_colors = {
        "still": (200, 200, 205),
        "speaking": (70, 255, 120),
        "waiting": (0, 215, 255),
    }
    state_color = state_colors.get(state, (255, 255, 255))

    profile_tag = " [SPOTIFY]" if spotify_mode else ""
    ctrl_badge = f"CONTROL: ON{profile_tag}" if control_enabled else f"CONTROL: OFF{profile_tag} (preview)"
    ctrl_color = (70, 255, 130) if control_enabled else (180, 190, 210)
    cv2.putText(
        canvas,
        f"SilentSpeak Live | Mode: {mode.upper()} | {ctrl_badge}",
        (16, 26),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.62,
        ctrl_color,
        2,
        cv2.LINE_AA,
    )

    hint = "Press SPACE to mouth 1 word | q quit" if mode == "clip" else "Mouth a command | q quit"
    cv2.putText(
        canvas,
        f"State: {state.upper():<8s} | Motion: {activity:.4f} (gate {gate:.3f}) | FPS: {fps:4.1f} | {hint}",
        (16, 52),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.5,
        state_color,
        1,
        cv2.LINE_AA,
    )

    # Motion bar below top bar (left side)
    bar_x1, bar_y1, bar_w, bar_h = 16, 78, 260, 14
    cv2.rectangle(canvas, (bar_x1, bar_y1), (bar_x1 + bar_w, bar_y1 + bar_h), (45, 45, 50), -1)
    scale_max = max(gate * 3.0, 0.05)
    fill_w = int(np.clip(activity / scale_max, 0.0, 1.0) * bar_w)
    bar_color = (70, 255, 120) if activity > gate else (120, 175, 235)
    cv2.rectangle(canvas, (bar_x1, bar_y1), (bar_x1 + fill_w, bar_y1 + bar_h), bar_color, -1)
    gate_x = int(bar_x1 + np.clip(gate / scale_max, 0.0, 1.0) * bar_w)
    cv2.line(canvas, (gate_x, bar_y1 - 3), (gate_x, bar_y1 + bar_h + 3), (0, 215, 255), 2)

    # No-face warning
    if not has_face:
        cv2.rectangle(canvas, (16, 104), (240, 142), (0, 0, 190), -1)
        cv2.putText(canvas, "NO FACE DETECTED", (26, 130), cv2.FONT_HERSHEY_SIMPLEX, 0.62, (255, 255, 255), 2, cv2.LINE_AA)

    # Recognised command above the mouth box
    if recognized_label and mouth_box is not None:
        x1, y1, _, _ = mouth_box
        tag = f"{recognized_label.upper()} ({recognized_conf * 100:.0f}%)"
        (tw, th), _ = cv2.getTextSize(tag, cv2.FONT_HERSHEY_SIMPLEX, 0.8, 2)
        tx = max(12, min(x1, w - tw - 20))
        ty = max(th + 76, y1 - 12)
        cv2.rectangle(canvas, (tx - 6, ty - th - 6), (tx + tw + 8, ty + 6), (20, 140, 60), -1)
        cv2.putText(canvas, tag, (tx, ty), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255, 255, 255), 2, cv2.LINE_AA)

    # Top-3 probability bars
    cx = w - card_w - 2
    cy = 102
    cv2.putText(canvas, "TOP-3 PROBABILITIES", (cx, cy), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (160, 205, 255), 1, cv2.LINE_AA)
    if probs is not None and len(probs) == len(class_names):
        top3 = np.argsort(probs)[::-1][:3]
        for rank, idx in enumerate(top3):
            p = float(probs[idx])
            name = class_names[int(idx)]
            ry = cy + 28 + rank * 34
            cv2.putText(
                canvas,
                f"{name:<7s} {p * 100:5.1f}%",
                (cx, ry),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.52,
                (240, 240, 245),
                1,
                cv2.LINE_AA,
            )
            bx1 = cx
            by1 = ry + 6
            bw = card_w - 26
            cv2.rectangle(canvas, (bx1, by1), (bx1 + bw, by1 + 8), (55, 55, 65), -1)
            fill = int(np.clip(p, 0.0, 1.0) * bw)
            col = (70, 255, 130) if rank == 0 else (100, 185, 245)
            cv2.rectangle(canvas, (bx1, by1), (bx1 + fill, by1 + 8), col, -1)
    else:
        cv2.putText(canvas, "Waiting for word...", (cx, cy + 36), cv2.FONT_HERSHEY_SIMPLEX, 0.52, (165, 165, 175), 1, cv2.LINE_AA)

    # Clip recording progress bar (clip mode: GET_READY or SPEAK)
    if clip_stage in ("GET_READY", "SPEAK") and clip_progress is not None:
        bw = 400
        bx1 = max(16, (w - bw) // 2)
        by1 = h - 84
        bg = (0, 165, 240) if clip_stage == "GET_READY" else (30, 155, 60)
        label = "GET READY..." if clip_stage == "GET_READY" else "SPEAK NOW..."
        cv2.rectangle(canvas, (bx1, by1), (bx1 + bw, by1 + 48), bg, -1)
        cv2.putText(canvas, label, (bx1 + 14, by1 + 28), cv2.FONT_HERSHEY_SIMPLEX, 0.72, (255, 255, 255), 2, cv2.LINE_AA)
        fill = int(np.clip(clip_progress, 0.0, 1.0) * (bw - 24))
        cv2.rectangle(canvas, (bx1 + 12, by1 + 36), (bx1 + bw - 12, by1 + 42), (25, 25, 25), -1)
        cv2.rectangle(canvas, (bx1 + 12, by1 + 36), (bx1 + 12 + fill, by1 + 42), (255, 255, 255), -1)

    if action_toast:
        cv2.putText(canvas, action_toast, (16, h - 18), cv2.FONT_HERSHEY_SIMPLEX, 0.58, (120, 255, 160), 2, cv2.LINE_AA)


def run_live(
    mode: str = "auto",
    control: bool = False,
    spotify: bool = False,
    gate: float = 0.015,
    threshold: float = 0.75,
    camera_index: int = 0,
    model_path: Path = MODEL_BUNDLE_PATH,
    landmarker_path: Path = FACE_LANDMARKER_PATH,
    commands_path: Path = COMMANDS_PATH,
    debug_dir: Path = DEBUG_CLIPS_DIR,
    width: int = 1280,
    height: int = 720,
) -> None:
    """Run SilentSpeak live lip-reading from the webcam."""
    cfg = load_config(commands_path)
    bundle = load_bundle(model_path, device="cpu")
    bundle.model.eval()
    predictor = LivePredictor(bundle=bundle, gate=gate, threshold=threshold)

    cap = cv2.VideoCapture(camera_index)
    if not cap.isOpened():
        raise RuntimeError(f"Could not open webcam index {camera_index}.")
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, width)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, height)

    fps_times: deque[float] = deque(maxlen=30)
    signal_history: deque[tuple[float, float, float, float]] = deque()

    # Clip mode state machine (mirrors collect.py: IDLE -> GET_READY 0.8s -> SPEAK 1.5s)
    clip_state = "IDLE"  # IDLE | GET_READY | SPEAK
    clip_state_start = 0.0
    clip_frames: list[np.ndarray] = []
    clip_total_frames = 0

    # Display state
    last_probs: np.ndarray | None = None
    recognized_label: str | None = None
    recognized_conf = 0.0
    recognized_until = 0.0
    action_toast = ""
    toast_until = 0.0
    last_face_t = time.perf_counter()

    def _trigger_command(cmd_name: str, conf: float, now_t: float) -> None:
        nonlocal recognized_label, recognized_conf, recognized_until, action_toast, toast_until
        recognized_label = cmd_name
        recognized_conf = conf
        recognized_until = now_t + 2.0

        spec = cfg.by_name.get(cmd_name)
        action = SPOTIFY_ACTIONS.get(cmd_name) if spotify else (spec.action if spec is not None else None)
        if action is None:
            action_toast = f"Recognised: {cmd_name} ({conf * 100:.1f}%)"
        elif control:
            ok_run = run_action(action)
            status = "ACTION RUN" if ok_run else "ACTION FAILED"
            action_toast = f"{status}: {cmd_name} -> {action['type']}:{action['value']}"
        else:
            action_toast = f"PREVIEW: {cmd_name} -> {action['type']}:{action['value']} (pass --control to execute)"
        toast_until = now_t + 2.5
        print(action_toast)

    window_name = "SilentSpeak - Live"

    try:
        with FaceTracker(model_path=landmarker_path) as tracker:
            while True:
                ok, frame = cap.read()
                if not ok:
                    print("Warning: failed to read frame from webcam.")
                    break

                # Mirror every camera frame before processing (matches collect.py)
                frame = cv2.flip(frame, 1)
                now = time.perf_counter()
                fps_times.append(now)
                fps = (
                    (len(fps_times) - 1) / max(fps_times[-1] - fps_times[0], 1e-6)
                    if len(fps_times) >= 2
                    else 0.0
                )

                tracked = tracker.process(frame)
                has_face = tracked is not None
                mouth_box: tuple[int, int, int, int] | None = None
                activity = 0.0
                feat: np.ndarray | None = None
                open_r = 0.0
                width_r = 0.0
                pucker = 0.0
                clip_stage: str | None = None
                clip_progress: float | None = None

                if has_face:
                    last_face_t = now
                    feat = frame_features(tracked["points"], tracked["blendshapes"])
                    open_r, width_r, pucker = lip_activity_signals(
                        tracked["points"], tracked["blendshapes"]
                    )
                    mouth_box = draw_mouth(frame, tracked["points"])

                if mode == "auto":
                    state = predictor.state
                    if has_face and feat is not None:
                        step = predictor.update(
                            feat,
                            open_r,
                            timestamp=now,
                            width_ratio=width_r,
                            pucker=pucker,
                        )
                        state = step.state
                        activity = step.activity
                        if step.last_probs is not None and step.last_probs is not last_probs:
                            last_probs = step.last_probs
                            print(f"[AUTO] Top-3: {format_top3(last_probs, bundle.class_names)}")
                        if step.fired_command is not None:
                            _trigger_command(step.fired_command, step.fired_confidence, now)
                    elif (now - last_face_t) > 0.5:
                        predictor.reset()
                else:
                    # Clip mode: track combined lip motion for HUD; capture with GET_READY (0.8s) -> SPEAK (1.5s)
                    if has_face:
                        signal_history.append((now, open_r, width_r, pucker))
                        while signal_history and signal_history[0][0] < now - 0.30:
                            signal_history.popleft()
                        if len(signal_history) >= 2:
                            activity = combined_lip_activity(
                                [o for _, o, _, _ in signal_history],
                                [w_r for _, _, w_r, _ in signal_history],
                                [p for _, _, _, p in signal_history],
                            )

                    if clip_state == "GET_READY":
                        elapsed = now - clip_state_start
                        clip_stage = "GET_READY"
                        clip_progress = elapsed / GET_READY_SECONDS
                        state = "waiting"
                        if elapsed >= GET_READY_SECONDS:
                            clip_state = "SPEAK"
                            clip_state_start = now
                            clip_frames = []
                            clip_total_frames = 0
                            clip_stage = "SPEAK"
                            clip_progress = 0.0
                            state = "speaking"

                    elif clip_state == "SPEAK":
                        elapsed = now - clip_state_start
                        clip_stage = "SPEAK"
                        clip_progress = elapsed / bundle.clip_seconds
                        state = "speaking"
                        clip_total_frames += 1
                        if has_face and feat is not None:
                            clip_frames.append(feat)

                        if elapsed >= bundle.clip_seconds:
                            face_ratio = len(clip_frames) / max(clip_total_frames, 1)
                            fps_clip = float(clip_total_frames / max(elapsed, 1e-6))
                            clip_state = "IDLE"
                            clip_stage = None
                            clip_progress = None
                            state = "still"

                            if face_ratio < MIN_FACE_RATIO or len(clip_frames) < 2:
                                action_toast = (
                                    f"Discarded clip: face in {face_ratio * 100:.0f}% "
                                    f"of frames (need >= {int(MIN_FACE_RATIO * 100)}%)"
                                )
                                toast_until = now + 2.5
                                print(f"[CLIP] {action_toast}")
                            else:
                                arr = np.stack(clip_frames, axis=0).astype(np.float32)
                                probs = classify_clip(bundle, arr)
                                saved_path = save_debug_clip(
                                    debug_dir=debug_dir,
                                    frames=arr,
                                    fps=fps_clip,
                                    probs=probs,
                                    class_names=bundle.class_names,
                                )
                                top3_str = format_top3(probs, bundle.class_names)
                                print(
                                    f"[CLIP] Saved {saved_path} "
                                    f"({len(arr)} frames, {fps_clip:.1f} fps) | Top-3: {top3_str}"
                                )

                                last_probs = probs
                                best_idx = int(np.argmax(probs))
                                best_name = bundle.class_names[best_idx]
                                best_conf = float(probs[best_idx])
                                if best_name != "idle" and best_conf >= threshold:
                                    _trigger_command(best_name, best_conf, now)
                                else:
                                    recognized_label = best_name if best_name == "idle" else f"{best_name}?"
                                    recognized_conf = best_conf
                                    recognized_until = now + 1.5
                                    action_toast = (
                                        f"No action: {best_name} ({best_conf * 100:.1f}%) "
                                        f"[threshold {threshold * 100:.0f}%]"
                                    )
                                    toast_until = now + 2.5
                            clip_frames = []
                            clip_total_frames = 0
                    else:
                        state = "still"

                shown_label = recognized_label if now <= recognized_until else None
                shown_toast = action_toast if now <= toast_until else ""
                _draw_live_hud(
                    canvas=frame,
                    mode=mode,
                    control_enabled=control,
                    spotify_mode=spotify,
                    state=state,
                    activity=activity,
                    gate=gate,
                    fps=fps,
                    has_face=has_face,
                    mouth_box=mouth_box,
                    recognized_label=shown_label,
                    recognized_conf=recognized_conf,
                    class_names=bundle.class_names,
                    probs=last_probs,
                    clip_stage=clip_stage,
                    clip_progress=clip_progress,
                    action_toast=shown_toast,
                )

                cv2.imshow(window_name, frame)
                key_code = cv2.waitKey(1) & 0xFF
                if key_code == 255:
                    continue
                if chr(key_code).lower() == "q":
                    break
                if mode == "clip" and key_code == ord(" ") and clip_state == "IDLE":
                    clip_state = "GET_READY"
                    clip_state_start = now
                    clip_frames = []
                    clip_total_frames = 0
                    action_toast = f"GET READY ({GET_READY_SECONDS:.1f} s) -> SPEAK ({bundle.clip_seconds:.1f} s)"
                    toast_until = now + GET_READY_SECONDS + bundle.clip_seconds
    finally:
        cap.release()
        cv2.destroyAllWindows()


def main() -> None:
    parser = argparse.ArgumentParser(description="Run SilentSpeak real-time lip-reading app.")
    parser.add_argument(
        "--mode",
        choices=("auto", "clip"),
        default="auto",
        help="Recognition mode: auto (lip-activity gated, default) or clip (SPACE: GET READY 0.8s + SPEAK 1.5s)",
    )
    parser.add_argument(
        "--control",
        action="store_true",
        help="Execute command actions from commands.json (off by default for safety)",
    )
    parser.add_argument(
        "--spotify",
        action="store_true",
        help="Use native Spotify controls (play/pause, next/prev track, Spotify volume; works unfocused on macOS)",
    )
    parser.add_argument(
        "--gate",
        type=float,
        default=0.015,
        help="Lip-motion std gate to trigger a word in auto mode (default: 0.015)",
    )
    parser.add_argument(
        "--threshold",
        type=float,
        default=0.75,
        help="Minimum confidence threshold to fire a command (default: 0.75)",
    )
    parser.add_argument("--camera", type=int, default=0, help="Webcam index (default: 0)")
    parser.add_argument("--model", type=Path, default=MODEL_BUNDLE_PATH, help="Path to lipreader.pt")
    parser.add_argument(
        "--landmarker",
        type=Path,
        default=FACE_LANDMARKER_PATH,
        help="Path to face_landmarker.task",
    )
    parser.add_argument("--commands", type=Path, default=COMMANDS_PATH, help="Path to commands.json")
    parser.add_argument(
        "--debug-dir",
        type=Path,
        default=DEBUG_CLIPS_DIR,
        help="Directory to save live clip-mode captures (default: debug_clips/)",
    )
    parser.add_argument("--width", type=int, default=1280, help="Requested camera width")
    parser.add_argument("--height", type=int, default=720, help="Requested camera height")
    args = parser.parse_args()

    run_live(
        mode=args.mode,
        control=args.control,
        spotify=args.spotify,
        gate=args.gate,
        threshold=args.threshold,
        camera_index=args.camera,
        model_path=args.model,
        landmarker_path=args.landmarker,
        commands_path=args.commands,
        debug_dir=args.debug_dir,
        width=args.width,
        height=args.height,
    )


if __name__ == "__main__":
    main()
