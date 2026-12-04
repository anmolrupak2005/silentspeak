"""SilentSpeak Phase 3: Webcam clip collector for silently mouthed commands."""

from __future__ import annotations

import argparse
import time
from datetime import datetime
from pathlib import Path

import cv2
import numpy as np

from lipread.config import (
    COMMANDS_PATH,
    DATA_DIR,
    FACE_LANDMARKER_PATH,
    AppConfig,
    load_config,
)
from lipread.face_tracker import FaceTracker, draw_mouth
from lipread.features import frame_features

GET_READY_SECONDS = 0.8
AUTO_INTERVAL_SECONDS = 2.5
MIN_FACE_RATIO = 0.60


def count_clips(data_dir: Path, class_names: list[str]) -> dict[str, int]:
    """Count existing .npz clips per command folder."""
    counts: dict[str, int] = {}
    for name in class_names:
        cmd_dir = data_dir / name
        counts[name] = len(list(cmd_dir.glob("*.npz"))) if cmd_dir.exists() else 0
    return counts


def save_clip(
    data_dir: Path,
    command_name: str,
    frames: list[np.ndarray],
    total_frames: int,
    duration_s: float,
    min_face_ratio: float = MIN_FACE_RATIO,
) -> tuple[Path | None, float]:
    """Save recorded frames as data/<command>/<timestamp>.npz if face ratio >= 60%.

    Returns (saved_path_or_None, face_ratio).
    """
    face_frames = len(frames)
    face_ratio = face_frames / max(total_frames, 1)
    if face_ratio < min_face_ratio or face_frames < 2:
        return None, face_ratio

    cmd_dir = data_dir / command_name
    cmd_dir.mkdir(parents=True, exist_ok=True)
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S_%f")
    out_path = cmd_dir / f"{timestamp}.npz"

    arr = np.stack(frames, axis=0).astype(np.float32)
    fps = float(total_frames / max(duration_s, 1e-6))
    np.savez_compressed(out_path, frames=arr, fps=np.float32(fps))
    return out_path, face_ratio


def _draw_overlay(
    canvas: np.ndarray,
    cfg: AppConfig,
    selected_name: str,
    counts: dict[str, int],
    state: str,
    state_progress: float,
    auto_mode: bool,
    has_face: bool,
    status_text: str,
    status_ok: bool,
) -> None:
    """Render collection HUD onto canvas in-place."""
    h, w = canvas.shape[:2]

    # Top header bar
    overlay = canvas.copy()
    cv2.rectangle(overlay, (0, 0), (w, 64), (20, 20, 24), -1)
    # Right command sidebar
    sidebar_w = 230
    cv2.rectangle(overlay, (w - sidebar_w, 64), (w, h), (20, 20, 24), -1)
    cv2.addWeighted(overlay, 0.72, canvas, 0.28, 0, canvas)

    selected_cmd = cfg.by_name[selected_name]
    header = f"SilentSpeak Collect | Command: [{selected_cmd.key}] {selected_name.upper()}"
    cv2.putText(canvas, header, (16, 28), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2, cv2.LINE_AA)

    auto_label = "AUTO: ON (2.5s)" if auto_mode else "AUTO: OFF"
    auto_color = (80, 255, 140) if auto_mode else (180, 180, 180)
    cv2.putText(canvas, auto_label, (16, 54), cv2.FONT_HERSHEY_SIMPLEX, 0.55, auto_color, 1, cv2.LINE_AA)
    cv2.putText(
        canvas,
        "Keys: 0-9,n select | SPACE record | a auto | q quit",
        (210, 54),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.5,
        (200, 200, 210),
        1,
        cv2.LINE_AA,
    )

    # Sidebar: clip counts per command
    y = 92
    cv2.putText(canvas, "CLIPS PER COMMAND", (w - sidebar_w + 14, y), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (160, 200, 255), 1, cv2.LINE_AA)
    y += 28
    for cmd in cfg.commands:
        is_sel = cmd.name == selected_name
        if is_sel:
            cv2.rectangle(canvas, (w - sidebar_w + 6, y - 18), (w - 8, y + 8), (50, 95, 140), -1)
        color = (255, 255, 255) if is_sel else (195, 195, 205)
        line = f"[{cmd.key}] {cmd.name:<7s} : {counts.get(cmd.name, 0):>3d}"
        cv2.putText(canvas, line, (w - sidebar_w + 14, y), cv2.FONT_HERSHEY_SIMPLEX, 0.52, color, 1 if not is_sel else 2, cv2.LINE_AA)
        y += 28

    total_clips = sum(counts.values())
    cv2.putText(
        canvas,
        f"Total: {total_clips}",
        (w - sidebar_w + 14, min(y + 12, h - 18)),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.55,
        (130, 255, 180),
        1,
        cv2.LINE_AA,
    )

    # No-face warning
    if not has_face:
        warn_x1, warn_y1 = 16, 80
        cv2.rectangle(canvas, (warn_x1, warn_y1), (warn_x1 + 260, warn_y1 + 42), (0, 0, 190), -1)
        cv2.putText(
            canvas,
            "NO FACE DETECTED",
            (warn_x1 + 16, warn_y1 + 28),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.7,
            (255, 255, 255),
            2,
            cv2.LINE_AA,
        )

    # Recording state banner + progress bar
    if state in ("GET_READY", "SPEAK"):
        banner_w = min(460, w - sidebar_w - 40)
        bx1 = max(20, (w - sidebar_w - banner_w) // 2)
        by1 = h - 120
        bx2 = bx1 + banner_w
        by2 = by1 + 64
        bg = (0, 165, 240) if state == "GET_READY" else (30, 175, 60)
        cv2.rectangle(canvas, (bx1, by1), (bx2, by2), bg, -1)
        label = (
            f"GET READY: {selected_name.upper()}"
            if state == "GET_READY"
            else f"SPEAK: {selected_name.upper()}"
        )
        cv2.putText(canvas, label, (bx1 + 16, by1 + 34), cv2.FONT_HERSHEY_SIMPLEX, 0.85, (255, 255, 255), 2, cv2.LINE_AA)
        prog = float(np.clip(state_progress, 0.0, 1.0))
        bar_y1, bar_y2 = by2 - 12, by2 - 4
        cv2.rectangle(canvas, (bx1 + 12, bar_y1), (bx2 - 12, bar_y2), (30, 30, 30), -1)
        fill_x = int(bx1 + 12 + prog * (banner_w - 24))
        cv2.rectangle(canvas, (bx1 + 12, bar_y1), (fill_x, bar_y2), (255, 255, 255), -1)

    # Status toast at bottom-left
    if status_text:
        color = (100, 255, 140) if status_ok else (80, 100, 255)
        cv2.putText(canvas, status_text, (16, h - 20), cv2.FONT_HERSHEY_SIMPLEX, 0.6, color, 2, cv2.LINE_AA)


def run_collector(
    camera_index: int = 0,
    data_dir: Path = DATA_DIR,
    commands_path: Path = COMMANDS_PATH,
    model_path: Path = FACE_LANDMARKER_PATH,
    width: int = 1280,
    height: int = 720,
) -> None:
    """Open webcam and interactively record SilentSpeak training clips."""
    cfg = load_config(commands_path)
    counts = count_clips(data_dir, cfg.class_names)
    selected_name = cfg.commands[0].name

    cap = cv2.VideoCapture(camera_index)
    if not cap.isOpened():
        raise RuntimeError(f"Could not open webcam index {camera_index}.")
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, width)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, height)

    state = "IDLE"  # IDLE | GET_READY | SPEAK
    state_start = 0.0
    auto_mode = False
    next_auto_time = 0.0

    clip_frames: list[np.ndarray] = []
    total_frames = 0

    status_text = "Press SPACE to record a clip or 'a' for auto mode."
    status_ok = True
    status_until = time.perf_counter() + 5.0

    window_name = "SilentSpeak - Collect"

    try:
        with FaceTracker(model_path=model_path) as tracker:
            while True:
                ok, frame = cap.read()
                if not ok:
                    print("Warning: failed to read frame from webcam.")
                    break

                # Mirror every camera frame before processing
                frame = cv2.flip(frame, 1)
                now = time.perf_counter()

                tracked = tracker.process(frame)
                has_face = tracked is not None
                if has_face:
                    draw_mouth(frame, tracked["points"])

                # Auto mode trigger
                if auto_mode and state == "IDLE" and now >= next_auto_time:
                    state = "GET_READY"
                    state_start = now
                    clip_frames = []
                    total_frames = 0
                    cycle_min = GET_READY_SECONDS + cfg.clip_seconds + 0.2
                    next_auto_time = now + max(AUTO_INTERVAL_SECONDS, cycle_min)

                # State machine updates
                state_progress = 0.0
                if state == "GET_READY":
                    elapsed = now - state_start
                    state_progress = elapsed / GET_READY_SECONDS
                    if elapsed >= GET_READY_SECONDS:
                        state = "SPEAK"
                        state_start = now
                        clip_frames = []
                        total_frames = 0
                        state_progress = 0.0

                elif state == "SPEAK":
                    elapsed = now - state_start
                    state_progress = elapsed / cfg.clip_seconds
                    total_frames += 1
                    if has_face:
                        feat = frame_features(tracked["points"], tracked["blendshapes"])
                        clip_frames.append(feat)

                    if elapsed >= cfg.clip_seconds:
                        saved_path, face_ratio = save_clip(
                            data_dir=data_dir,
                            command_name=selected_name,
                            frames=clip_frames,
                            total_frames=total_frames,
                            duration_s=elapsed,
                        )
                        if saved_path is not None:
                            counts[selected_name] = counts.get(selected_name, 0) + 1
                            status_text = (
                                f"SAVED {selected_name}: {len(clip_frames)} frames "
                                f"({face_ratio * 100:.0f}% face)"
                            )
                            status_ok = True
                        else:
                            status_text = (
                                f"DISCARDED {selected_name}: face in {face_ratio * 100:.0f}% "
                                f"of frames (need >= {int(MIN_FACE_RATIO * 100)}%)"
                            )
                            status_ok = False
                        status_until = now + 2.5
                        state = "IDLE"

                shown_status = status_text if now <= status_until else ""
                _draw_overlay(
                    canvas=frame,
                    cfg=cfg,
                    selected_name=selected_name,
                    counts=counts,
                    state=state,
                    state_progress=state_progress,
                    auto_mode=auto_mode,
                    has_face=has_face,
                    status_text=shown_status,
                    status_ok=status_ok,
                )

                cv2.imshow(window_name, frame)
                key_code = cv2.waitKey(1) & 0xFF
                if key_code == 255:
                    continue

                ch = chr(key_code).lower()
                if ch == "q":
                    break
                elif ch == "a":
                    auto_mode = not auto_mode
                    if auto_mode:
                        next_auto_time = now
                        status_text = "Auto mode ON (1 clip every 2.5 s)"
                    else:
                        status_text = "Auto mode OFF"
                    status_ok = True
                    status_until = now + 2.0
                elif key_code == ord(" ") and state == "IDLE":
                    state = "GET_READY"
                    state_start = now
                    clip_frames = []
                    total_frames = 0
                elif ch in cfg.by_key:
                    selected_name = cfg.by_key[ch].name
                    if state != "IDLE":
                        state = "IDLE"
                    status_text = f"Selected command: {selected_name}"
                    status_ok = True
                    status_until = now + 1.5
    finally:
        cap.release()
        cv2.destroyAllWindows()


def main() -> None:
    parser = argparse.ArgumentParser(description="Collect SilentSpeak training clips from webcam.")
    parser.add_argument("--camera", type=int, default=0, help="Webcam index (default: 0)")
    parser.add_argument("--data-dir", type=Path, default=DATA_DIR, help="Output data directory")
    parser.add_argument("--commands", type=Path, default=COMMANDS_PATH, help="Path to commands.json")
    parser.add_argument(
        "--model",
        type=Path,
        default=FACE_LANDMARKER_PATH,
        help="Path to face_landmarker.task",
    )
    parser.add_argument("--width", type=int, default=1280, help="Requested camera width")
    parser.add_argument("--height", type=int, default=720, help="Requested camera height")
    args = parser.parse_args()

    run_collector(
        camera_index=args.camera,
        data_dir=args.data_dir,
        commands_path=args.commands,
        model_path=args.model,
        width=args.width,
        height=args.height,
    )


if __name__ == "__main__":
    main()
