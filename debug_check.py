"""Verify that live.py's exact inference path matches training on all saved clips.

Usage:
    python debug_check.py
    python debug_check.py --data-dir data --model models/lipreader.pt
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import torch

from lipread.config import COMMANDS_PATH, DATA_DIR, MODEL_BUNDLE_PATH, load_config
from lipread.features import BLENDSHAPE_NAMES, build_sequence
from lipread.model import load_bundle
from live import DEBUG_CLIPS_DIR, classify_clip, format_top3


def run_debug_check(
    data_dir: Path = DATA_DIR,
    model_path: Path = MODEL_BUNDLE_PATH,
    commands_path: Path = COMMANDS_PATH,
    debug_dir: Path = DEBUG_CLIPS_DIR,
) -> None:
    """Classify every clip in data/ through live.py's exact classify_clip() path."""
    cfg = load_config(commands_path)
    bundle = load_bundle(model_path, device="cpu")
    bundle.model.eval()

    print(f"Loaded model bundle: {model_path}")
    print(f"  training mode flag (should be False): {bundle.model.training}")
    print(f"  seq_len={bundle.seq_len}, clip_seconds={bundle.clip_seconds}")
    print(f"  classes ({len(bundle.class_names)}): {', '.join(bundle.class_names)}")
    if bundle.class_names != cfg.class_names:
        print(f"  WARNING: bundle classes != commands.json classes ({cfg.class_names})")

    total_correct = 0
    total_clips = 0
    first_frames_sample: np.ndarray | None = None
    misclassified: list[tuple[str, Path, str]] = []

    print("\nPer-class accuracy via live.classify_clip() (same path as live.py):")
    print("-" * 64)
    for class_name in bundle.class_names:
        cmd_dir = data_dir / class_name
        files = sorted(cmd_dir.glob("*.npz")) if cmd_dir.exists() else []
        if not files:
            print(f"  {class_name:<8s}:   0 /   0  (no clips found)")
            continue

        correct = 0
        for fp in files:
            with np.load(fp) as npz:
                frames = np.asarray(npz["frames"], dtype=np.float32)
            if first_frames_sample is None:
                first_frames_sample = frames

            probs = classify_clip(bundle, frames)
            pred_name = bundle.class_names[int(np.argmax(probs))]
            if pred_name == class_name:
                correct += 1
            else:
                misclassified.append((class_name, fp, format_top3(probs, bundle.class_names)))

        pct = 100.0 * correct / len(files)
        total_correct += correct
        total_clips += len(files)
        print(f"  {class_name:<8s}: {correct:3d} / {len(files):3d}  ({pct:5.1f}%)")

    overall_pct = 100.0 * total_correct / max(total_clips, 1)
    print("-" * 64)
    print(f"  OVERALL : {total_correct:3d} / {total_clips:3d}  ({overall_pct:5.1f}%)")

    # Verify determinism (eval mode / no dropout randomness) and parity with train.py steps
    if first_frames_sample is not None:
        p1 = classify_clip(bundle, first_frames_sample)
        p2 = classify_clip(bundle, first_frames_sample)
        p_bundle = bundle.predict_proba(first_frames_sample)

        # Explicit train.py evaluation steps
        seq = build_sequence(first_frames_sample, seq_len=bundle.seq_len)
        x_norm = (seq - bundle.mean) / bundle.std
        bundle.model.eval()
        with torch.no_grad():
            p_train = torch.softmax(
                bundle.model(torch.from_numpy(x_norm).unsqueeze(0).to(bundle.device)),
                dim=-1,
            ).squeeze(0).cpu().numpy()

        det_diff = float(np.max(np.abs(p1 - p2)))
        parity_diff = float(np.max(np.abs(p1 - p_train)))
        bundle_diff = float(np.max(np.abs(p1 - p_bundle)))
        print("\nPipeline parity checks:")
        print(f"  Determinism (eval mode, max |p1 - p2|):       {det_diff:.2e}")
        print(f"  live.classify_clip vs train.py max diff:      {parity_diff:.2e}")
        print(f"  live.classify_clip vs bundle.predict_proba:   {bundle_diff:.2e}")

    if misclassified:
        print(f"\nMisclassified clips ({len(misclassified)} total, showing up to 10):")
        for true_lbl, fp, top3 in misclassified[:10]:
            print(f"  true={true_lbl:<6s} file={fp.name} | {top3}")

    # Static-face check: repeat frame[0] from each class to see how a frozen resting face scores
    print("\nStatic-face diagnostic (frame[0] repeated 45x — zero motion):")
    static_preds: dict[str, int] = {}
    for class_name in bundle.class_names:
        files = sorted((data_dir / class_name).glob("*.npz"))
        for fp in files[:5]:
            with np.load(fp) as npz:
                fr = np.asarray(npz["frames"], dtype=np.float32)
            static = np.repeat(fr[:1], 45, axis=0)
            probs = classify_clip(bundle, static)
            pred = bundle.class_names[int(np.argmax(probs))]
            static_preds[pred] = static_preds.get(pred, 0) + 1
    print(f"  Predictions on static resting frames across classes: {static_preds}")

    # If debug_clips/ has saved live clips, inspect them too
    debug_files = sorted(debug_dir.glob("*.npz")) if debug_dir.exists() else []
    if debug_files:
        idle_files = sorted((data_dir / "idle").glob("*.npz"))
        idle_bs_mean = (
            np.mean([np.load(f)["frames"][:, 80:].mean(axis=0) for f in idle_files], axis=0)
            if idle_files
            else None
        )
        print(f"\nSaved live clips in {debug_dir} ({len(debug_files)} files):")
        for fp in debug_files[-10:]:
            with np.load(fp) as npz:
                fr = np.asarray(npz["frames"], dtype=np.float32)
                fps = float(npz["fps"]) if "fps" in npz else 0.0
            probs = classify_clip(bundle, fr)
            extra = ""
            if idle_bs_mean is not None:
                delta = fr[:, 80:].mean(axis=0) - idle_bs_mean
                worst_i = int(np.argmax(np.abs(delta)))
                extra = f" | max bs shift vs idle: {BLENDSHAPE_NAMES[worst_i]}={delta[worst_i]:+.3f}"
            print(
                f"  {fp.name}: {len(fr)} frames ({fps:.1f} fps) | "
                f"Top-3: {format_top3(probs, bundle.class_names)}{extra}"
            )


def main() -> None:
    parser = argparse.ArgumentParser(description="Verify live inference path on all saved clips.")
    parser.add_argument("--data-dir", type=Path, default=DATA_DIR, help="Path to data/ folder")
    parser.add_argument("--model", type=Path, default=MODEL_BUNDLE_PATH, help="Path to lipreader.pt")
    parser.add_argument("--commands", type=Path, default=COMMANDS_PATH, help="Path to commands.json")
    parser.add_argument(
        "--debug-dir",
        type=Path,
        default=DEBUG_CLIPS_DIR,
        help="Path to debug_clips/ folder (default: debug_clips/)",
    )
    args = parser.parse_args()
    run_debug_check(
        data_dir=args.data_dir,
        model_path=args.model,
        commands_path=args.commands,
        debug_dir=args.debug_dir,
    )


if __name__ == "__main__":
    main()
