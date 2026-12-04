"""SilentSpeak Phase 4: Train baseline Logistic Regression and BiLSTM LipReader."""

from __future__ import annotations

import argparse
import copy
import time
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn as nn
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix, f1_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from torch.utils.data import DataLoader, TensorDataset

from lipread.config import (
    COMMANDS_PATH,
    DATA_DIR,
    MODEL_BUNDLE_PATH,
    OUTPUTS_DIR,
    load_config,
)
from lipread.features import (
    FRAME_FEATURE_DIM,
    augment,
    build_sequence,
    std_floor,
)
from lipread.model import LipReader, save_bundle


def set_seed(seed: int) -> None:
    """Seed NumPy and PyTorch for reproducible splits and training."""
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def load_dataset(
    data_dir: Path,
    class_names: list[str],
) -> tuple[list[np.ndarray], np.ndarray]:
    """Load all .npz clips from data_dir/<class_name>/ in class_names order."""
    clips: list[np.ndarray] = []
    labels: list[int] = []
    missing_classes: list[str] = []

    for label_idx, name in enumerate(class_names):
        cmd_dir = data_dir / name
        files = sorted(cmd_dir.glob("*.npz")) if cmd_dir.exists() else []
        if not files:
            missing_classes.append(name)
            continue
        for fp in files:
            with np.load(fp) as npz:
                frames = np.asarray(npz["frames"], dtype=np.float32)
            if frames.ndim != 2 or frames.shape[1] != FRAME_FEATURE_DIM or len(frames) < 2:
                continue
            clips.append(frames)
            labels.append(label_idx)

    if missing_classes:
        raise RuntimeError(
            f"Missing training clips in {data_dir} for classes: {missing_classes}. "
            "Record clips for every command using `python collect.py`."
        )

    y = np.array(labels, dtype=np.int64)
    counts = np.bincount(y, minlength=len(class_names))
    too_few = [(class_names[i], int(c)) for i, c in enumerate(counts) if c < 7]
    if too_few:
        raise RuntimeError(
            f"Each class needs at least 7 clips for a stratified 70/15/15 split; "
            f"too few clips for: {too_few}"
        )
    return clips, y


def _baseline_features(clips: list[np.ndarray]) -> np.ndarray:
    """Compute movement-only [std, min, max] over time of mean-centred 107 features (321 dims).

    Subtracting each clip's temporal mean matches build_sequence() so the baseline
    cannot rely on static resting-pose or session-level blendshape drift.
    """
    feats = []
    for frames in clips:
        centered = frames - frames.mean(axis=0, keepdims=True)
        feats.append(
            np.concatenate(
                [
                    centered.std(axis=0),
                    centered.min(axis=0),
                    centered.max(axis=0),
                ]
            )
        )
    return np.stack(feats, axis=0).astype(np.float32)


def _sequences_from_clips(clips: list[np.ndarray], seq_len: int) -> np.ndarray:
    return np.stack([build_sequence(c, seq_len=seq_len) for c in clips], axis=0).astype(np.float32)


def _evaluate_model(
    model: LipReader,
    x_norm: np.ndarray,
    y_true: np.ndarray,
    criterion: nn.Module,
    device: torch.device,
    batch_size: int = 64,
) -> tuple[float, float, np.ndarray]:
    """Evaluate model loss, accuracy, and predicted labels."""
    model.eval()
    ds = TensorDataset(torch.from_numpy(x_norm), torch.from_numpy(y_true))
    loader = DataLoader(ds, batch_size=batch_size, shuffle=False)

    total_loss = 0.0
    preds_list: list[np.ndarray] = []
    with torch.no_grad():
        for xb, yb in loader:
            xb = xb.to(device)
            yb = yb.to(device)
            logits = model(xb)
            loss = criterion(logits, yb)
            total_loss += float(loss.item()) * len(yb)
            preds_list.append(logits.argmax(dim=1).cpu().numpy())

    y_pred = np.concatenate(preds_list, axis=0)
    avg_loss = total_loss / max(len(y_true), 1)
    acc = float(accuracy_score(y_true, y_pred))
    return avg_loss, acc, y_pred


def _measure_inference_ms(
    model: LipReader,
    x_test_norm: np.ndarray,
    device: torch.device,
) -> float:
    """Measure average single-clip inference time in milliseconds."""
    model.eval()
    sample = torch.from_numpy(x_test_norm[:1]).to(device)
    # Warm-up
    with torch.no_grad():
        for _ in range(5):
            _ = model(sample)
        if device.type == "cuda":
            torch.cuda.synchronize()

    n_runs = min(len(x_test_norm), 100)
    t0 = time.perf_counter()
    with torch.no_grad():
        for i in range(n_runs):
            inp = torch.from_numpy(x_test_norm[i : i + 1]).to(device)
            _ = model(inp)
        if device.type == "cuda":
            torch.cuda.synchronize()
    elapsed_ms = (time.perf_counter() - t0) * 1000.0
    return elapsed_ms / max(n_runs, 1)


def _save_confusion_matrix(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    class_names: list[str],
    out_path: Path,
) -> None:
    cm = confusion_matrix(y_true, y_pred, labels=list(range(len(class_names))))
    fig, ax = plt.subplots(figsize=(9, 8))
    im = ax.imshow(cm, interpolation="nearest", cmap="Blues")
    fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)

    ticks = np.arange(len(class_names))
    ax.set_xticks(ticks)
    ax.set_yticks(ticks)
    ax.set_xticklabels(class_names, rotation=45, ha="right")
    ax.set_yticklabels(class_names)
    ax.set_xlabel("Predicted label")
    ax.set_ylabel("True label")
    ax.set_title("SilentSpeak BiLSTM Test Confusion Matrix")

    thresh = cm.max() / 2.0 if cm.max() > 0 else 0.5
    for i in range(cm.shape[0]):
        for j in range(cm.shape[1]):
            ax.text(
                j,
                i,
                str(cm[i, j]),
                ha="center",
                va="center",
                color="white" if cm[i, j] > thresh else "black",
                fontsize=9,
            )

    fig.tight_layout()
    fig.savefig(out_path, dpi=150)
    plt.close(fig)


def _save_training_curves(
    history: dict[str, list[float]],
    best_epoch: int,
    out_path: Path,
) -> None:
    epochs = np.arange(1, len(history["train_loss"]) + 1)
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 4.8))

    ax1.plot(epochs, history["train_loss"], label="Train loss", linewidth=2)
    ax1.plot(epochs, history["val_loss"], label="Val loss", linewidth=2)
    ax1.axvline(best_epoch, color="gray", linestyle="--", label=f"Best epoch ({best_epoch})")
    ax1.set_title("Loss")
    ax1.set_xlabel("Epoch")
    ax1.set_ylabel("Cross-Entropy Loss")
    ax1.grid(True, alpha=0.3)
    ax1.legend()

    ax2.plot(epochs, history["train_acc"], label="Train acc", linewidth=2)
    ax2.plot(epochs, history["val_acc"], label="Val acc", linewidth=2)
    ax2.axvline(best_epoch, color="gray", linestyle="--", label=f"Best epoch ({best_epoch})")
    ax2.set_title("Accuracy")
    ax2.set_xlabel("Epoch")
    ax2.set_ylabel("Accuracy")
    ax2.set_ylim(0.0, 1.05)
    ax2.grid(True, alpha=0.3)
    ax2.legend()

    fig.suptitle("SilentSpeak BiLSTM Training Curves")
    fig.tight_layout()
    fig.savefig(out_path, dpi=150)
    plt.close(fig)


def train_pipeline(
    data_dir: Path = DATA_DIR,
    commands_path: Path = COMMANDS_PATH,
    model_out: Path = MODEL_BUNDLE_PATH,
    outputs_dir: Path = OUTPUTS_DIR,
    epochs: int = 80,
    patience: int = 15,
    batch_size: int = 32,
    aug_copies: int = 3,
    seed: int = 42,
    device_str: str = "auto",
) -> dict[str, float]:
    """Run full training, baseline comparison, and artifact generation."""
    set_seed(seed)
    cfg = load_config(commands_path)
    class_names = cfg.class_names
    outputs_dir.mkdir(parents=True, exist_ok=True)

    if device_str == "auto":
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    else:
        device = torch.device(device_str)

    clips, y = load_dataset(data_dir, class_names)
    indices = np.arange(len(clips))

    # Stratified 70 / 15 / 15 split
    train_idx, temp_idx = train_test_split(
        indices,
        test_size=0.30,
        stratify=y,
        random_state=seed,
    )
    val_idx, test_idx = train_test_split(
        temp_idx,
        test_size=0.50,
        stratify=y[temp_idx],
        random_state=seed,
    )

    train_clips = [clips[i] for i in train_idx]
    val_clips = [clips[i] for i in val_idx]
    test_clips = [clips[i] for i in test_idx]
    y_train, y_val, y_test = y[train_idx], y[val_idx], y[test_idx]

    print(
        f"Loaded {len(clips)} clips across {len(class_names)} classes "
        f"(train={len(train_clips)}, val={len(val_clips)}, test={len(test_clips)}) "
        f"on device={device}."
    )

    # ---- Baseline: Logistic Regression on mean/std/min/max of 107 raw features ----
    x_train_base = _baseline_features(train_clips)
    x_test_base = _baseline_features(test_clips)
    baseline = make_pipeline(
        StandardScaler(),
        LogisticRegression(max_iter=2000, random_state=seed),
    )
    baseline.fit(x_train_base, y_train)
    y_test_base_pred = baseline.predict(x_test_base)
    base_acc = float(accuracy_score(y_test, y_test_base_pred))
    base_f1 = float(f1_score(y_test, y_test_base_pred, average="macro", zero_division=0))

    # ---- Build unaugmented sequences & standardisation statistics ----
    x_train_seq = _sequences_from_clips(train_clips, cfg.seq_len)
    x_val_seq = _sequences_from_clips(val_clips, cfg.seq_len)
    x_test_seq = _sequences_from_clips(test_clips, cfg.seq_len)

    mean = x_train_seq.mean(axis=(0, 1)).astype(np.float32)
    raw_std = x_train_seq.std(axis=(0, 1)).astype(np.float32)
    std = np.maximum(raw_std, std_floor()).astype(np.float32)

    x_train_norm = (x_train_seq - mean) / std
    x_val_norm = (x_val_seq - mean) / std
    x_test_norm = (x_test_seq - mean) / std

    # ---- BiLSTM training ----
    model = LipReader(
        input_dim=x_train_seq.shape[-1],
        num_classes=len(class_names),
        hidden_size=128,
        num_layers=2,
    ).to(device)

    optimizer = torch.optim.AdamW(model.parameters(), lr=2e-3, weight_decay=1e-3)
    criterion = nn.CrossEntropyLoss(label_smoothing=0.05)
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
        optimizer,
        mode="min",
        factor=0.5,
        patience=5,
        min_lr=1e-5,
    )

    rng = np.random.default_rng(seed)
    history: dict[str, list[float]] = {
        "train_loss": [],
        "val_loss": [],
        "train_acc": [],
        "val_acc": [],
    }

    best_val_acc = -1.0
    best_val_loss = float("inf")
    best_epoch = 1
    best_state = copy.deepcopy(model.state_dict())
    no_improve_epochs = 0

    for epoch in range(1, epochs + 1):
        # Original clips + aug_copies freshly augmented copies per clip every epoch
        epoch_seqs = [x_train_norm]
        epoch_labels = [y_train]
        if aug_copies > 0:
            aug_list: list[np.ndarray] = []
            aug_y: list[int] = []
            for clip, lbl in zip(train_clips, y_train):
                for _ in range(aug_copies):
                    aug_frames = augment(clip, rng)
                    aug_seq = build_sequence(aug_frames, seq_len=cfg.seq_len)
                    aug_list.append((aug_seq - mean) / std)
                    aug_y.append(int(lbl))
            epoch_seqs.append(np.stack(aug_list, axis=0).astype(np.float32))
            epoch_labels.append(np.array(aug_y, dtype=np.int64))

        x_epoch = np.concatenate(epoch_seqs, axis=0)
        y_epoch = np.concatenate(epoch_labels, axis=0)

        train_loader = DataLoader(
            TensorDataset(torch.from_numpy(x_epoch), torch.from_numpy(y_epoch)),
            batch_size=batch_size,
            shuffle=True,
        )

        model.train()
        running_loss = 0.0
        correct = 0
        total = 0

        for xb, yb in train_loader:
            xb = xb.to(device)
            yb = yb.to(device)
            optimizer.zero_grad(set_to_none=True)
            logits = model(xb)
            loss = criterion(logits, yb)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
            optimizer.step()

            running_loss += float(loss.item()) * len(yb)
            correct += int((logits.argmax(dim=1) == yb).sum().item())
            total += len(yb)

        train_loss = running_loss / max(total, 1)
        train_acc = correct / max(total, 1)

        val_loss, val_acc, _ = _evaluate_model(model, x_val_norm, y_val, criterion, device)
        scheduler.step(val_loss)

        history["train_loss"].append(train_loss)
        history["val_loss"].append(val_loss)
        history["train_acc"].append(train_acc)
        history["val_acc"].append(val_acc)

        is_better = (val_acc > best_val_acc) or (
            val_acc == best_val_acc and val_loss < best_val_loss - 1e-6
        )
        if is_better:
            best_val_acc = val_acc
            best_val_loss = val_loss
            best_epoch = epoch
            best_state = copy.deepcopy(model.state_dict())
            no_improve_epochs = 0
            marker = " *"
        else:
            no_improve_epochs += 1
            marker = ""

        lr = optimizer.param_groups[0]["lr"]
        print(
            f"Epoch {epoch:02d}/{epochs:02d} | lr={lr:.1e} | "
            f"train_loss={train_loss:.4f} train_acc={train_acc:.3f} | "
            f"val_loss={val_loss:.4f} val_acc={val_acc:.3f}{marker}"
        )

        if no_improve_epochs >= patience:
            print(f"Early stopping triggered after {epoch} epochs (best epoch: {best_epoch}).")
            break

    # Restore best weights & evaluate on test split
    model.load_state_dict(best_state)
    test_loss, lstm_acc, y_test_pred = _evaluate_model(
        model, x_test_norm, y_test, criterion, device
    )
    lstm_f1 = float(f1_score(y_test, y_test_pred, average="macro", zero_division=0))
    infer_ms = _measure_inference_ms(model, x_test_norm, device)

    cls_report = classification_report(
        y_test,
        y_test_pred,
        labels=list(range(len(class_names))),
        target_names=class_names,
        digits=4,
        zero_division=0,
    )

    saved_bundle = save_bundle(
        model=model,
        mean=mean,
        std=std,
        class_names=class_names,
        seq_len=cfg.seq_len,
        clip_seconds=cfg.clip_seconds,
        path=model_out,
    )

    cm_path = outputs_dir / "confusion_matrix.png"
    curves_path = outputs_dir / "training_curves.png"
    report_path = outputs_dir / "training_report.txt"

    _save_confusion_matrix(y_test, y_test_pred, class_names, cm_path)
    _save_training_curves(history, best_epoch, curves_path)

    report_lines = [
        "SilentSpeak Training Report",
        "=" * 60,
        f"Total clips: {len(clips)} (train={len(train_clips)}, val={len(val_clips)}, test={len(test_clips)})",
        f"Classes ({len(class_names)}): {', '.join(class_names)}",
        f"Sequence length: {cfg.seq_len} | Clip seconds: {cfg.clip_seconds}",
        f"Best epoch: {best_epoch} (val_acc={best_val_acc:.4f}, val_loss={best_val_loss:.4f})",
        "",
        "Test Set Comparison",
        "-" * 60,
        f"Baseline (LogisticRegression, movement-only): accuracy = {base_acc:.4f}, macro F1 = {base_f1:.4f}",
        f"BiLSTM + Attention (LipReader): accuracy = {lstm_acc:.4f}, macro F1 = {lstm_f1:.4f}",
        f"BiLSTM test loss: {test_loss:.4f}",
        f"Average inference time per clip: {infer_ms:.3f} ms",
        "",
        "BiLSTM Classification Report",
        "-" * 60,
        cls_report.strip(),
        "",
        "Saved Artifacts",
        "-" * 60,
        f"Model bundle:     {saved_bundle}",
        f"Confusion matrix: {cm_path}",
        f"Training curves:  {curves_path}",
        f"Report file:      {report_path}",
    ]
    report_text = "\n".join(report_lines) + "\n"
    report_path.write_text(report_text, encoding="utf-8")

    print("\n" + report_text)

    return {
        "baseline_acc": base_acc,
        "baseline_f1": base_f1,
        "lstm_acc": lstm_acc,
        "lstm_f1": lstm_f1,
        "infer_ms": infer_ms,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Train SilentSpeak BiLSTM lip-reading model.")
    parser.add_argument("--data-dir", type=Path, default=DATA_DIR, help="Directory with class clip folders")
    parser.add_argument("--commands", type=Path, default=COMMANDS_PATH, help="Path to commands.json")
    parser.add_argument("--model-out", type=Path, default=MODEL_BUNDLE_PATH, help="Output .pt bundle path")
    parser.add_argument("--outputs-dir", type=Path, default=OUTPUTS_DIR, help="Output directory for charts/report")
    parser.add_argument("--epochs", type=int, default=80, help="Maximum training epochs (default: 80)")
    parser.add_argument("--patience", type=int, default=15, help="Early stopping patience (default: 15)")
    parser.add_argument("--batch-size", type=int, default=32, help="Mini-batch size (default: 32)")
    parser.add_argument("--aug-copies", type=int, default=3, help="Augmented copies per clip per epoch (default: 3)")
    parser.add_argument("--seed", type=int, default=42, help="Random seed")
    parser.add_argument("--device", type=str, default="auto", help="Device: auto, cpu, cuda, mps")
    args = parser.parse_args()

    train_pipeline(
        data_dir=args.data_dir,
        commands_path=args.commands,
        model_out=args.model_out,
        outputs_dir=args.outputs_dir,
        epochs=args.epochs,
        patience=args.patience,
        batch_size=args.batch_size,
        aug_copies=args.aug_copies,
        seed=args.seed,
        device_str=args.device,
    )


if __name__ == "__main__":
    main()
