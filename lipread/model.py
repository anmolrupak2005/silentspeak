"""PyTorch BiLSTM + Attention lip-reading model and checkpoint bundle helpers."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Sequence

import numpy as np
import torch
import torch.nn as nn

from lipread.config import MODEL_BUNDLE_PATH
from lipread.features import SEQUENCE_FEATURE_DIM, build_sequence


class LipReader(nn.Module):
    """1D-CNN + Bidirectional LSTM with temporal attention pooling for lip-reading.

    Architecture:
      Linear(214 -> 128) + LayerNorm + GELU + Dropout(0.1)
      -> Residual 1D-CNN temporal front-end (Conv1d k=3 -> GELU -> Dropout(0.2) -> Conv1d k=3 + residual + LayerNorm)
      -> 2-layer Bidirectional LSTM (hidden_size=128, dropout=0.3)
      -> Attention pooling: Linear(256 -> 1), softmax over time, weighted sum
      -> Dropout(0.3)
      -> Linear(256 -> num_classes)
    """

    def __init__(
        self,
        input_dim: int = SEQUENCE_FEATURE_DIM,
        num_classes: int = 11,
        hidden_size: int = 128,
        num_layers: int = 2,
        proj_dropout: float = 0.1,
        cnn_dropout: float = 0.2,
        lstm_dropout: float = 0.3,
        head_dropout: float = 0.3,
    ) -> None:
        super().__init__()
        self.input_dim = input_dim
        self.num_classes = num_classes
        self.hidden_size = hidden_size
        self.num_layers = num_layers

        self.input_proj = nn.Sequential(
            nn.Linear(input_dim, hidden_size),
            nn.LayerNorm(hidden_size),
            nn.GELU(),
            nn.Dropout(proj_dropout),
        )

        # Lightweight residual 1D-CNN front-end for local viseme / motion transitions
        self.temporal_conv = nn.Sequential(
            nn.Conv1d(hidden_size, hidden_size, kernel_size=3, padding=1),
            nn.GELU(),
            nn.Dropout(cnn_dropout),
            nn.Conv1d(hidden_size, hidden_size, kernel_size=3, padding=1),
            nn.Dropout(cnn_dropout),
        )
        self.temporal_norm = nn.LayerNorm(hidden_size)

        self.lstm = nn.LSTM(
            input_size=hidden_size,
            hidden_size=hidden_size,
            num_layers=num_layers,
            batch_first=True,
            bidirectional=True,
            dropout=lstm_dropout if num_layers > 1 else 0.0,
        )

        lstm_out_dim = hidden_size * 2  # 256
        self.attn = nn.Linear(lstm_out_dim, 1)
        self.head = nn.Sequential(
            nn.Dropout(head_dropout),
            nn.Linear(lstm_out_dim, num_classes),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Forward pass.

        Args:
            x: Tensor of shape (batch, seq_len, input_dim).
        Returns:
            Logits of shape (batch, num_classes).
        """
        h = self.input_proj(x)  # (B, T, 128)
        conv_out = self.temporal_conv(h.transpose(1, 2)).transpose(1, 2)  # (B, T, 128)
        h = self.temporal_norm(h + conv_out)
        lstm_out, _ = self.lstm(h)  # (B, T, 256)
        attn_scores = self.attn(lstm_out)  # (B, T, 1)
        attn_weights = torch.softmax(attn_scores, dim=1)  # (B, T, 1)
        pooled = torch.sum(lstm_out * attn_weights, dim=1)  # (B, 256)
        return self.head(pooled)


@dataclass
class ModelBundle:
    """Loaded LipReader model alongside standardisation stats and metadata."""

    model: LipReader
    mean: np.ndarray
    std: np.ndarray
    class_names: list[str]
    seq_len: int
    clip_seconds: float
    device: torch.device

    def predict_sequence_proba(self, seq: np.ndarray) -> np.ndarray:
        """Predict class probabilities for a pre-built (seq_len, 214) sequence."""
        normed = (seq.astype(np.float32) - self.mean) / self.std
        tensor = torch.from_numpy(normed).unsqueeze(0).to(self.device)
        self.model.eval()
        with torch.no_grad():
            logits = self.model(tensor)
            probs = torch.softmax(logits, dim=-1).squeeze(0).cpu().numpy()
        return probs.astype(np.float32)

    def predict_proba(self, frames: np.ndarray) -> np.ndarray:
        """Predict class probabilities from raw (N, 107) frame features."""
        seq = build_sequence(frames, seq_len=self.seq_len)
        return self.predict_sequence_proba(seq)


def save_bundle(
    model: LipReader,
    mean: np.ndarray,
    std: np.ndarray,
    class_names: Sequence[str],
    seq_len: int,
    clip_seconds: float,
    path: str | Path = MODEL_BUNDLE_PATH,
) -> Path:
    """Save model weights, standardisation stats, and metadata to a .pt bundle."""
    out_path = Path(path)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    payload = {
        "state_dict": {k: v.detach().cpu() for k, v in model.state_dict().items()},
        "mean": torch.as_tensor(np.asarray(mean, dtype=np.float32), dtype=torch.float32).cpu(),
        "std": torch.as_tensor(np.asarray(std, dtype=np.float32), dtype=torch.float32).cpu(),
        "class_names": list(class_names),
        "seq_len": int(seq_len),
        "clip_seconds": float(clip_seconds),
        "input_dim": int(model.input_dim),
        "hidden_size": int(model.hidden_size),
        "num_layers": int(model.num_layers),
    }
    torch.save(payload, out_path)
    return out_path


def load_bundle(
    path: str | Path = MODEL_BUNDLE_PATH,
    device: str | torch.device = "cpu",
) -> ModelBundle:
    """Load a saved LipReader bundle from disk."""
    bundle_path = Path(path)
    if not bundle_path.exists():
        raise FileNotFoundError(
            f"Model bundle not found at {bundle_path}. Run `python train.py` first."
        )

    dev = torch.device(device)
    payload = torch.load(bundle_path, map_location=dev, weights_only=True)

    class_names = list(payload["class_names"])
    model = LipReader(
        input_dim=int(payload.get("input_dim", SEQUENCE_FEATURE_DIM)),
        num_classes=len(class_names),
        hidden_size=int(payload.get("hidden_size", 128)),
        num_layers=int(payload.get("num_layers", 2)),
    )
    model.load_state_dict(payload["state_dict"])
    model.to(dev)
    model.eval()

    mean = payload["mean"].detach().cpu().numpy().astype(np.float32)
    std = payload["std"].detach().cpu().numpy().astype(np.float32)

    return ModelBundle(
        model=model,
        mean=mean,
        std=std,
        class_names=class_names,
        seq_len=int(payload["seq_len"]),
        clip_seconds=float(payload["clip_seconds"]),
        device=dev,
    )
