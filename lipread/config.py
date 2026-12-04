"""Configuration loading and action execution for SilentSpeak."""

from __future__ import annotations

import json
import webbrowser
from dataclasses import dataclass
from pathlib import Path
from typing import Any

PROJECT_ROOT = Path(__file__).resolve().parent.parent
COMMANDS_PATH = PROJECT_ROOT / "commands.json"
DATA_DIR = PROJECT_ROOT / "data"
MODELS_DIR = PROJECT_ROOT / "models"
OUTPUTS_DIR = PROJECT_ROOT / "outputs"
FACE_LANDMARKER_PATH = MODELS_DIR / "face_landmarker.task"
MODEL_BUNDLE_PATH = MODELS_DIR / "lipreader.pt"

# Lip landmark indices (MediaPipe Face Landmarker 478-point topology)
OUTER_LIP_IDX: tuple[int, ...] = (
    61, 146, 91, 181, 84, 17, 314, 405, 321, 375,
    291, 409, 270, 269, 267, 0, 37, 39, 40, 185,
)
INNER_LIP_IDX: tuple[int, ...] = (
    78, 95, 88, 178, 87, 14, 317, 402, 318, 324,
    308, 415, 310, 311, 312, 13, 82, 81, 80, 191,
)
LIP_IDX: tuple[int, ...] = OUTER_LIP_IDX + INNER_LIP_IDX
LEFT_EYE_CORNER_IDX = 33
RIGHT_EYE_CORNER_IDX = 263
UPPER_INNER_LIP_IDX = 13
LOWER_INNER_LIP_IDX = 14
LEFT_MOUTH_CORNER_IDX = 61
RIGHT_MOUTH_CORNER_IDX = 291


@dataclass(frozen=True)
class CommandSpec:
    """Single command entry from commands.json."""

    key: str
    name: str
    action: dict[str, Any] | None


@dataclass(frozen=True)
class AppConfig:
    """Parsed application configuration."""

    clip_seconds: float
    seq_len: int
    commands: tuple[CommandSpec, ...]

    @property
    def class_names(self) -> list[str]:
        return [cmd.name for cmd in self.commands]

    @property
    def by_key(self) -> dict[str, CommandSpec]:
        return {cmd.key: cmd for cmd in self.commands}

    @property
    def by_name(self) -> dict[str, CommandSpec]:
        return {cmd.name: cmd for cmd in self.commands}


def load_config(path: str | Path | None = None) -> AppConfig:
    """Load commands.json into an AppConfig instance."""
    cfg_path = Path(path) if path is not None else COMMANDS_PATH
    with cfg_path.open("r", encoding="utf-8") as fh:
        raw = json.load(fh)

    commands = tuple(
        CommandSpec(
            key=str(entry["key"]),
            name=str(entry["name"]),
            action=entry.get("action"),
        )
        for entry in raw["commands"]
    )
    return AppConfig(
        clip_seconds=float(raw["clip_seconds"]),
        seq_len=int(raw["seq_len"]),
        commands=commands,
    )


def run_action(action: dict[str, Any] | None) -> bool:
    """Execute a command action via webbrowser or PyAutoGUI.

    Returns True if an action was executed, False if action is None.
    """
    if not action:
        return False

    action_type = action.get("type")
    value = action.get("value")
    if not value:
        return False

    if action_type == "url":
        webbrowser.open(str(value))
        return True

    if action_type == "key":
        import pyautogui

        pyautogui.press(str(value))
        return True

    raise ValueError(f"Unsupported action type: {action_type!r}")
