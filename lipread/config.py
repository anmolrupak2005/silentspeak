"""Configuration loading and action execution for SilentSpeak."""

from __future__ import annotations

import json
import subprocess
import sys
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


SPOTIFY_ACTIONS: dict[str, dict[str, Any]] = {
    "open": {"type": "spotify", "value": "open"},
    "close": {"type": "spotify", "value": "pause"},
    "next": {"type": "spotify", "value": "next"},
    "back": {"type": "spotify", "value": "previous"},
    "play": {"type": "spotify", "value": "play"},
    "stop": {"type": "spotify", "value": "pause"},
    "up": {"type": "spotify", "value": "volumeup"},
    "down": {"type": "spotify", "value": "volumedown"},
    "yes": {"type": "spotify", "value": "playpause"},
    "no": {"type": "spotify", "value": "previous"},
}


def _run_osascript(script: str) -> bool:
    """Run an AppleScript snippet on macOS and return True on success."""
    proc = subprocess.run(
        ["osascript", "-e", script],
        capture_output=True,
        text=True,
        check=False,
    )
    if proc.returncode != 0 and proc.stderr.strip():
        print(f"osascript warning: {proc.stderr.strip()}")
    return proc.returncode == 0


def _macos_adjust_system_volume(delta: int) -> bool:
    """Adjust macOS system output volume by delta (-100..100)."""
    script = (
        f"set v to (output volume of (get volume settings)) + ({int(delta)})\n"
        "if v > 100 then set v to 100\n"
        "if v < 0 then set v to 0\n"
        "set volume output volume v"
    )
    return _run_osascript(script)


def _run_spotify_action(cmd: str) -> bool:
    """Control Spotify directly (AppleScript on macOS works even when unfocused)."""
    cmd = cmd.lower()
    if sys.platform == "darwin":
        scripts = {
            "open": 'tell application "Spotify" to activate',
            "play": 'tell application "Spotify" to play',
            "pause": 'tell application "Spotify" to pause',
            "playpause": 'tell application "Spotify" to playpause',
            "next": 'tell application "Spotify" to next track',
            "previous": 'tell application "Spotify" to previous track',
            "volumeup": (
                'tell application "Spotify"\n'
                "  set v to sound volume + 15\n"
                "  if v > 100 then set v to 100\n"
                "  set sound volume to v\n"
                "end tell"
            ),
            "volumedown": (
                'tell application "Spotify"\n'
                "  set v to sound volume - 15\n"
                "  if v < 0 then set v to 0\n"
                "  set sound volume to v\n"
                "end tell"
            ),
        }
        if cmd not in scripts:
            raise ValueError(f"Unsupported Spotify action: {cmd!r}")
        return _run_osascript(scripts[cmd])

    # Windows / Linux fallback via media keys & web player
    if cmd == "open":
        webbrowser.open("https://open.spotify.com")
        return True
    import pyautogui

    key_map = {
        "play": "playpause",
        "pause": "playpause",
        "playpause": "playpause",
        "next": "nexttrack",
        "previous": "prevtrack",
        "volumeup": "volumeup",
        "volumedown": "volumedown",
    }
    if cmd not in key_map:
        raise ValueError(f"Unsupported Spotify action: {cmd!r}")
    pyautogui.press(key_map[cmd])
    return True


def run_action(action: dict[str, Any] | None) -> bool:
    """Execute a command action via webbrowser, macOS AppleScript, or PyAutoGUI.

    Supported action types:
      - "url": open URL in default browser
      - "key": press a key (uses native macOS volume AppleScript for volumeup/volumedown)
      - "hotkey": press a key combination list, e.g. ["command", "right"]
      - "spotify": control Spotify directly (works even when unfocused on macOS)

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

    if action_type == "spotify":
        return _run_spotify_action(str(value))

    if action_type == "hotkey":
        import pyautogui

        keys = [str(k) for k in value] if isinstance(value, (list, tuple)) else [str(value)]
        pyautogui.hotkey(*keys)
        return True

    if action_type == "key":
        key_name = str(value).lower()
        # PyAutoGUI virtual keycodes 72/73 do not change system volume on modern macOS
        if sys.platform == "darwin" and key_name == "volumeup":
            return _macos_adjust_system_volume(+10)
        if sys.platform == "darwin" and key_name == "volumedown":
            return _macos_adjust_system_volume(-10)

        import pyautogui

        pyautogui.press(str(value))
        return True

    raise ValueError(f"Unsupported action type: {action_type!r}")
