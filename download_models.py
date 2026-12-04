"""Download the MediaPipe Face Landmarker task bundle into models/."""

from __future__ import annotations

import argparse
import sys
import urllib.request
from pathlib import Path

from lipread.config import FACE_LANDMARKER_PATH

FACE_LANDMARKER_URL = (
    "https://storage.googleapis.com/mediapipe-models/"
    "face_landmarker/face_landmarker/float16/latest/face_landmarker.task"
)


def download_face_landmarker(dest: Path = FACE_LANDMARKER_PATH, force: bool = False) -> Path:
    """Download face_landmarker.task if missing (or if force=True)."""
    dest = Path(dest)
    dest.parent.mkdir(parents=True, exist_ok=True)

    if dest.exists() and dest.stat().st_size > 0 and not force:
        size_mb = dest.stat().st_size / (1024 * 1024)
        print(f"Model already present: {dest} ({size_mb:.2f} MB)")
        return dest

    tmp_path = dest.with_suffix(dest.suffix + ".part")
    print(f"Downloading MediaPipe Face Landmarker from:\n  {FACE_LANDMARKER_URL}")
    print(f"Destination:\n  {dest}")

    def _reporthook(block_num: int, block_size: int, total_size: int) -> None:
        if total_size <= 0:
            return
        downloaded = min(block_num * block_size, total_size)
        pct = 100.0 * downloaded / total_size
        mb_done = downloaded / (1024 * 1024)
        mb_total = total_size / (1024 * 1024)
        sys.stdout.write(f"\r  Progress: {pct:5.1f}% ({mb_done:.2f}/{mb_total:.2f} MB)")
        sys.stdout.flush()

    try:
        urllib.request.urlretrieve(FACE_LANDMARKER_URL, tmp_path, reporthook=_reporthook)
        sys.stdout.write("\n")
        tmp_path.replace(dest)
    except Exception:
        if tmp_path.exists():
            tmp_path.unlink()
        raise

    size_mb = dest.stat().st_size / (1024 * 1024)
    print(f"Download complete: {dest} ({size_mb:.2f} MB)")
    return dest


def main() -> None:
    parser = argparse.ArgumentParser(description="Download required MediaPipe models.")
    parser.add_argument(
        "--dest",
        type=Path,
        default=FACE_LANDMARKER_PATH,
        help="Destination file path for face_landmarker.task",
    )
    parser.add_argument(
        "--force",
        action="store_true",
        help="Re-download even if the file already exists",
    )
    args = parser.parse_args()
    download_face_landmarker(dest=args.dest, force=args.force)


if __name__ == "__main__":
    main()
