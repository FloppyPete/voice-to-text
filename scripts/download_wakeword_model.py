#!/usr/bin/env python3
"""
One-time download of openWakeWord ONNX assets for offline runtime (hey_mycroft).

Run while online. The dictation service loads from model_dir only (no network).
"""

from __future__ import annotations

import argparse
import sys
import urllib.request
from pathlib import Path

RELEASE = "v0.5.1"
BASE_URL = f"https://github.com/dscripka/openWakeWord/releases/download/{RELEASE}"
FILES = (
    "hey_mycroft_v0.1.onnx",
    "embedding_model.onnx",
    "melspectrogram.onnx",
)

DEFAULT_DIR = Path(__file__).resolve().parent.parent / "models" / "openwakeword"


def _download(url: str, dest: Path) -> None:
    dest.parent.mkdir(parents=True, exist_ok=True)
    print(f"  {dest.name} <- {url}")
    urllib.request.urlretrieve(url, dest)


def main() -> int:
    parser = argparse.ArgumentParser(description="Download openWakeWord ONNX models (hey_mycroft)")
    parser.add_argument(
        "--dest",
        type=Path,
        default=DEFAULT_DIR,
        help=f"Destination directory (default: {DEFAULT_DIR})",
    )
    args = parser.parse_args()
    dest: Path = args.dest
    dest.mkdir(parents=True, exist_ok=True)

    for name in FILES:
        path = dest / name
        if path.is_file() and path.stat().st_size > 0:
            print(f"Already present: {path}")
            continue
        _download(f"{BASE_URL}/{name}", path)

    missing = [f for f in FILES if not (dest / f).is_file()]
    if missing:
        print(f"Download incomplete; missing: {missing}", file=sys.stderr)
        return 1
    print(f"Done. Offline wake word model dir: {dest.resolve()}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
