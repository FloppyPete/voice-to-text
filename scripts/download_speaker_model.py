#!/usr/bin/env python3
"""
One-time download of SpeechBrain ECAPA-TDNN (ungated) into the project tree.

Run while online. The unified app sets HF_HUB_OFFLINE=1 and loads weights from this
folder by overriding hyperparams pretrained_path to the absolute local directory
(see utils/speaker_encoder.py).
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

REPO_ID = "speechbrain/spkrec-ecapa-voxceleb"
DEFAULT_DIR = Path(__file__).resolve().parent.parent / "models" / "spkrec-ecapa-voxceleb"


def main() -> int:
    parser = argparse.ArgumentParser(description="Download local ECAPA speaker model")
    parser.add_argument(
        "--dest",
        type=Path,
        default=DEFAULT_DIR,
        help=f"Destination directory (default: {DEFAULT_DIR})",
    )
    args = parser.parse_args()
    dest: Path = args.dest
    dest.mkdir(parents=True, exist_ok=True)

    try:
        from huggingface_hub import snapshot_download
    except ImportError:
        print("Install huggingface_hub: pip install huggingface_hub", file=sys.stderr)
        return 1

    print(f"Downloading {REPO_ID} -> {dest}")
    snapshot_download(
        repo_id=REPO_ID,
        local_dir=str(dest),
        local_dir_use_symlinks=False,
    )
    hyper = dest / "hyperparams.yaml"
    if not hyper.is_file():
        print("Warning: hyperparams.yaml not found after download; check the folder.", file=sys.stderr)
        return 1
    print(f"Done. Offline load path: {dest.resolve()}")
    print("Runtime uses overrides pretrained_path=that directory (no huggingface.co fetch).")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
