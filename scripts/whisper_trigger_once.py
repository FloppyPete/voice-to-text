#!/usr/bin/env python3
"""
Trigger the always_on workflow via Unix domain socket.

Linux desktop shortcuts can run this script to poke the background daemon
without root privileges:

  Default: TRIGGER — silence-based single-shot transcription (unchanged)
  --toggle: TOGGLE — start/stop manual recording (press twice)
"""

import argparse
import os
import socket
import sys
from pathlib import Path

# Add parent directory to path to import utils
sys.path.insert(0, str(Path(__file__).parent.parent))
from utils.config_loader import load_config

DEFAULT_SOCKET_PATH = "/tmp/whisperclone.sock"


def load_socket_path() -> str:
    """Read socket path from config.yaml (falls back to default)."""
    config = load_config()
    ipc_config = config.get("ipc") or {}
    return ipc_config.get("socket_path") or DEFAULT_SOCKET_PATH


def send_message(socket_path: str, message: str) -> int:
    if not os.path.exists(socket_path):
        print(
            f"Socket not found at {socket_path}. Is always_on.py running?",
            file=sys.stderr,
        )
        return 1

    try:
        with socket.socket(socket.AF_UNIX, socket.SOCK_STREAM) as client:
            client.connect(socket_path)
            client.sendall(f"{message}\n".encode("utf-8"))
    except Exception as exc:
        print(f"Failed to send {message}: {exc}", file=sys.stderr)
        return 2

    return 0


def main() -> int:
    parser = argparse.ArgumentParser(description="Send TRIGGER or TOGGLE to always_on IPC")
    parser.add_argument(
        "--toggle",
        action="store_true",
        help="Send TOGGLE (start/stop recording) instead of TRIGGER",
    )
    args = parser.parse_args()

    socket_path = load_socket_path()
    message = "TOGGLE" if args.toggle else "TRIGGER"
    return send_message(socket_path, message)


if __name__ == "__main__":
    raise SystemExit(main())
