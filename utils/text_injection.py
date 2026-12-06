"""Wayland text injection with graceful fallbacks.

X11 typing stays in always_on.py (xdotool). On Wayland the chain is:

1. ydotool type          (needs /dev/uinput access; ydotool 1.x also needs ydotoold)
                         ASCII-only text (ydotool types via a US keymap).
2. wtype                 (wlroots virtual-keyboard protocol; GNOME/Mutter does NOT
                         support it, so it is skipped on GNOME unless forced)
3. wl-copy + Ctrl+V      (paste keystroke via ydotool key, else python-evdev UInput)
4. wl-copy only          (text left on the clipboard; user presses Ctrl+V)

Every step logs why it was skipped or failed; nothing raises to the caller.
"""

from __future__ import annotations

import glob
import logging
import os
import shutil
import subprocess
import tempfile
import time
from typing import Callable, List, Mapping, Optional, Tuple

from utils.session_env import is_gnome

logger = logging.getLogger(__name__)

UINPUT_PATH = "/dev/uinput"

# ydotool 1.x defaults are 20 ms hold + 20 ms between keys = ~40 ms per character
# (26 chars took ~1.03 s on 2026-11-15). 5 + 5 ms types the same text ~4x faster.
DEFAULT_YDOTOOL_KEY_DELAY_MS = 5
DEFAULT_YDOTOOL_KEY_HOLD_MS = 5


def _which(name: str) -> Optional[str]:
    return shutil.which(name)


def uinput_writable(path: str = UINPUT_PATH) -> bool:
    return os.path.exists(path) and os.access(path, os.W_OK)


def ydotool_socket_candidates(env: Optional[Mapping[str, str]] = None) -> List[str]:
    env = os.environ if env is None else env
    out: List[str] = []
    if env.get("YDOTOOL_SOCKET"):
        out.append(env["YDOTOOL_SOCKET"])
    runtime = env.get("XDG_RUNTIME_DIR")
    if runtime:
        out.append(os.path.join(runtime, ".ydotool_socket"))
    out.append("/tmp/.ydotool_socket")
    return out


def find_ydotool_socket(env: Optional[Mapping[str, str]] = None) -> Optional[str]:
    for path in ydotool_socket_candidates(env):
        if os.path.exists(path):
            return path
    return None


def ydotool_usable(env: Optional[Mapping[str, str]] = None) -> Tuple[bool, str]:
    """ydotool works if ydotoold's socket exists (1.x) or /dev/uinput is writable (0.1.x)."""
    if not _which("ydotool"):
        return False, "ydotool not installed"
    sock = find_ydotool_socket(env)
    if sock:
        return True, f"ydotoold socket {sock}"
    if uinput_writable():
        return True, "direct /dev/uinput (no ydotoold socket)"
    return False, "no ydotoold socket and /dev/uinput not writable"


def _ydotool_env() -> dict:
    env = os.environ.copy()
    sock = find_ydotool_socket(env)
    if sock and not env.get("YDOTOOL_SOCKET"):
        env["YDOTOOL_SOCKET"] = sock
    return env


def _run(argv: List[str], input_text: Optional[str] = None, timeout: float = 15) -> subprocess.CompletedProcess:
    return subprocess.run(
        argv,
        input=input_text,
        capture_output=True,
        text=True,
        timeout=timeout,
        shell=False,
        env=_ydotool_env() if argv and os.path.basename(argv[0]) == "ydotool" else None,
    )


def type_with_ydotool(
    text: str,
    key_delay_ms: Optional[int] = None,
    key_hold_ms: Optional[int] = None,
) -> Tuple[bool, str]:
    ok, why = ydotool_usable()
    if not ok:
        return False, why
    if not text.isascii():
        return False, "text has non-ASCII characters (ydotool types US keymap only)"
    # Pass text via a private temp file: works for both ydotool 0.1.x and 1.x
    # (no shell, no argv quoting issues, nothing typed from a leading '-').
    tmpdir = os.environ.get("XDG_RUNTIME_DIR") or None
    with tempfile.NamedTemporaryFile("w", encoding="utf-8", dir=tmpdir, prefix="whisper-type-", suffix=".txt") as fh:
        fh.write(text)
        fh.flush()
        delay = DEFAULT_YDOTOOL_KEY_DELAY_MS if key_delay_ms is None else max(0, int(key_delay_ms))
        hold = DEFAULT_YDOTOOL_KEY_HOLD_MS if key_hold_ms is None else max(0, int(key_hold_ms))
        res = _run(
            ["ydotool", "type", "--file", fh.name, "--key-delay", str(delay), "--key-hold", str(hold)],
            timeout=max(15.0, len(text) * (delay + hold + 10) / 1000.0),
        )
    if res.returncode != 0:
        return False, f"ydotool type exit {res.returncode}: {(res.stderr or res.stdout).strip()[:200]}"
    err = (res.stderr or "").lower()
    if "failed to connect" in err or "permission denied" in err:
        return False, f"ydotool type: {res.stderr.strip()[:200]}"
    return True, f"ydotool type ({why})"


def type_with_wtype(text: str, force: bool = False) -> Tuple[bool, str]:
    if not _which("wtype"):
        return False, "wtype not installed"
    if is_gnome() and not force:
        return False, "skipped on GNOME (Mutter lacks the virtual-keyboard protocol)"
    res = _run(["wtype", "-"], input_text=text)
    if res.returncode != 0:
        return False, f"wtype exit {res.returncode}: {(res.stderr or res.stdout).strip()[:200]}"
    return True, "wtype"


def copy_to_clipboard(text: str) -> Tuple[bool, str]:
    if not _which("wl-copy"):
        return False, "wl-copy not installed (wl-clipboard)"
    try:
        # wl-copy forks a background server that owns the selection; the
        # foreground process exits once the data is handed over.
        res = subprocess.run(
            ["wl-copy"],
            input=text,
            text=True,
            capture_output=True,
            timeout=5,
            shell=False,
        )
    except subprocess.TimeoutExpired:
        return False, "wl-copy timed out"
    if res.returncode != 0:
        return False, f"wl-copy exit {res.returncode}: {res.stderr.strip()[:200]}"
    return True, "wl-copy"


def _paste_with_ydotool() -> Tuple[bool, str]:
    ok, why = ydotool_usable()
    if not ok:
        return False, why
    # ydotool 1.x: raw keycodes (29=LEFTCTRL, 47=V). ydotool 0.1.x: key names.
    for argv in (["ydotool", "key", "29:1", "47:1", "47:0", "29:0"], ["ydotool", "key", "ctrl+v"]):
        res = _run(argv, timeout=5)
        if res.returncode == 0 and "failed" not in (res.stderr or "").lower():
            return True, "ydotool key ctrl+v"
    return False, "ydotool key failed"


def _paste_with_evdev_uinput() -> Tuple[bool, str]:
    if not uinput_writable():
        return False, "/dev/uinput not writable"
    try:
        from evdev import UInput, ecodes as e
    except Exception as exc:  # pragma: no cover - import guard
        return False, f"python-evdev unavailable: {exc}"
    try:
        with UInput({e.EV_KEY: [e.KEY_LEFTCTRL, e.KEY_V]}, name="whisper-paste-kbd") as ui:
            time.sleep(0.3)  # let the compositor pick up the new device
            for code, val in ((e.KEY_LEFTCTRL, 1), (e.KEY_V, 1), (e.KEY_V, 0), (e.KEY_LEFTCTRL, 0)):
                ui.write(e.EV_KEY, code, val)
                ui.syn()
                time.sleep(0.02)
            time.sleep(0.1)
        return True, "evdev uinput ctrl+v"
    except Exception as exc:
        return False, f"evdev uinput failed: {exc}"


def paste_keystroke() -> Tuple[bool, str]:
    reasons = []
    for fn in (_paste_with_ydotool, _paste_with_evdev_uinput):
        ok, why = fn()
        if ok:
            return True, why
        reasons.append(why)
    return False, "; ".join(reasons)


def inject_text_wayland(
    text: str,
    ydotool_key_delay_ms: Optional[int] = None,
    ydotool_key_hold_ms: Optional[int] = None,
) -> Tuple[bool, str]:
    """Type text on Wayland. Returns (typed_or_pasted, method_or_reason)."""
    attempts: List[Tuple[str, Callable[[], Tuple[bool, str]]]] = [
        ("ydotool", lambda: type_with_ydotool(text, ydotool_key_delay_ms, ydotool_key_hold_ms)),
        ("wtype", lambda: type_with_wtype(text, force=os.environ.get("WHISPER_FORCE_WTYPE") == "1")),
    ]
    reasons = []
    for name, fn in attempts:
        try:
            ok, why = fn()
        except Exception as exc:
            ok, why = False, f"{name} error: {exc}"
        if ok:
            return True, why
        logger.info("Wayland typing: %s unavailable (%s)", name, why)
        reasons.append(f"{name}: {why}")

    copied, why = copy_to_clipboard(text)
    if not copied:
        logger.error("Wayland typing failed and clipboard copy failed (%s); tried %s", why, reasons)
        return False, f"no method worked ({'; '.join(reasons)}; clipboard: {why})"
    time.sleep(0.1)
    pasted, pwhy = paste_keystroke()
    if pasted:
        return True, f"wl-copy + {pwhy}"
    logger.warning(
        "Wayland: text copied to clipboard but no way to send Ctrl+V (%s). Press Ctrl+V to paste.",
        pwhy,
    )
    return False, "clipboard only (press Ctrl+V)"


def wayland_capabilities() -> dict:
    """Snapshot for logs/diagnostics (no side effects)."""
    yok, ywhy = ydotool_usable()
    return {
        "ydotool": ywhy if yok else f"unusable: {ywhy}",
        "wtype": "installed" if _which("wtype") else "missing",
        "wl-copy": "installed" if _which("wl-copy") else "missing",
        "uinput_writable": uinput_writable(),
        "gnome": is_gnome(),
        "input_devices_readable": any(os.access(p, os.R_OK) for p in glob.glob("/dev/input/event*")),
    }
