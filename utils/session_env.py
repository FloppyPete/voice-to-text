"""Desktop session detection (X11 vs Wayland).

Override for testing with WHISPER_SESSION_TYPE=x11|wayland.
"""

from __future__ import annotations

import os
from typing import Mapping, Optional


def session_type(env: Optional[Mapping[str, str]] = None) -> str:
    """Return 'wayland', 'x11', or 'unknown'."""
    env = os.environ if env is None else env
    override = (env.get("WHISPER_SESSION_TYPE") or "").strip().lower()
    if override in ("x11", "wayland"):
        return override
    xdg = (env.get("XDG_SESSION_TYPE") or "").strip().lower()
    if xdg in ("x11", "wayland"):
        return xdg
    if env.get("WAYLAND_DISPLAY"):
        return "wayland"
    if env.get("DISPLAY"):
        return "x11"
    return "unknown"


def is_wayland(env: Optional[Mapping[str, str]] = None) -> bool:
    return session_type(env) == "wayland"


def is_gnome(env: Optional[Mapping[str, str]] = None) -> bool:
    env = os.environ if env is None else env
    desk = (env.get("XDG_CURRENT_DESKTOP") or "") + ":" + (env.get("XDG_SESSION_DESKTOP") or "")
    return "gnome" in desk.lower()
