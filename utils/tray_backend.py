"""Pick a pystray backend that fits the session; never fatal.

X11: pystray's default selection (unchanged; in this venv that is 'xorg').
Wayland: try 'appindicator' (needs PyGObject + an AppIndicator typelib and the
GNOME AppIndicator extension), then 'xorg' via XWayland (GNOME's AppIndicator
extension shows legacy XEmbed icons when legacy-tray is enabled), else None
(no tray; dictation still works via F9/IPC and the web UI).

Override with WHISPER_TRAY_BACKEND=appindicator|xorg|gtk|none.
"""

from __future__ import annotations

import importlib
import logging
import os
import sys
from typing import Optional, Tuple

from utils.session_env import is_wayland

logger = logging.getLogger(__name__)

SYSTEM_DIST_PACKAGES = "/usr/lib/python3/dist-packages"


def _ensure_gi() -> bool:
    """Import gi; if the venv lacks it, borrow only the system gi package.

    The system path is appended temporarily (lowest priority) and removed
    right after, so nothing else from system site-packages leaks in.
    """
    try:
        import gi  # noqa: F401
        return True
    except ImportError:
        pass
    if not os.path.isdir(os.path.join(SYSTEM_DIST_PACKAGES, "gi")):
        return False
    added = SYSTEM_DIST_PACKAGES not in sys.path
    if added:
        sys.path.append(SYSTEM_DIST_PACKAGES)
    try:
        import gi  # noqa: F401
        return True
    except Exception as exc:
        logger.debug("System gi import failed: %s", exc)
        return False
    finally:
        if added:
            try:
                sys.path.remove(SYSTEM_DIST_PACKAGES)
            except ValueError:
                pass


def appindicator_available() -> Tuple[bool, str]:
    if not _ensure_gi():
        return False, "PyGObject (gi) not importable"
    import gi

    try:
        gi.require_version("Gtk", "3.0")
        from gi.repository import Gtk  # noqa: F401
    except Exception as exc:
        return False, f"Gtk 3 typelib unavailable: {exc}"
    for ns in ("AyatanaAppIndicator3", "AppIndicator3"):
        try:
            gi.require_version(ns, "0.1")
            importlib.import_module(f"gi.repository.{ns}")
            return True, ns
        except Exception:
            continue
    return False, "no AppIndicator3/AyatanaAppIndicator3 typelib (gir1.2-ayatanaappindicator3-0.1)"


def _import_pystray_with(backend: Optional[str]):
    for name in [m for m in sys.modules if m == "pystray" or m.startswith("pystray.")]:
        del sys.modules[name]
    if backend:
        os.environ["PYSTRAY_BACKEND"] = backend
    import pystray

    return pystray


def load_pystray():
    """Return (pystray_module_or_None, backend_name)."""
    forced = (os.environ.get("WHISPER_TRAY_BACKEND") or "").strip().lower()
    if forced == "none":
        return None, "none"
    if forced:
        candidates = [forced]
    elif is_wayland():
        candidates = []
        ok, why = appindicator_available()
        if ok:
            candidates.append("appindicator")
        else:
            logger.info("Tray: AppIndicator backend unavailable on Wayland (%s)", why)
        if os.environ.get("DISPLAY"):
            candidates.append("xorg")
        else:
            logger.info("Tray: no DISPLAY (XWayland) for xorg backend")
    else:
        # X11 / unknown: keep pystray's own default choice (unchanged behaviour).
        try:
            import pystray

            return pystray, getattr(pystray.Icon, "__module__", "default")
        except Exception as exc:
            logger.error("Tray: pystray import failed (%s); running without tray", exc)
            return None, "none"

    for backend in candidates:
        try:
            mod = _import_pystray_with(backend)
            logger.info("Tray: using pystray backend '%s'", backend)
            return mod, backend
        except Exception as exc:
            logger.warning("Tray: pystray backend '%s' failed to load: %s", backend, exc)
    logger.warning("Tray: no usable tray backend; dictation continues without a tray icon")
    return None, "none"


def appindicator_extension_enabled() -> Optional[bool]:
    """True/False if GNOME's AppIndicator extension is enabled, None if unknown."""
    import shutil
    import subprocess

    if not shutil.which("gnome-extensions"):
        return None
    try:
        out = subprocess.run(
            ["gnome-extensions", "list", "--enabled"],
            capture_output=True, text=True, timeout=5,
        ).stdout
    except Exception:
        return None
    return any("appindicator" in line.lower() for line in out.splitlines())
