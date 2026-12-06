"""Session detection, Wayland typing chain, tray selection (no display, nothing typed)."""

import subprocess
from unittest.mock import patch

from utils import session_env, text_injection as ti


def test_session_type_detection():
    assert session_env.session_type({"XDG_SESSION_TYPE": "x11"}) == "x11"
    assert session_env.session_type({"XDG_SESSION_TYPE": "wayland"}) == "wayland"
    assert session_env.session_type({"WAYLAND_DISPLAY": "wayland-0"}) == "wayland"
    assert session_env.session_type({"DISPLAY": ":0"}) == "x11"
    assert session_env.session_type({}) == "unknown"
    assert session_env.session_type({"XDG_SESSION_TYPE": "x11", "WHISPER_SESSION_TYPE": "wayland"}) == "wayland"


def _cp(rc=0, err=""):
    return subprocess.CompletedProcess([], rc, "", err)


def test_ydotool_used_when_usable():
    with patch.object(ti, "ydotool_usable", return_value=(True, "sock")), \
         patch.object(ti, "_run", return_value=_cp(0)) as run:
        ok, how = ti.inject_text_wayland("hello")
    assert ok and how.startswith("ydotool type")
    argv = run.call_args[0][0]
    assert argv[:3] == ["ydotool", "type", "--file"]


def test_non_ascii_skips_ydotool_type_and_pastes():
    with patch.object(ti, "ydotool_usable", return_value=(True, "sock")), \
         patch.object(ti, "_which", side_effect=lambda n: None if n == "wtype" else "/usr/bin/" + n), \
         patch.object(ti, "copy_to_clipboard", return_value=(True, "wl-copy")), \
         patch.object(ti, "_run", return_value=_cp(0)) as run:
        ok, how = ti.inject_text_wayland("café")
    assert ok and "wl-copy" in how and "ctrl+v" in how
    assert run.call_args_list[0][0][0][:2] == ["ydotool", "key"]


def test_wtype_skipped_on_gnome():
    with patch.object(ti, "_which", return_value="/usr/bin/wtype"), \
         patch.object(ti, "is_gnome", return_value=True):
        ok, why = ti.type_with_wtype("x")
    assert not ok and "GNOME" in why


def test_clipboard_only_when_no_keystroke_path():
    with patch.object(ti, "ydotool_usable", return_value=(False, "missing")), \
         patch.object(ti, "_which", return_value=None), \
         patch.object(ti, "copy_to_clipboard", return_value=(True, "wl-copy")), \
         patch.object(ti, "uinput_writable", return_value=False):
        ok, how = ti.inject_text_wayland("hi")
    assert not ok and "clipboard only" in how


def test_nothing_available_fails_gracefully():
    with patch.object(ti, "ydotool_usable", return_value=(False, "missing")), \
         patch.object(ti, "_which", return_value=None):
        ok, how = ti.inject_text_wayland("hi")
    assert not ok and "no method worked" in how


def test_tray_none_backend(monkeypatch):
    from utils import tray_backend

    monkeypatch.setenv("WHISPER_TRAY_BACKEND", "none")
    mod, name = tray_backend.load_pystray()
    assert mod is None and name == "none"


def test_ydotool_type_passes_fast_key_timing():
    with patch.object(ti, "ydotool_usable", return_value=(True, "sock")), \
         patch.object(ti, "_run", return_value=_cp(0)) as run:
        ok, _ = ti.inject_text_wayland("hello")
        assert ok
        argv = run.call_args[0][0]
        assert argv[argv.index("--key-delay") + 1] == str(ti.DEFAULT_YDOTOOL_KEY_DELAY_MS)
        assert argv[argv.index("--key-hold") + 1] == str(ti.DEFAULT_YDOTOOL_KEY_HOLD_MS)
        ti.inject_text_wayland("hello", ydotool_key_delay_ms=12, ydotool_key_hold_ms=8)
        argv = run.call_args[0][0]
        assert argv[argv.index("--key-delay") + 1] == "12"
        assert argv[argv.index("--key-hold") + 1] == "8"
