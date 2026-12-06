#!/usr/bin/env python3
"""Side mouse buttons 8/9 -> Whisper TOGGLE via python-evdev (works on Wayland and X11).

Reads the mouse directly from /dev/input/event*, so it needs read access to
those nodes (user in the 'input' group, or a udev rule). X11 button 8 is
BTN_SIDE and button 9 is BTN_EXTRA.

Suppressing the buttons' normal Back/Forward action (what xinput's
set-button-map does on X11) needs an exclusive grab plus a pass-through
virtual mouse on /dev/uinput. That happens automatically when /dev/uinput is
writable (--grab auto). Otherwise the script only listens, so 8/9 still also
act as Back/Forward in browsers.

Usage: mouse_buttons_evdev.py [--dry-run] [--grab auto|yes|no] [mouse name]
Env:   MOUSE_NAME (default 'BT5.0 Mouse'), MOUSE_TRIGGER_POLL_SECONDS (default 1)
"""

from __future__ import annotations

import argparse
import errno
import glob
import os
import select
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
TOGGLE_SCRIPT = ROOT / "scripts" / "whisper_trigger_once.py"
VENV_PYTHON = ROOT / "venv" / "bin" / "python"
DEBOUNCE_S = 0.3
UINPUT = "/dev/uinput"
PASSTHRU_NAME = "whisper-mouse-passthrough"


def log(msg: str) -> None:
    print(f"mouse_buttons_evdev: {msg}", file=sys.stderr, flush=True)


def import_evdev():
    try:
        import evdev  # noqa: F401
        from evdev import ecodes

        return evdev, ecodes
    except ImportError:
        log("python-evdev missing: run venv/bin/pip install evdev")
        sys.exit(1)


def readable_event_nodes() -> tuple[list[str], list[str]]:
    nodes = sorted(glob.glob("/dev/input/event*"))
    ok = [n for n in nodes if os.access(n, os.R_OK)]
    return nodes, ok


def find_devices(evdev, ecodes, name: str):
    """Event devices whose name contains `name` and that report BTN_SIDE/BTN_EXTRA."""
    found = []
    _, readable = readable_event_nodes()
    for path in readable:
        try:
            dev = evdev.InputDevice(path)
        except OSError:
            continue
        keys = dev.capabilities().get(ecodes.EV_KEY, [])
        if name.lower() in dev.name.lower() and dev.name != PASSTHRU_NAME and (
            ecodes.BTN_SIDE in keys or ecodes.BTN_EXTRA in keys
        ):
            found.append(dev)
        else:
            dev.close()
    return found


def run_toggle(python: str) -> None:
    subprocess.run([python, str(TOGGLE_SCRIPT), "--toggle"],
                   stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, check=False)


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("name", nargs="?", default=os.environ.get("MOUSE_NAME", "BT5.0 Mouse"))
    ap.add_argument("--dry-run", action="store_true")
    ap.add_argument("--grab", choices=("auto", "yes", "no"), default=os.environ.get("MOUSE_TRIGGER_GRAB", "auto"))
    args = ap.parse_args()
    poll = float(os.environ.get("MOUSE_TRIGGER_POLL_SECONDS", "1"))
    python = str(VENV_PYTHON) if VENV_PYTHON.exists() else sys.executable
    evdev, ecodes = import_evdev()
    trigger_codes = {ecodes.BTN_SIDE: 8, ecodes.BTN_EXTRA: 9}

    nodes, readable = readable_event_nodes()
    uinput_ok = os.path.exists(UINPUT) and os.access(UINPUT, os.W_OK)
    want_grab = args.grab == "yes" or (args.grab == "auto" and uinput_ok)
    if args.grab == "yes" and not uinput_ok:
        log(f"--grab yes needs write access to {UINPUT}")
        return 2

    if args.dry_run:
        print(f"dry-run: session={os.environ.get('XDG_SESSION_TYPE', 'unset')} backend=evdev")
        print(f"dry-run: /dev/input event nodes readable: {len(readable)}/{len(nodes)}")
        if nodes and not readable:
            print("dry-run: no permission to read /dev/input (add user to 'input' group or a udev rule)")
        devs = find_devices(evdev, ecodes, args.name)
        if devs:
            for d in devs:
                print(f"dry-run: device '{d.name}' -> {d.path}")
                d.close()
        else:
            print(f"dry-run: device not present (or unreadable), would wait (poll every {poll}s for '{args.name}')")
        print(f"dry-run: /dev/uinput writable: {uinput_ok}; grab mode: {'grab + pass-through' if want_grab else 'listen only (8/9 still Back/Forward)'}")
        print(f"dry-run: on button 8/9 press would run: {python} {TOGGLE_SCRIPT} --toggle")
        print(f"dry-run: debounce {int(DEBOUNCE_S * 1000)}ms; supervisor loop re-scans after disconnect")
        return 0

    if nodes and not readable:
        log("cannot read /dev/input/event* (permission denied). Add user to the 'input' group "
            "(sudo usermod -aG input $USER, then log out/in) or install a udev rule.")
        return 2

    last = 0.0
    waiting = False
    while True:
        devs = find_devices(evdev, ecodes, args.name)
        if not devs:
            if not waiting:
                log(f"waiting for {args.name}")
                waiting = True
            time.sleep(poll)
            continue
        waiting = False
        uis = {}
        try:
            for d in devs:
                if want_grab:
                    try:
                        ui = evdev.UInput.from_device(d, name=PASSTHRU_NAME)
                        d.grab()
                        uis[d.fd] = ui
                    except Exception as exc:
                        log(f"grab/pass-through failed on {d.path} ({exc}); listening only")
            log("listening on " + ", ".join(f"{d.name} ({d.path})" for d in devs)
                + (" [grabbed]" if uis else " [listen only]"))
            by_fd = {d.fd: d for d in devs}
            while True:
                r, _, _ = select.select(list(by_fd), [], [], 5.0)
                for fd in r:
                    d = by_fd[fd]
                    for ev in d.read():
                        if ev.type == ecodes.EV_KEY and ev.code in trigger_codes:
                            if ev.value == 1:
                                now = time.monotonic()
                                if now - last >= DEBOUNCE_S:
                                    last = now
                                    log(f"button press {trigger_codes[ev.code]}")
                                    run_toggle(python)
                            continue  # never forward 8/9 when grabbed
                        ui = uis.get(fd)
                        if ui is not None:
                            ui.write_event(ev)
        except OSError as exc:
            if exc.errno not in (errno.ENODEV, errno.EIO, errno.EBADF):
                log(f"read error: {exc}")
            log(f"device {args.name} disconnected; rescanning...")
        except KeyboardInterrupt:
            return 0
        finally:
            for d in devs:
                try:
                    d.ungrab()
                except Exception:
                    pass
                try:
                    d.close()
                except Exception:
                    pass
            for ui in uis.values():
                try:
                    ui.close()
                except Exception:
                    pass
        time.sleep(poll)


if __name__ == "__main__":
    sys.exit(main())
