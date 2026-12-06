"""mouse_buttons_trigger.sh --dry-run and supervisor mock tests."""

import os
import subprocess
import time
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
SCRIPT = ROOT / "scripts" / "mouse_buttons_trigger.sh"
MOCK_BIN = ROOT / "tests" / "fixtures" / "bin"


def _env(**extra: str) -> dict[str, str]:
    env = os.environ.copy()
    env["XDG_SESSION_TYPE"] = "x11"
    env["PATH"] = f"{MOCK_BIN}:{env.get('PATH', '')}"
    env.update(extra)
    return env


def test_dry_run_describes_actions():
    result = subprocess.run(
        [str(SCRIPT), "--dry-run"],
        cwd=str(ROOT),
        env=_env(),
        capture_output=True,
        text=True,
        timeout=10,
        check=False,
    )
    assert result.returncode == 0, result.stderr
    out = result.stdout
    assert "id=17" in out
    assert "device 'BT5.0 Mouse' -> id=17" in out
    assert "whisper_trigger_once.py --toggle" in out
    assert "buttons 8 and 9" in out
    assert "supervisor" in out.lower()
    assert "re-check map" in out
    assert "test-xi2 --root" in out


def test_missing_device_dry_run_would_wait():
    result = subprocess.run(
        [str(SCRIPT), "--dry-run"],
        cwd=str(ROOT),
        env=_env(MOUSE_MOCK_ABSENT="1", MOUSE_NAME="No Such Mouse XYZ"),
        capture_output=True,
        text=True,
        timeout=10,
        check=False,
    )
    assert result.returncode == 0, result.stderr
    assert "device not present, would wait" in result.stdout


def test_dry_run_resolves_new_id_after_list_change():
    with tempfile.NamedTemporaryFile(mode="w", delete=False, suffix=".xinput") as f17:
        f17.write(
            "⎜   ↳ BT5.0 Mouse                               id=17\t[slave  pointer  (2)]\n"
        )
        path17 = f17.name
    with tempfile.NamedTemporaryFile(mode="w", delete=False, suffix=".xinput") as f22:
        f22.write(
            "⎜   ↳ BT5.0 Mouse                               id=22\t[slave  pointer  (2)]\n"
        )
        path22 = f22.name

    env = _env(MOUSE_MOCK_LIST_FILE=path17)
    r1 = subprocess.run(
        [str(SCRIPT), "--dry-run"],
        cwd=str(ROOT),
        env=env,
        capture_output=True,
        text=True,
        timeout=10,
        check=False,
    )
    assert r1.returncode == 0
    assert "id=17" in r1.stdout

    env["MOUSE_MOCK_LIST_FILE"] = path22
    r2 = subprocess.run(
        [str(SCRIPT), "--dry-run"],
        cwd=str(ROOT),
        env=env,
        capture_output=True,
        text=True,
        timeout=10,
        check=False,
    )
    assert r2.returncode == 0
    assert "id=22" in r2.stdout
    assert "id=17" not in r2.stdout


def test_supervisor_reconnects_after_vanish_new_id():
    with tempfile.TemporaryDirectory() as tmp:
        phase_file = Path(tmp) / "phase"
        phase_file.write_text("0", encoding="utf-8")
        env = _env(
            MOUSE_MOCK_PHASE_FILE=str(phase_file),
            MOUSE_MOCK_XI2_INSTANT_EXIT="1",
            MOUSE_TRIGGER_POLL_SECONDS="0.2",
            MOUSE_TRIGGER_MAP_CHECK_SECONDS="0.2",
        )
        proc = subprocess.Popen(
            [str(SCRIPT)],
            cwd=str(ROOT),
            env=env,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
        )
        time.sleep(2.5)
        proc.kill()
        _, err = proc.communicate(timeout=5)

        assert "listening on BT5.0 Mouse (id=17)" in err
        assert "rescanning" in err
        assert "listening on BT5.0 Mouse (id=22)" in err


def test_reapplies_map_when_device_resets_button_map():
    with tempfile.TemporaryDirectory() as tmp:
        map_file = Path(tmp) / "map"
        map_file.write_text("1 2 3 4 5 6 7 8 9 10 11 12", encoding="utf-8")
        env = _env(
            MOUSE_MOCK_MAP_FILE=str(map_file),
            MOUSE_MOCK_SIMULATE_BT_RESET="1",
            MOUSE_TRIGGER_MAP_CHECK_SECONDS="0.3",
        )
        proc = subprocess.Popen(
            [str(SCRIPT)],
            cwd=str(ROOT),
            env=env,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
        )
        time.sleep(1.2)
        proc.kill()
        _, err = proc.communicate(timeout=5)

        assert err.count("re-applied map") >= 2


def test_root_mode_parses_raw_button_press():
    env = _env(
        MOUSE_MOCK_XI2_BUTTON8="1",
        MOUSE_TRIGGER_MAP_CHECK_SECONDS="0.2",
    )
    proc = subprocess.Popen(
        [str(SCRIPT)],
        cwd=str(ROOT),
        env=env,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
    )
    time.sleep(0.8)
    proc.kill()
    _, err = proc.communicate(timeout=5)
    assert "button press 8" in err


def test_root_mode_parses_xi_raw_button_press_detail_9():
    env = _env(
        MOUSE_MOCK_XI2_BUTTON9="1",
        MOUSE_TRIGGER_MAP_CHECK_SECONDS="0.2",
    )
    proc = subprocess.Popen(
        [str(SCRIPT)],
        cwd=str(ROOT),
        env=env,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
    )
    time.sleep(0.8)
    proc.kill()
    _, err = proc.communicate(timeout=5)
    assert "button press 9" in err
