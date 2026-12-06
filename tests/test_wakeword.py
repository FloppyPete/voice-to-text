"""Wake word controller and API tests (mocked; no mic/GPU)."""

import json
import time
import urllib.request
from pathlib import Path
from unittest.mock import MagicMock, patch

import pytest
import yaml

from utils.event_hub import EventHub
from utils.local_web_server import LocalWebServer
from utils.toggle_recording import ToggleRecordingController, ToggleState
from utils.wakeword_controller import (
    WakeWordController,
    describe_wakeword_import_error,
    resolve_wakeword_paths,
)


class _FakeTray:
    def __init__(self, busy: bool = False):
        self.busy = busy
        self.detections = []
        self.toggle_controller = ToggleRecordingController(30.0)
        self.transcription_lock = __import__("threading").Lock()
        self._hotkey_phase = None
        self.enrollment_controller = None
        if busy:
            self.transcription_lock.acquire()

    def is_busy_for_wakeword(self) -> bool:
        if self.busy:
            return True
        return self.toggle_controller.state != ToggleState.IDLE

    def on_wakeword_detected(self, score: float) -> None:
        self.detections.append(score)


def _config(tmp_path, **wake_overrides):
    model_dir = tmp_path / "oww"
    model_dir.mkdir(exist_ok=True)
    for name in ("hey_mycroft_v0.1.onnx", "melspectrogram.onnx", "embedding_model.onnx"):
        (model_dir / name).write_bytes(b"x")
    cfg = {
        "wake_word": {
            "enabled": False,
            "model_dir": str(model_dir),
            **wake_overrides,
        },
        "audio": {"sample_rate": 16000},
    }
    return cfg


def test_describe_import_error_includes_module_name():
    exc = ModuleNotFoundError("No module named 'sklearn'")
    exc.name = "sklearn"
    msg = describe_wakeword_import_error(exc)
    assert "sklearn" in msg


def test_resolve_wakeword_paths(tmp_path):
    cfg = _config(tmp_path)
    d, w, m, e = resolve_wakeword_paths(cfg)
    assert w.name == "hey_mycroft_v0.1.onnx"
    assert m.name == "melspectrogram.onnx"


def test_load_failure_reports_error(tmp_path):
    cfg = {"wake_word": {"enabled": False, "model_dir": str(tmp_path / "missing")}}
    tray = _FakeTray()

    def boom(*_a, **_k):
        raise FileNotFoundError("missing onnx")

    ww = WakeWordController(tray, cfg, model_loader=boom)
    assert not ww.model_ready
    assert ww.status_snapshot()["wake_word_error"]


def test_detection_triggers_when_idle(tmp_path):
    cfg = _config(tmp_path)
    tray = _FakeTray()
    fake_model = MagicMock()

    def loader(*_args, **_kwargs):
        return fake_model

    ww = WakeWordController(tray, cfg, model_loader=loader)
    ww.threshold = 0.5
    ww.cooldown_seconds = 0.0
    assert ww._maybe_trigger_from_score(0.9)


def test_ignore_while_busy(tmp_path):
    cfg = _config(tmp_path)
    tray = _FakeTray(busy=True)
    ww = WakeWordController(tray, cfg, model_loader=lambda *a, **k: MagicMock())
    assert not ww._maybe_trigger_from_score(0.99)


def test_cooldown_blocks_second_trigger(tmp_path):
    cfg = _config(tmp_path)
    tray = _FakeTray()
    ww = WakeWordController(tray, cfg, model_loader=lambda *a, **k: MagicMock())
    ww.cooldown_seconds = 60.0
    assert ww._maybe_trigger_from_score(0.8)
    assert not ww._maybe_trigger_from_score(0.95)


def test_set_runtime_enabled_requires_model(tmp_path):
    cfg = {"wake_word": {"enabled": False, "model_dir": "/nope"}}
    tray = _FakeTray()
    ww = WakeWordController(tray, cfg, model_loader=lambda *a, **k: (_ for _ in ()).throw(OSError("x")))
    ok, msg = ww.set_runtime_enabled(True)
    assert not ok
    assert msg


def test_wakeword_api_toggle(tmp_path):
    cfg = _config(tmp_path)

    class Tray:
        def __init__(self):
            self.wakeword_controller = WakeWordController(
                _FakeTray(), cfg, model_loader=lambda *a, **k: MagicMock()
            )
            self.transcript_history = MagicMock()
            self.transcript_history.list_newest_first.return_value = []
            self.transcript_ui_queue = MagicMock()
            self.transcript_ui_queue.drain.return_value = []
            self.speaker_identifier = MagicMock()
            self.speaker_identifier.store.list_enrolled.return_value = []

        def web_status_snapshot(self):
            snap = {"state": "Idle", "recording_timer": "0:00", "mic_level": 0.0}
            snap.update(self.wakeword_controller.status_snapshot())
            return snap

    hub = EventHub()
    tray = Tray()
    tray.wakeword_controller.start_listener = MagicMock()
    tray.wakeword_controller.stop_listener = MagicMock()
    server = LocalWebServer(tray, hub, host="127.0.0.1", port=18768)
    server.start()
    try:
        req = urllib.request.Request(
            "http://127.0.0.1:18768/api/wakeword",
            data=json.dumps({"enabled": True}).encode(),
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        with urllib.request.urlopen(req, timeout=2) as resp:
            data = json.loads(resp.read().decode())
        assert data["ok"] is True
        assert data["wake_word_enabled"] is True
    finally:
        tray.wakeword_controller.shutdown()
        server.stop()


def test_on_wakeword_calls_hotkey():
    from always_on import WhisperTrayApp

    app = WhisperTrayApp.__new__(WhisperTrayApp)
    app.hotkey_transcribe = MagicMock()
    WhisperTrayApp.on_wakeword_detected(app, 0.77)
    app.hotkey_transcribe.assert_called_once()
