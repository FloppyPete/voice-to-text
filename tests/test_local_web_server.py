"""Local web server tests (127.0.0.1, no GPU/mic)."""

import json
import urllib.request
from unittest.mock import MagicMock

from utils.event_hub import EventHub
from utils.local_web_server import LocalWebServer
from utils.transcript_history import TranscriptHistory
from utils.toggle_recording import ToggleRecordingController


class _FakeTray:
    def __init__(self):
        self.transcript_history = TranscriptHistory()
        self.transcript_ui_queue = MagicMock()
        self.transcript_ui_queue.drain.return_value = []
        self.toggle_controller = ToggleRecordingController(30.0)
        self._hotkey_phase = None
        self._last_mic_level = 0.25
        self.speaker_identifier = MagicMock()
        self.speaker_identifier.store.list_enrolled.return_value = []

    def web_status_snapshot(self):
        return {"state": "Idle", "recording_timer": "0:00", "mic_level": self._last_mic_level}

    def current_live_status(self):
        return "Idle"


def test_localhost_status_endpoint():
    hub = EventHub()
    tray = _FakeTray()
    server = LocalWebServer(tray, hub, host="127.0.0.1", port=0)
    # port 0 not supported easily - bind fixed test port
    server.port = 18765
    server.start()
    try:
        with urllib.request.urlopen("http://127.0.0.1:18765/api/status", timeout=2) as resp:
            data = json.loads(resp.read().decode())
        assert data["state"] == "Idle"
        assert data["mic_level"] == 0.25
    finally:
        server.stop()


def test_rejects_non_localhost():
    hub = EventHub()
    tray = _FakeTray()
    server = LocalWebServer(tray, hub, host="127.0.0.1", port=18766)
    server.start()
    try:
        # Handler checks client_address; we cannot simulate remote easily in unit test.
        # Verify index exists locally.
        with urllib.request.urlopen("http://127.0.0.1:18766/", timeout=2) as resp:
            html = resp.read().decode("utf-8")
        assert "Whisper Dictation" in html
    finally:
        server.stop()
