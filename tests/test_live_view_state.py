"""Tests for live status label mapping."""

from utils.live_view_state import live_status_label
from utils.toggle_recording import ToggleRecordingController, ToggleState


class TestLiveViewState:
    def test_idle(self):
        ctrl = ToggleRecordingController(30.0)
        assert live_status_label(ctrl) == "Idle"

    def test_recording_from_toggle(self):
        ctrl = ToggleRecordingController(30.0)
        ctrl.on_toggle(now=0.0)
        assert live_status_label(ctrl) == "Recording"

    def test_transcribing_from_toggle(self):
        ctrl = ToggleRecordingController(30.0)
        ctrl.on_toggle(now=0.0)
        ctrl.on_toggle(now=1.0)
        assert live_status_label(ctrl) == "Transcribing"

    def test_hotkey_listening_shows_recording(self):
        ctrl = ToggleRecordingController(30.0)
        assert live_status_label(ctrl, hotkey_phase="listening") == "Recording"

    def test_hotkey_transcribing(self):
        ctrl = ToggleRecordingController(30.0)
        assert live_status_label(ctrl, hotkey_phase="transcribing") == "Transcribing"
