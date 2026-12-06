"""Tests for IPC toggle recording state machine (no display/GPU)."""

import threading
import time

import pytest

from utils.toggle_recording import (
    ToggleAction,
    ToggleRecordingController,
    ToggleState,
)


class TestToggleRecordingController:
    def test_first_toggle_starts_recording(self):
        ctrl = ToggleRecordingController(max_record_seconds=30.0)
        action = ctrl.on_toggle(now=100.0)
        assert action == ToggleAction.START_RECORDING
        assert ctrl.state == ToggleState.RECORDING
        assert not ctrl.stop_event.is_set()

    def test_second_toggle_stops_recording(self):
        ctrl = ToggleRecordingController(max_record_seconds=30.0)
        ctrl.on_toggle(now=0.0)
        action = ctrl.on_toggle(now=1.0)
        assert action == ToggleAction.STOP_RECORDING
        assert ctrl.state == ToggleState.TRANSCRIBING
        assert ctrl.stop_event.is_set()

    def test_toggle_ignored_while_transcribing(self):
        ctrl = ToggleRecordingController(max_record_seconds=30.0)
        ctrl.on_toggle(now=0.0)
        ctrl.on_toggle(now=1.0)
        action = ctrl.on_toggle(now=2.0)
        assert action == ToggleAction.IGNORED_BUSY
        assert ctrl.state == ToggleState.TRANSCRIBING

    def test_revert_start_after_failed_lock(self):
        ctrl = ToggleRecordingController(max_record_seconds=30.0)
        ctrl.on_toggle(now=0.0)
        ctrl.revert_start()
        assert ctrl.state == ToggleState.IDLE
        assert ctrl.stop_event.is_set()

    def test_reset_idle_after_error(self):
        ctrl = ToggleRecordingController(max_record_seconds=30.0)
        ctrl.on_toggle(now=0.0)
        ctrl.enter_transcribing()
        ctrl.reset_idle()
        assert ctrl.state == ToggleState.IDLE
        assert not ctrl.stop_event.is_set()

    def test_safety_timeout(self):
        ctrl = ToggleRecordingController(max_record_seconds=10.0)
        ctrl.on_toggle(now=0.0)
        assert ctrl.safety_timeout_reached(9.9) is False
        assert ctrl.safety_timeout_reached(10.0) is True
        assert ctrl.safety_timeout_reached(15.0) is True

    def test_safety_timeout_not_while_idle(self):
        ctrl = ToggleRecordingController(max_record_seconds=10.0)
        assert ctrl.safety_timeout_reached(100.0) is False

    def test_thread_safe_concurrent_toggle(self):
        ctrl = ToggleRecordingController(max_record_seconds=30.0)
        results = []

        def worker():
            results.append(ctrl.on_toggle())

        threads = [threading.Thread(target=worker) for _ in range(8)]
        for t in threads:
            t.start()
        for t in threads:
            t.join()

        starts = sum(1 for r in results if r == ToggleAction.START_RECORDING)
        stops = sum(1 for r in results if r == ToggleAction.STOP_RECORDING)
        ignored = sum(1 for r in results if r == ToggleAction.IGNORED_BUSY)
        assert starts >= 1
        assert starts + stops + ignored == 8
        assert ctrl.state in (ToggleState.IDLE, ToggleState.RECORDING, ToggleState.TRANSCRIBING)

    def test_recording_elapsed(self):
        ctrl = ToggleRecordingController(max_record_seconds=30.0)
        ctrl.on_toggle(now=5.0)
        assert ctrl.recording_elapsed(7.5) == pytest.approx(2.5)
