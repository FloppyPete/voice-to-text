"""
Toggle recording session state (Linux IPC TOGGLE).

Thread-safe idle → recording → transcribing → idle cycle with a max duration guard.
"""

from __future__ import annotations

import enum
import threading
import time
from typing import Optional


class ToggleState(enum.Enum):
    IDLE = "idle"
    RECORDING = "recording"
    TRANSCRIBING = "transcribing"


class ToggleAction(enum.Enum):
    START_RECORDING = "start_recording"
    STOP_RECORDING = "stop_recording"
    IGNORED_BUSY = "ignored_busy"


class ToggleRecordingController:
    """Manages toggle recording lifecycle (no I/O; testable with injected time)."""

    def __init__(self, max_record_seconds: float) -> None:
        self._lock = threading.Lock()
        self._state = ToggleState.IDLE
        self._stop_event = threading.Event()
        self._record_started_at: Optional[float] = None
        self._max_record_seconds = max(1.0, float(max_record_seconds))

    @property
    def stop_event(self) -> threading.Event:
        return self._stop_event

    @property
    def state(self) -> ToggleState:
        with self._lock:
            return self._state

    @property
    def max_record_seconds(self) -> float:
        return self._max_record_seconds

    def on_toggle(self, now: Optional[float] = None) -> ToggleAction:
        """Handle one TOGGLE IPC message."""
        if now is None:
            now = time.monotonic()
        with self._lock:
            if self._state == ToggleState.TRANSCRIBING:
                return ToggleAction.IGNORED_BUSY
            if self._state == ToggleState.RECORDING:
                self._state = ToggleState.TRANSCRIBING
                self._stop_event.set()
                return ToggleAction.STOP_RECORDING
            self._state = ToggleState.RECORDING
            self._stop_event.clear()
            self._record_started_at = now
            return ToggleAction.START_RECORDING

    def revert_start(self) -> None:
        """Undo a START when the daemon could not acquire the transcription lock."""
        with self._lock:
            if self._state == ToggleState.RECORDING:
                self._state = ToggleState.IDLE
                self._record_started_at = None
                self._stop_event.set()

    def enter_transcribing(self) -> None:
        with self._lock:
            self._state = ToggleState.TRANSCRIBING

    def reset_idle(self) -> None:
        with self._lock:
            self._state = ToggleState.IDLE
            self._record_started_at = None
            self._stop_event.clear()

    def recording_elapsed(self, now: float) -> float:
        with self._lock:
            if self._record_started_at is None:
                return 0.0
            return max(0.0, now - self._record_started_at)

    def safety_timeout_reached(self, now: float) -> bool:
        """True when recording exceeded max_record_seconds (still in RECORDING state)."""
        with self._lock:
            if self._state != ToggleState.RECORDING:
                return False
            if self._record_started_at is None:
                return False
            return (now - self._record_started_at) >= self._max_record_seconds
