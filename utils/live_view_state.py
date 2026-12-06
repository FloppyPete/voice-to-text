"""Map toggle controller state to live UI labels."""

from __future__ import annotations

from typing import Optional

from utils.toggle_recording import ToggleRecordingController, ToggleState


def live_status_label(
    controller: ToggleRecordingController,
    *,
    hotkey_phase: Optional[str] = None,
) -> str:
    """
    Return Idle, Recording, or Transcribing for the live window.

    hotkey_phase: optional override when TRIGGER path is active (listening/transcribing).
    """
    state = controller.state
    if state == ToggleState.RECORDING:
        return "Recording"
    if state == ToggleState.TRANSCRIBING:
        return "Transcribing"
    if hotkey_phase in ("listening", "recording"):
        return "Recording"
    if hotkey_phase == "transcribing":
        return "Transcribing"
    return "Idle"
