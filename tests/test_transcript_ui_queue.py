"""Tests for transcript → UI queue delivery (no GPU/display)."""

from utils.transcript_history import TranscriptHistory
from utils.transcript_ui_queue import TranscriptUiQueue, record_completed_transcript


class TestTranscriptUiQueue:
    def test_completed_transcription_enqueues_for_ui(self):
        """Regression: backend must queue transcript entries for UI consumers."""
        history = TranscriptHistory()
        ui_queue = TranscriptUiQueue()

        entry = record_completed_transcript(history, ui_queue, "hello from toggle")

        assert entry is not None
        assert len(history) == 1
        assert ui_queue.pending_count == 1
        pending = ui_queue.drain()
        assert len(pending) == 1
        assert pending[0].text == "hello from toggle"
        assert ui_queue.pending_count == 0

    def test_empty_text_not_recorded(self):
        history = TranscriptHistory()
        ui_queue = TranscriptUiQueue()
        assert record_completed_transcript(history, ui_queue, "   ") is None
        assert len(history) == 0
        assert ui_queue.pending_count == 0

    def test_trigger_and_toggle_paths_share_delivery(self):
        history = TranscriptHistory()
        ui_queue = TranscriptUiQueue()
        record_completed_transcript(history, ui_queue, "first")
        record_completed_transcript(history, ui_queue, "second")
        drained = ui_queue.drain()
        assert [e.text for e in drained] == ["first", "second"]
