"""Tests for in-memory transcript history."""

import pytest

from utils.transcript_history import TranscriptHistory, TranscriptEntry


class TestTranscriptHistory:
    def test_add_and_list_newest_first(self):
        hist = TranscriptHistory(max_entries=10)
        hist.add("first")
        hist.add("second")
        texts = [e.text for e in hist.list_newest_first()]
        assert texts == ["second", "first"]

    def test_speaker_placeholder(self):
        hist = TranscriptHistory()
        entry = hist.add("hello", speaker=None)
        assert entry.speaker is None
        entry2 = hist.add("hi", speaker="speaker-1")
        assert entry2.speaker == "speaker-1"

    def test_clear(self):
        hist = TranscriptHistory()
        hist.add("a")
        hist.clear()
        assert len(hist) == 0

    def test_rejects_empty(self):
        hist = TranscriptHistory()
        with pytest.raises(ValueError):
            hist.add("   ")

    def test_max_entries(self):
        hist = TranscriptHistory(max_entries=2)
        hist.add("1")
        hist.add("2")
        hist.add("3")
        assert [e.text for e in hist.list_newest_first()] == ["3", "2"]
