"""Thread-safe queue of transcript entries for UI consumers (web UI / history sync)."""

from __future__ import annotations

import threading
from typing import List, Optional

from utils.transcript_history import TranscriptEntry, TranscriptHistory


class TranscriptUiQueue:
    """Background threads enqueue; the UI layer drains."""

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._pending: List[TranscriptEntry] = []

    def enqueue(self, entry: TranscriptEntry) -> None:
        with self._lock:
            self._pending.append(entry)

    def drain(self) -> List[TranscriptEntry]:
        with self._lock:
            pending = self._pending
            self._pending = []
            return pending

    @property
    def pending_count(self) -> int:
        with self._lock:
            return len(self._pending)


def record_completed_transcript(
    history: TranscriptHistory,
    ui_queue: TranscriptUiQueue,
    text: str,
    speaker: Optional[str] = None,
    speaker_similarity: Optional[float] = None,
) -> Optional[TranscriptEntry]:
    """
    Persist a finished transcription in memory and queue it for the Live view.

    Returns the entry, or None if text is empty.
    """
    try:
        entry = history.add(
            text,
            speaker=speaker,
            speaker_similarity=speaker_similarity,
        )
    except ValueError:
        return None
    ui_queue.enqueue(entry)
    return entry
