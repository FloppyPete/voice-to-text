"""In-memory transcription history (never persisted to disk)."""

from __future__ import annotations

import threading
import time
from dataclasses import dataclass, field
from typing import List, Optional


@dataclass
class TranscriptEntry:
    text: str
    created_at: float = field(default_factory=time.time)
    speaker: Optional[str] = None
    speaker_similarity: Optional[float] = None


class TranscriptHistory:
    """Thread-safe newest-first transcript list living in process memory only."""

    def __init__(self, max_entries: int = 200) -> None:
        self._lock = threading.Lock()
        self._entries: List[TranscriptEntry] = []
        self._max_entries = max(1, int(max_entries))

    def add(
        self,
        text: str,
        speaker: Optional[str] = None,
        speaker_similarity: Optional[float] = None,
    ) -> TranscriptEntry:
        stripped = (text or "").strip()
        if not stripped:
            raise ValueError("empty transcript")
        entry = TranscriptEntry(
            text=stripped,
            speaker=speaker,
            speaker_similarity=speaker_similarity,
        )
        with self._lock:
            self._entries.insert(0, entry)
            if len(self._entries) > self._max_entries:
                del self._entries[self._max_entries :]
        return entry

    def clear(self) -> None:
        with self._lock:
            self._entries.clear()

    def list_newest_first(self) -> List[TranscriptEntry]:
        with self._lock:
            return list(self._entries)

    def __len__(self) -> int:
        with self._lock:
            return len(self._entries)
