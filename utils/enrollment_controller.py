"""Background voice enrollment (no raw audio on disk)."""

from __future__ import annotations

import logging
import threading
from typing import Callable, Optional, Tuple

import numpy as np

from utils.speaker_encoder import SpeakerEncoder
from utils.voiceprint_store import VoiceprintStore

logger = logging.getLogger(__name__)


class EnrollmentController:
    def __init__(
        self,
        transcriber_getter: Callable[[], object],
        encoder: SpeakerEncoder,
        store: VoiceprintStore,
        on_voiceprints_changed: Optional[Callable[[], None]] = None,
        on_level: Optional[Callable[[float], None]] = None,
    ) -> None:
        self._get_transcriber = transcriber_getter
        self.encoder = encoder
        self.store = store
        self._on_voiceprints_changed = on_voiceprints_changed
        self._on_level = on_level
        self._lock = threading.Lock()
        self._stop_event: Optional[threading.Event] = None
        self._record_thread: Optional[threading.Thread] = None
        self._pcm_result: Optional[bytes] = None
        self._recording = False
        self._last_error: Optional[str] = None

    @property
    def is_recording(self) -> bool:
        with self._lock:
            return self._recording

    @property
    def last_error(self) -> Optional[str]:
        with self._lock:
            return self._last_error

    def start_recording(self, max_seconds: float = 120.0) -> Tuple[bool, str]:
        with self._lock:
            if self._recording:
                return False, "already recording"
            transcriber = self._get_transcriber()
            if transcriber is None:
                return False, "transcriber not ready"
            if not self.encoder.is_model_present():
                return False, "speaker model missing; run scripts/download_speaker_model.py"
            self._last_error = None
            self._pcm_result = None
            self._recording = True
            self._stop_event = threading.Event()

        def worker():
            pcm = None
            try:
                pcm = transcriber.record_audio_manual(
                    self._stop_event,
                    max_seconds=max_seconds,
                    on_level=self._on_level,
                )
            except Exception as exc:
                logger.error("Enrollment record failed: %s", exc)
                with self._lock:
                    self._last_error = str(exc)
            with self._lock:
                self._pcm_result = pcm
                self._recording = False

        self._record_thread = threading.Thread(target=worker, name="web-enroll-record", daemon=True)
        self._record_thread.start()
        return True, "recording"

    def stop_and_save(self, display_name: str, script_id: str) -> Tuple[bool, str]:
        with self._lock:
            if not self._recording and self._pcm_result is None:
                stop = self._stop_event
            else:
                stop = self._stop_event
        if stop is not None:
            stop.set()
        if self._record_thread is not None:
            self._record_thread.join(timeout=30.0)

        with self._lock:
            pcm = self._pcm_result
            self._pcm_result = None
            self._recording = False

        if not pcm:
            return False, self._last_error or "no audio captured"

        try:
            embedding = self.encoder.embed_pcm_averaged(pcm)
            self.store.save_voiceprint(display_name.strip(), embedding, script_id=script_id)
            if self._on_voiceprints_changed:
                self._on_voiceprints_changed()
            return True, "saved"
        except Exception as exc:
            logger.error("Enrollment save failed: %s", exc)
            return False, str(exc)
