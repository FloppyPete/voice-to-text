"""Identify enrolled speakers from recorded PCM (CPU, local model)."""

from __future__ import annotations

import logging
import threading
from concurrent.futures import ThreadPoolExecutor, TimeoutError as FuturesTimeoutError
from typing import Dict, Optional, Tuple

import numpy as np

from utils.speaker_encoder import SpeakerEncoder
from utils.speaker_similarity import match_voiceprint
from utils.voiceprint_store import VoiceprintStore, default_voiceprints_dir

logger = logging.getLogger(__name__)

IdentifyResult = Tuple[Optional[str], Optional[float]]


class SpeakerIdentifier:
    """
    Compare a probe clip to enrolled voiceprints.

    Returns (name, score), (\"Unknown\", score), or (None, None) on technical failure.
    """

    def __init__(
        self,
        config: dict,
        encoder: Optional[SpeakerEncoder] = None,
        store: Optional[VoiceprintStore] = None,
    ) -> None:
        sp_cfg = config.get("speaker") or {}
        self.enabled = bool(sp_cfg.get("enabled", True))
        self.threshold = float(sp_cfg.get("similarity_threshold", 0.75))
        self.timeout = float(sp_cfg.get("identify_timeout_seconds", 1.0))
        model_path = sp_cfg.get("model_path", "models/spkrec-ecapa-voxceleb")
        sample_rate = int(config.get("audio", {}).get("sample_rate", 16000))
        vp_dir = sp_cfg.get("voiceprints_dir")
        store_root = default_voiceprints_dir() if not vp_dir else vp_dir

        self.encoder = encoder or SpeakerEncoder(model_path, sample_rate=sample_rate)
        self.store = store or VoiceprintStore(store_root)
        self._embeddings_cache: Dict[str, np.ndarray] = {}
        self._cache_lock = threading.Lock()
        self._executor = ThreadPoolExecutor(max_workers=1, thread_name_prefix="speaker-id")

    def invalidate_voiceprint_cache(self) -> None:
        with self._cache_lock:
            self._embeddings_cache = {}

    def _cached_enrolled(self) -> Dict[str, np.ndarray]:
        with self._cache_lock:
            if not self._embeddings_cache:
                self._embeddings_cache = self.store.load_all_embeddings()
            return dict(self._embeddings_cache)

    def identify_pcm(self, pcm_bytes: bytes) -> IdentifyResult:
        if not self.enabled or not pcm_bytes:
            return None, None
        if not self.encoder.is_model_present():
            logger.warning("Speaker model missing; skipping identification")
            return None, None
        enrolled = self._cached_enrolled()
        if not enrolled:
            return "Unknown", 0.0

        future = self._executor.submit(self._identify_sync, pcm_bytes, enrolled)
        try:
            return future.result(timeout=self.timeout)
        except FuturesTimeoutError:
            logger.warning("Speaker identification timed out after %.2fs", self.timeout)
            future.cancel()
            return None, None
        except Exception as exc:
            logger.warning("Speaker identification failed: %s", exc)
            return None, None

    def _identify_sync(
        self, pcm_bytes: bytes, enrolled: Dict[str, np.ndarray]
    ) -> IdentifyResult:
        probe = self.encoder.embed_pcm(pcm_bytes)
        label, score = match_voiceprint(probe, enrolled, self.threshold)
        return label, score

    def shutdown(self) -> None:
        self._executor.shutdown(wait=False, cancel_futures=True)
