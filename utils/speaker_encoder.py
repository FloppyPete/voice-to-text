"""Local SpeechBrain ECAPA-TDNN encoder (CPU, offline-only)."""

from __future__ import annotations

import logging
import os
import threading
from pathlib import Path
from typing import List, Optional

import numpy as np

from utils.config_loader import get_project_root
from utils.speaker_similarity import average_embeddings, l2_normalize

logger = logging.getLogger(__name__)


class SpeakerEncoder:
    """Lazy-load ECAPA from a on-disk folder; never hits the network when configured offline."""

    def __init__(self, model_path: str, sample_rate: int = 16000) -> None:
        self._model_path = self._resolve_model_path(model_path)
        self.sample_rate = int(sample_rate)
        self._classifier = None
        self._lock = threading.Lock()

    @staticmethod
    def _resolve_model_path(model_path: str) -> Path:
        path = Path(model_path)
        if not path.is_absolute():
            path = Path(get_project_root()) / path
        return path.resolve()

    def is_model_present(self) -> bool:
        path = self._model_path
        return path.is_dir() and (path / "hyperparams.yaml").is_file()

    def _load_classifier(self):
        if self._classifier is not None:
            return self._classifier
        with self._lock:
            if self._classifier is not None:
                return self._classifier
            if not self.is_model_present():
                raise FileNotFoundError(
                    f"Speaker model not found at {self._model_path}. "
                    "Run scripts/download_speaker_model.py once while online."
                )
            os.environ.setdefault("HF_HUB_OFFLINE", "1")
            from speechbrain.inference.speaker import EncoderClassifier

            local = str(self._model_path)
            logger.info("Loading speaker encoder from %s (CPU, offline)", self._model_path)
            # hyperparams.yaml lists HF repo id in pretrained_path; override for HF_HUB_OFFLINE=1
            self._classifier = EncoderClassifier.from_hparams(
                source=local,
                savedir=local,
                run_opts={"device": "cpu"},
                overrides={"pretrained_path": local},
            )
            return self._classifier

    def _pcm_to_waveform(self, pcm_bytes: bytes):
        import torch

        audio = (
            np.frombuffer(pcm_bytes, dtype=np.int16).astype(np.float32) / 32768.0
        )
        if audio.size == 0:
            raise ValueError("empty audio")
        return torch.from_numpy(audio).unsqueeze(0)

    def embed_pcm(self, pcm_bytes: bytes) -> np.ndarray:
        classifier = self._load_classifier()
        import torch

        waveform = self._pcm_to_waveform(pcm_bytes)
        with torch.no_grad():
            embedding = classifier.encode_batch(waveform)
        vec = embedding.squeeze().cpu().numpy().astype(np.float64)
        return l2_normalize(vec)

    def embed_pcm_segments(
        self,
        pcm_bytes: bytes,
        segment_seconds: float = 3.0,
        min_segment_seconds: float = 1.0,
    ) -> List[np.ndarray]:
        """Split PCM into fixed windows and embed each (for enrollment averaging)."""
        audio = np.frombuffer(pcm_bytes, dtype=np.int16)
        if audio.size == 0:
            return []
        seg_samples = max(int(segment_seconds * self.sample_rate), 1)
        min_samples = int(min_segment_seconds * self.sample_rate)
        embeddings: List[np.ndarray] = []
        for start in range(0, len(audio), seg_samples):
            chunk = audio[start : start + seg_samples]
            if chunk.size < min_samples:
                continue
            embeddings.append(self.embed_pcm(chunk.tobytes()))
        if not embeddings and audio.size >= min_samples:
            embeddings.append(self.embed_pcm(pcm_bytes))
        return embeddings

    def embed_pcm_averaged(
        self,
        pcm_bytes: bytes,
        segment_seconds: float = 3.0,
    ) -> np.ndarray:
        segments = self.embed_pcm_segments(pcm_bytes, segment_seconds=segment_seconds)
        if not segments:
            raise ValueError("audio too short for enrollment")
        return average_embeddings(segments)
