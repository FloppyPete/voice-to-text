"""Persist enrolled speaker embeddings outside the git tree."""

from __future__ import annotations

import json
import os
import re
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np

from utils.speaker_similarity import l2_normalize

DEFAULT_VOICEPRINTS_DIR = Path.home() / ".local" / "share" / "whisper-transcriber" / "voiceprints"

_SAFE_NAME = re.compile(r"[^a-zA-Z0-9._-]+")


def default_voiceprints_dir() -> Path:
    return DEFAULT_VOICEPRINTS_DIR


def slugify_voiceprint_name(display_name: str) -> str:
    slug = _SAFE_NAME.sub("_", (display_name or "").strip()).strip("._")
    if not slug:
        raise ValueError("empty voiceprint name")
    return slug[:120]


@dataclass
class VoiceprintMeta:
    name: str
    slug: str
    created_at: float
    script_id: str
    sample_count: int = 1


def combine_voiceprint_sample(
    existing_sum: np.ndarray,
    existing_count: int,
    new_sample: np.ndarray,
) -> Tuple[np.ndarray, int, np.ndarray]:
    """
    Add one L2-normalized sample to a running sum.

    Returns (new_sum, new_count, l2_normalized_mean).
    """
    if existing_count < 1:
        raise ValueError("existing_count must be >= 1")
    sample = l2_normalize(new_sample)
    base = np.asarray(existing_sum, dtype=np.float64).reshape(-1)
    if base.shape != sample.shape:
        raise ValueError("embedding dimension mismatch")
    new_count = existing_count + 1
    new_sum = base + sample
    mean = l2_normalize(new_sum / new_count)
    return new_sum, new_count, mean


class VoiceprintStore:
    """
    JSON metadata + .npy per enrolled speaker.

    The .npy file stores the **sum** of L2-normalized sample embeddings; divide by
    sample_count and L2-normalize when loading for identification. Legacy voiceprints
    (no sample_count in JSON) are treated as one sample whose .npy is that single
    embedding vector.
    """

    def __init__(self, root: Path) -> None:
        self.root = Path(root)
        self._ensure_private_dir(self.root)

    @staticmethod
    def _ensure_private_dir(path: Path) -> None:
        path.mkdir(parents=True, exist_ok=True)
        try:
            os.chmod(path, 0o700)
        except OSError:
            pass

    @staticmethod
    def _chmod_private_file(path: Path) -> None:
        try:
            os.chmod(path, 0o600)
        except OSError:
            pass

    def _paths(self, slug: str) -> tuple[Path, Path]:
        return self.root / f"{slug}.json", self.root / f"{slug}.npy"

    def list_enrolled(self) -> List[VoiceprintMeta]:
        metas: List[VoiceprintMeta] = []
        if not self.root.is_dir():
            return metas
        for json_path in sorted(self.root.glob("*.json")):
            try:
                with open(json_path, "r", encoding="utf-8") as f:
                    data = json.load(f)
                metas.append(
                    VoiceprintMeta(
                        name=str(data.get("name", json_path.stem)),
                        slug=json_path.stem,
                        created_at=float(data.get("created_at", 0.0)),
                        script_id=str(data.get("script_id", "")),
                        sample_count=int(data.get("sample_count", 1)),
                    )
                )
            except (OSError, json.JSONDecodeError, TypeError, ValueError):
                continue
        return metas

    def load_all_embeddings(self) -> Dict[str, np.ndarray]:
        """Map display name -> embedding vector."""
        enrolled: Dict[str, np.ndarray] = {}
        for meta in self.list_enrolled():
            npy_path = self.root / f"{meta.slug}.npy"
            if not npy_path.is_file():
                continue
            try:
                vec = np.load(npy_path)
                sum_vec = np.asarray(vec, dtype=np.float64).reshape(-1)
                count = max(1, meta.sample_count)
                enrolled[meta.name] = l2_normalize(sum_vec / count)
            except OSError:
                continue
        return enrolled

    def _load_accumulator(self, slug: str) -> Optional[Tuple[dict, int, np.ndarray]]:
        json_path, npy_path = self._paths(slug)
        if not npy_path.is_file():
            return None
        data: dict = {}
        if json_path.is_file():
            try:
                with open(json_path, "r", encoding="utf-8") as f:
                    data = json.load(f)
            except (OSError, json.JSONDecodeError):
                data = {}
        count = int(data.get("sample_count", 1))
        if count < 1:
            count = 1
        sum_vec = np.asarray(np.load(npy_path), dtype=np.float64).reshape(-1)
        return data, count, sum_vec

    def save_voiceprint(
        self,
        display_name: str,
        embedding: np.ndarray,
        script_id: str,
    ) -> VoiceprintMeta:
        slug = slugify_voiceprint_name(display_name)
        json_path, npy_path = self._paths(slug)
        name = display_name.strip()
        sample = l2_normalize(embedding)

        existing = self._load_accumulator(slug)
        if existing is not None:
            data, count, sum_vec = existing
            sum_vec, count, _mean = combine_voiceprint_sample(sum_vec, count, sample)
            created_at = float(data.get("created_at", time.time()))
        else:
            count = 1
            sum_vec = sample
            created_at = time.time()

        meta = VoiceprintMeta(
            name=name,
            slug=slug,
            created_at=created_at,
            script_id=script_id,
            sample_count=count,
        )
        payload = {
            "name": meta.name,
            "slug": meta.slug,
            "created_at": meta.created_at,
            "script_id": meta.script_id,
            "sample_count": meta.sample_count,
        }
        with open(json_path, "w", encoding="utf-8") as f:
            json.dump(payload, f, indent=2)
            f.write("\n")
        self._chmod_private_file(json_path)
        np.save(npy_path, np.asarray(sum_vec, dtype=np.float32).reshape(-1))
        self._chmod_private_file(npy_path)
        return meta

    def delete_voiceprint(self, slug: str) -> bool:
        json_path, npy_path = self._paths(slug)
        removed = False
        for path in (json_path, npy_path):
            if path.is_file():
                path.unlink()
                removed = True
        return removed

    def load_embedding_by_slug(self, slug: str) -> Optional[np.ndarray]:
        npy_path = self.root / f"{slug}.npy"
        if not npy_path.is_file():
            return None
        sum_vec = np.asarray(np.load(npy_path), dtype=np.float64).reshape(-1)
        count = 1
        json_path, _ = self._paths(slug)
        if json_path.is_file():
            try:
                with open(json_path, "r", encoding="utf-8") as f:
                    data = json.load(f)
                count = max(1, int(data.get("sample_count", 1)))
            except (OSError, json.JSONDecodeError, TypeError, ValueError):
                pass
        return l2_normalize(sum_vec / count)
