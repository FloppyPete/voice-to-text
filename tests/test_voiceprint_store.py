"""Voiceprint persistence tests (temp dir, synthetic embeddings)."""

import json
from pathlib import Path

import numpy as np
import pytest

from utils.speaker_similarity import l2_normalize
from utils.voiceprint_store import (
    VoiceprintStore,
    combine_voiceprint_sample,
    slugify_voiceprint_name,
)


def test_slugify_voiceprint_name():
    assert slugify_voiceprint_name("Alice Smith") == "Alice_Smith"


def test_save_load_and_delete(tmp_path: Path):
    store = VoiceprintStore(tmp_path)
    emb = np.array([0.1, 0.2, 0.3], dtype=np.float32)
    meta = store.save_voiceprint("Alice", emb, script_id="default")
    assert meta.slug == "Alice"
    assert meta.sample_count == 1

    json_path = tmp_path / "Alice.json"
    npy_path = tmp_path / "Alice.npy"
    assert json_path.is_file()
    assert npy_path.is_file()
    assert (json_path.stat().st_mode & 0o777) == 0o600

    with open(json_path, encoding="utf-8") as f:
        data = json.load(f)
    assert data["name"] == "Alice"
    assert data["script_id"] == "default"
    assert data["sample_count"] == 1

    loaded = store.load_all_embeddings()
    assert "Alice" in loaded
    assert loaded["Alice"].shape == (3,)

    assert store.delete_voiceprint("Alice")
    assert not json_path.is_file()
    assert not npy_path.is_file()


def test_reenroll_adds_sample_updates_mean(tmp_path: Path):
    store = VoiceprintStore(tmp_path)
    v1 = l2_normalize(np.array([1.0, 0.0, 0.0]))
    v2 = l2_normalize(np.array([0.0, 1.0, 0.0]))
    store.save_voiceprint("Alice", v1, script_id="default")
    meta = store.save_voiceprint("Alice", v2, script_id="default")
    assert meta.sample_count == 2

    with open(tmp_path / "Alice.json", encoding="utf-8") as f:
        data = json.load(f)
    assert data["sample_count"] == 2

    loaded = store.load_all_embeddings()["Alice"]
    expected = l2_normalize((v1 + v2) / 2.0)
    assert np.allclose(loaded, expected, atol=1e-5)


def test_legacy_voiceprint_without_sample_count(tmp_path: Path):
    """Pre-multi-sample JSON (single-sample file) counts as one sample."""
    slug = "Alice"
    legacy_vec = l2_normalize(np.array([0.6, 0.8, 0.0]))
    with open(tmp_path / f"{slug}.json", "w", encoding="utf-8") as f:
        json.dump(
            {
                "name": "Alice",
                "slug": slug,
                "created_at": 1.0,
                "script_id": "default",
            },
            f,
        )
    np.save(tmp_path / f"{slug}.npy", legacy_vec.astype(np.float32))

    store = VoiceprintStore(tmp_path)
    metas = store.list_enrolled()
    assert len(metas) == 1
    assert metas[0].sample_count == 1
    assert np.allclose(store.load_all_embeddings()["Alice"], legacy_vec, atol=1e-5)

    meta = store.save_voiceprint("Alice", np.array([0.0, 0.0, 1.0]), script_id="default")
    assert meta.sample_count == 2


def test_combine_voiceprint_sample():
    v1 = l2_normalize(np.array([1.0, 0.0]))
    v2 = l2_normalize(np.array([0.0, 1.0]))
    new_sum, count, mean = combine_voiceprint_sample(v1, 1, v2)
    assert count == 2
    assert np.allclose(mean, l2_normalize((v1 + v2) / 2.0), atol=1e-6)
    assert np.allclose(new_sum, v1 + v2, atol=1e-6)


def test_combine_rejects_mismatch():
    with pytest.raises(ValueError):
        combine_voiceprint_sample(np.array([1.0, 0.0]), 1, np.array([1.0, 0.0, 0.0]))
