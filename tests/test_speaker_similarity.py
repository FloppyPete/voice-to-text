"""Speaker similarity and threshold tests (synthetic vectors only)."""

import numpy as np
import pytest

from utils.speaker_similarity import (
    average_embeddings,
    cosine_similarity,
    l2_normalize,
    match_voiceprint,
)


def test_l2_normalize_unit_length():
    v = np.array([3.0, 4.0])
    n = l2_normalize(v)
    assert pytest.approx(np.linalg.norm(n), rel=1e-6) == 1.0


def test_cosine_identical_vectors():
    a = l2_normalize(np.array([1.0, 2.0, 3.0]))
    assert cosine_similarity(a, a) == pytest.approx(1.0, abs=1e-6)


def test_match_voiceprint_above_threshold():
    alice = l2_normalize(np.array([1.0, 0.0, 0.0]))
    bob = l2_normalize(np.array([0.0, 1.0, 0.0]))
    probe = l2_normalize(np.array([0.95, 0.05, 0.0]))
    enrolled = {"Alice": alice, "Bob": bob}
    name, score = match_voiceprint(probe, enrolled, threshold=0.75)
    assert name == "Alice"
    assert score >= 0.75


def test_match_voiceprint_unknown_below_threshold():
    alice = l2_normalize(np.array([1.0, 0.0, 0.0]))
    probe = l2_normalize(np.array([0.0, 1.0, 0.0]))
    name, score = match_voiceprint(probe, {"Alice": alice}, threshold=0.75)
    assert name == "Unknown"
    assert score < 0.75


def test_average_embeddings():
    a = l2_normalize(np.array([1.0, 0.0]))
    b = l2_normalize(np.array([0.0, 1.0]))
    mean = average_embeddings([a, b])
    assert mean.shape == (2,)
    assert np.linalg.norm(mean) == pytest.approx(1.0, rel=1e-5)
