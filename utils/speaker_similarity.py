"""Cosine similarity and threshold matching for speaker embeddings."""

from __future__ import annotations

from typing import Dict, List, Optional, Tuple

import numpy as np


def l2_normalize(vector: np.ndarray) -> np.ndarray:
    vec = np.asarray(vector, dtype=np.float64).reshape(-1)
    norm = np.linalg.norm(vec)
    if norm <= 0.0 or not np.isfinite(norm):
        return vec
    return vec / norm


def cosine_similarity(a: np.ndarray, b: np.ndarray) -> float:
    """Cosine similarity for L2-normalized or arbitrary vectors."""
    va = l2_normalize(a)
    vb = l2_normalize(b)
    return float(np.dot(va, vb))


def match_voiceprint(
    probe: np.ndarray,
    enrolled: Dict[str, np.ndarray],
    threshold: float,
) -> Tuple[str, float]:
    """
    Compare probe embedding to enrolled voiceprints.

    Returns (label, best_score) where label is the enrolled name if best_score >= threshold,
    otherwise \"Unknown\".
    """
    if not enrolled:
        return "Unknown", 0.0

    best_name = "Unknown"
    best_score = -1.0
    for name, embedding in enrolled.items():
        score = cosine_similarity(probe, embedding)
        if score > best_score:
            best_score = score
            best_name = name

    if best_score >= threshold:
        return best_name, best_score
    return "Unknown", best_score


def average_embeddings(embeddings: List[np.ndarray]) -> np.ndarray:
    """Mean of segment embeddings, L2-normalized."""
    if not embeddings:
        raise ValueError("no embeddings")
    stack = np.stack([l2_normalize(e) for e in embeddings], axis=0)
    return l2_normalize(stack.mean(axis=0))
