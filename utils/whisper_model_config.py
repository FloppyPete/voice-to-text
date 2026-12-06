"""Whisper device/compute_type validation and CPU fallback helpers."""

from __future__ import annotations

import logging
from typing import Literal, Optional

CUDA_COMPUTE_TYPES = frozenset({"int8", "int8_float16", "float16", "float32"})
CPU_COMPUTE_TYPES = frozenset({"int8", "float32"})

DeviceFallbackMode = Literal["cpu", "none"]


def resolve_device_fallback_mode(config: dict) -> DeviceFallbackMode:
    model_cfg = config.get("model") or {}
    raw = model_cfg.get("device_fallback")
    if raw is not None:
        mode = str(raw).strip().lower()
        if mode in ("cpu", "none"):
            return mode  # type: ignore[return-value]
        logging.getLogger(__name__).warning(
            "Invalid model.device_fallback=%r; expected cpu or none", raw
        )
        return "cpu"
    perf = config.get("performance") or {}
    if perf.get("cpu_fallback", True):
        return "cpu"
    return "none"


def normalize_compute_type(
    compute_type: str,
    device: str,
    logger: Optional[logging.Logger] = None,
) -> str:
    """Return a compute_type valid for the target device; log if adjusted."""
    log = logger or logging.getLogger(__name__)
    ct = (compute_type or "int8").strip().lower()
    allowed = CUDA_COMPUTE_TYPES if device == "cuda" else CPU_COMPUTE_TYPES
    if ct in allowed:
        return ct
    fallback = "int8" if device == "cpu" else "int8"
    log.warning(
        "compute_type %r is not supported on %s (allowed: %s); using %s",
        compute_type,
        device,
        ", ".join(sorted(allowed)),
        fallback,
    )
    return fallback


def is_cuda_load_failure(exc: BaseException, device: str) -> bool:
    if device != "cuda":
        return False
    if isinstance(exc, RuntimeError):
        return True
    msg = str(exc).lower()
    return "cuda" in msg or "cudnn" in msg or "cublas" in msg or "out of memory" in msg
