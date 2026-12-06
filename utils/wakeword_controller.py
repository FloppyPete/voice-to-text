"""Local openWakeWord listener (CPU, in-memory audio only)."""

from __future__ import annotations

import logging
import threading
import time
from pathlib import Path
from typing import Any, Callable, Optional, TYPE_CHECKING

from utils.config_loader import get_project_root, load_config

if TYPE_CHECKING:
    from always_on import WhisperTrayApp

logger = logging.getLogger(__name__)

FRAME_SAMPLES = 1280  # 80 ms @ 16 kHz
DEFAULT_MODEL_FILES = {
    "hey_mycroft": "hey_mycroft_v0.1.onnx",
}


def describe_wakeword_import_error(exc: BaseException) -> str:
    """Human-readable missing dependency for /api/status (not generic 'not installed')."""
    if isinstance(exc, ModuleNotFoundError):
        name = getattr(exc, "name", None)
        if name:
            return f"missing Python module: {name} (see README wake word install)"
    if isinstance(exc, ImportError):
        name = getattr(exc, "name", None)
        if name:
            return f"missing Python module: {name} (see README wake word install)"
    return f"wake word import failed: {exc}"


def resolve_wakeword_paths(config: dict) -> tuple[Path, Path, Path, Path]:
    ww = config.get("wake_word") or {}
    rel = str(ww.get("model_dir", "models/openwakeword"))
    model_dir = Path(rel)
    if not model_dir.is_absolute():
        model_dir = Path(get_project_root()) / model_dir
    model_key = str(ww.get("model", "hey_mycroft"))
    wakeword_file = DEFAULT_MODEL_FILES.get(model_key, f"{model_key}.onnx")
    if not wakeword_file.endswith(".onnx"):
        wakeword_file = f"{wakeword_file}.onnx"
    return (
        model_dir,
        model_dir / wakeword_file,
        model_dir / "melspectrogram.onnx",
        model_dir / "embedding_model.onnx",
    )


def load_openwakeword_model(
    wakeword_path: Path,
    melspec_path: Path,
    embedding_path: Path,
    inference_framework: str = "onnx",
):
    from openwakeword.model import Model

    return Model(
        wakeword_models=[str(wakeword_path)],
        inference_framework=inference_framework,
        melspec_model_path=str(melspec_path),
        embedding_model_path=str(embedding_path),
    )


class WakeWordController:
    def __init__(
        self,
        tray_app: "WhisperTrayApp",
        config: Optional[dict] = None,
        model_loader: Callable = load_openwakeword_model,
    ) -> None:
        self._tray = tray_app
        self._config = config or load_config()
        ww = self._config.get("wake_word") or {}
        self.phrase = str(ww.get("phrase", "hey mycroft"))
        self.threshold = float(ww.get("threshold", 0.5))
        self.cooldown_seconds = float(ww.get("cooldown_seconds", 3.0))
        self.post_detection_delay_ms = int(ww.get("post_detection_delay_ms", 400))
        self.inference_framework = str(ww.get("inference_framework", "onnx"))
        self._config_enabled = bool(ww.get("enabled", False))
        self._runtime_enabled = self._config_enabled
        self._model_loader = model_loader
        self._model = None
        self._score_key: Optional[str] = None
        self._load_error: Optional[str] = None
        self._thread: Optional[threading.Thread] = None
        self._stop = threading.Event()
        self._last_detection_at: Optional[float] = None
        self._last_detection_score: Optional[float] = None
        self._last_trigger_at = 0.0
        self._lock = threading.Lock()
        self._try_load_model()

    def _try_load_model(self) -> None:
        self._load_error = None
        self._model = None
        try:
            from openwakeword.model import Model  # noqa: F401
        except ImportError as exc:
            self._load_error = describe_wakeword_import_error(exc)
            logger.warning("Wake word disabled: %s", self._load_error)
            return
        try:
            _dir, wakeword_path, melspec_path, embedding_path = resolve_wakeword_paths(self._config)
            for p in (wakeword_path, melspec_path, embedding_path):
                if not p.is_file():
                    raise FileNotFoundError(f"missing model file: {p}")
            self._model = self._model_loader(
                wakeword_path, melspec_path, embedding_path, self.inference_framework
            )
            self._score_key = wakeword_path.stem
            logger.info("Wake word model loaded from %s", wakeword_path)
        except ImportError as exc:
            self._load_error = describe_wakeword_import_error(exc)
            logger.warning("Wake word disabled: %s", self._load_error)
        except Exception as exc:
            self._load_error = str(exc)
            logger.warning("Wake word model load failed: %s", exc)

    @property
    def model_ready(self) -> bool:
        return self._model is not None

    def set_runtime_enabled(self, enabled: bool) -> tuple[bool, str]:
        with self._lock:
            if enabled and not self.model_ready:
                return False, self._load_error or "wake word model not available"
            self._runtime_enabled = bool(enabled)
            if self._runtime_enabled:
                self.start_listener()
            else:
                self.stop_listener()
            return True, ""

    def start_if_configured(self) -> None:
        if self._runtime_enabled and self.model_ready:
            self.start_listener()

    def start_listener(self) -> None:
        if not self._runtime_enabled or not self.model_ready:
            return
        if self._thread and self._thread.is_alive():
            return
        self._stop.clear()
        self._thread = threading.Thread(target=self._listen_loop, name="wakeword-listener", daemon=True)
        self._thread.start()
        logger.info("Wake word listener started (phrase=%r)", self.phrase)

    def stop_listener(self) -> None:
        self._stop.set()
        if self._thread:
            self._thread.join(timeout=2.0)
            self._thread = None

    def shutdown(self) -> None:
        self.stop_listener()

    def status_snapshot(self) -> dict[str, Any]:
        return {
            "wake_word_enabled": self._runtime_enabled and self.model_ready,
            "wake_word_config_enabled": self._config_enabled,
            "wake_word_listening": bool(
                self._runtime_enabled and self.model_ready and self._thread and self._thread.is_alive()
            ),
            "wake_word_phrase": self.phrase,
            "wake_word_threshold": self.threshold,
            "wake_word_last_score": self._last_detection_score,
            "wake_word_last_detection_at": self._last_detection_at,
            "wake_word_error": self._load_error,
            "wake_word_model_ready": self.model_ready,
        }

    def _maybe_trigger_from_score(self, score: float) -> bool:
        if score < self.threshold:
            return False
        now = time.monotonic()
        if now - self._last_trigger_at < self.cooldown_seconds:
            return False
        if self._tray.is_busy_for_wakeword():
            return False
        self._last_detection_at = time.time()
        self._last_detection_score = score
        self._last_trigger_at = now
        return True

    def _listen_loop(self) -> None:
        import numpy as np

        import pyaudio

        pa = pyaudio.PyAudio()
        stream = None
        sample_rate = int(self._config.get("audio", {}).get("sample_rate", 16000))
        try:
            while not self._stop.is_set():
                if not self._runtime_enabled or not self.model_ready:
                    time.sleep(0.2)
                    continue
                if self._tray.is_busy_for_wakeword():
                    if stream is not None:
                        try:
                            if stream.is_active():
                                stream.stop_stream()
                            stream.close()
                        except Exception:
                            pass
                        stream = None
                    time.sleep(0.05)
                    continue
                if stream is None:
                    stream = pa.open(
                        format=pyaudio.paInt16,
                        channels=1,
                        rate=sample_rate,
                        input=True,
                        frames_per_buffer=FRAME_SAMPLES,
                    )
                try:
                    raw = stream.read(FRAME_SAMPLES, exception_on_overflow=False)
                except Exception as exc:
                    logger.debug("Wake word mic read error: %s", exc)
                    time.sleep(0.1)
                    continue
                frame = np.frombuffer(raw, dtype=np.int16)
                scores = self._model.predict(frame)
                score = float(scores.get(self._score_key or "", 0.0))
                if self._maybe_trigger_from_score(score):
                    if stream is not None:
                        try:
                            if stream.is_active():
                                stream.stop_stream()
                            stream.close()
                        except Exception:
                            pass
                        stream = None
                    delay = max(0, self.post_detection_delay_ms) / 1000.0
                    if delay:
                        time.sleep(delay)
                    self._tray.on_wakeword_detected(score)
        finally:
            if stream is not None:
                try:
                    stream.close()
                except Exception:
                    pass
            pa.terminate()
