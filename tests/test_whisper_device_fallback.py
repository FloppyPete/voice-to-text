"""Whisper CUDA→CPU fallback, compute_type validation, and status fields (mocked, no GPU)."""

import json
import logging
import urllib.request
from unittest.mock import MagicMock, patch

import pytest
import yaml

from utils.event_hub import EventHub
from utils.local_web_server import LocalWebServer
from utils.whisper_model_config import (
    normalize_compute_type,
    resolve_device_fallback_mode,
)


class TestWhisperModelConfig:
    def test_normalize_int8_float16_on_cuda(self):
        log = logging.getLogger("test")
        assert normalize_compute_type("int8_float16", "cuda", log) == "int8_float16"

    def test_normalize_int8_float16_on_cpu_becomes_int8(self):
        log = logging.getLogger("test")
        assert normalize_compute_type("int8_float16", "cpu", log) == "int8"

    def test_device_fallback_from_model_key(self):
        cfg = {"model": {"device_fallback": "none"}, "performance": {"cpu_fallback": True}}
        assert resolve_device_fallback_mode(cfg) == "none"

    def test_device_fallback_legacy_performance_flag(self):
        cfg = {"model": {}, "performance": {"cpu_fallback": False}}
        assert resolve_device_fallback_mode(cfg) == "none"


def _write_config(tmp_path, **model_overrides):
    config = {
        "model": {
            "name": "tiny",
            "device": "cuda",
            "device_index": 1,
            "compute_type": "int8_float16",
            "device_fallback": "cpu",
            "language": "en",
            "beam_size": 5,
            "preload": False,
            **model_overrides,
        },
        "audio": {
            "sample_rate": 16000,
            "energy_threshold": 300,
            "silence_duration": 0.8,
            "dynamic_silence": False,
            "timeout": 10,
            "phrase_time_limit": 30,
            "calibration_duration": 2,
        },
        "performance": {"max_retries": 2},
        "logging": {"enabled": False},
        "hotkey": {"combination": "ctrl+alt"},
        "typing": {"interval": 0.01},
        "advanced": {"vad_filter": True},
    }
    path = tmp_path / "cfg.yaml"
    path.write_text(yaml.dump(config), encoding="utf-8")
    return str(path)


@patch("whisper_transcriber.WhisperModel")
def test_cuda_load_failure_falls_back_to_cpu_int8(mock_whisper_model, tmp_path):
    mock_whisper_model.side_effect = [RuntimeError("CUDA error: out of memory"), MagicMock()]
    cfg = _write_config(tmp_path)

    from whisper_transcriber import WhisperTranscriber

    t = WhisperTranscriber(config_path=cfg, preload=False)
    t.device = "cuda"
    t.compute_type = "int8_float16"
    t._load_model()

    assert t.device == "cpu"
    assert t.compute_type == "int8"
    assert t._device_fallback_active is True
    assert t.model is not None
    assert mock_whisper_model.call_count == 2
    assert mock_whisper_model.call_args_list[1].kwargs["compute_type"] == "int8"


@patch("whisper_transcriber.WhisperModel")
def test_cuda_load_failure_raises_when_fallback_disabled(mock_whisper_model, tmp_path):
    mock_whisper_model.side_effect = RuntimeError("CUDA init failed")
    cfg = _write_config(tmp_path, device_fallback="none")

    from whisper_transcriber import WhisperTranscriber

    t = WhisperTranscriber(config_path=cfg, preload=False)
    t.device = "cuda"
    with pytest.raises(RuntimeError):
        t._load_model()


@patch("whisper_transcriber.WhisperModel")
def test_runtime_model_info_and_badge(mock_whisper_model, tmp_path):
    mock_whisper_model.return_value = MagicMock()
    cfg = _write_config(tmp_path)

    from whisper_transcriber import WhisperTranscriber

    t = WhisperTranscriber(config_path=cfg, preload=False)
    t.device = "cuda"
    t.compute_type = "int8_float16"
    t.device_index = 1
    info = t.runtime_model_info()
    assert info["device"] == "cuda"
    assert info["compute_type"] == "int8_float16"
    assert info["device_badge"] == "GPU 1 · int8_float16"

    t._device_fallback_active = True
    t.device = "cpu"
    t.compute_type = "int8"
    info = t.runtime_model_info()
    assert info["device_fallback_active"] is True
    assert "CPU fallback" in info["device_badge"]


def test_status_endpoint_includes_device_fields():
    class Tray:
        def web_status_snapshot(self):
            return {
                "state": "Idle",
                "recording_timer": "0:00",
                "mic_level": 0.1,
                "device": "cuda",
                "compute_type": "int8_float16",
                "device_index": 1,
                "device_fallback_active": False,
                "device_badge": "GPU 1 · int8_float16",
                "model_loaded": True,
                "model_load_error": None,
            }

    hub = EventHub()
    server = LocalWebServer(Tray(), hub, host="127.0.0.1", port=18767)
    server.start()
    try:
        with urllib.request.urlopen("http://127.0.0.1:18767/api/status", timeout=2) as resp:
            data = json.loads(resp.read().decode())
        assert data["device"] == "cuda"
        assert data["compute_type"] == "int8_float16"
        assert data["device_badge"] == "GPU 1 · int8_float16"
    finally:
        server.stop()
