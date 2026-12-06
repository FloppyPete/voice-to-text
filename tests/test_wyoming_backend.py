"""Wyoming STT backend: client protocol + WhisperTranscriber routing (mock server)."""

import asyncio
import socket
import threading
from unittest.mock import patch

import numpy as np
import pytest
import yaml

from wyoming.asr import Transcribe, Transcript
from wyoming.audio import AudioChunk, AudioStart, AudioStop
from wyoming.event import async_read_event, async_write_event
from wyoming.info import AsrModel, AsrProgram, Attribution, Describe, Info

from utils import wyoming_stt
from utils.wyoming_stt import WyomingSttError, parse_tcp_uri


class MockWyomingServer:
    """Tiny Wyoming ASR server on 127.0.0.1 that records what it receives."""

    def __init__(self, reply_text="hello from wyoming", error=False):
        self.reply_text = reply_text
        self.error = error
        self.received = []
        self.audio = bytearray()
        self.port = None
        self._loop = asyncio.new_event_loop()
        self._ready = threading.Event()
        self._thread = threading.Thread(target=self._run, daemon=True)

    async def _handle(self, reader, writer):
        while True:
            event = await async_read_event(reader)
            if event is None:
                break
            self.received.append(event.type)
            if Describe.is_type(event.type):
                info = Info(
                    asr=[
                        AsrProgram(
                            name="mock",
                            description="mock",
                            attribution=Attribution(name="t", url="http://x"),
                            installed=True,
                            version="1",
                            models=[
                                AsrModel(
                                    name="mock-model",
                                    description="m",
                                    attribution=Attribution(name="t", url="http://x"),
                                    installed=True,
                                    languages=["en"],
                                    version="1",
                                )
                            ],
                        )
                    ]
                )
                await async_write_event(info.event(), writer)
            elif AudioChunk.is_type(event.type):
                self.audio.extend(AudioChunk.from_event(event).audio)
            elif AudioStop.is_type(event.type):
                if self.error:
                    from wyoming.error import Error

                    await async_write_event(Error(text="boom").event(), writer)
                else:
                    await async_write_event(Transcript(text=self.reply_text).event(), writer)
                break
        writer.close()

    def _run(self):
        asyncio.set_event_loop(self._loop)
        server = self._loop.run_until_complete(
            asyncio.start_server(self._handle, "127.0.0.1", 0)
        )
        self.port = server.sockets[0].getsockname()[1]
        self._ready.set()
        self._loop.run_forever()

    def __enter__(self):
        self._thread.start()
        self._ready.wait(5)
        return self

    def __exit__(self, *exc):
        self._loop.call_soon_threadsafe(self._loop.stop)
        self._thread.join(5)

    @property
    def uri(self):
        return f"tcp://127.0.0.1:{self.port}"


def _free_port():
    s = socket.socket()
    s.bind(("127.0.0.1", 0))
    port = s.getsockname()[1]
    s.close()
    return port


def _pcm(seconds=0.5, rate=16000):
    t = np.arange(int(seconds * rate)) / rate
    return (np.sin(2 * np.pi * 440 * t) * 8000).astype(np.int16).tobytes()


def _write_config(tmp_path, backend="wyoming", uri="tcp://127.0.0.1:1", fallback=False, preload=True):
    config = {
        "transcription": {
            "backend": backend,
            "wyoming_uri": uri,
            "wyoming_timeout_seconds": 3,
            "fallback_to_local": fallback,
        },
        "model": {"name": "tiny", "device": "cpu", "compute_type": "int8",
                  "device_fallback": "cpu", "language": "en", "beam_size": 5, "preload": preload},
        "audio": {"sample_rate": 16000, "energy_threshold": 300, "silence_duration": 0.8,
                  "dynamic_silence": False, "timeout": 10, "phrase_time_limit": 30,
                  "calibration_duration": 2},
        "performance": {"max_retries": 2},
        "logging": {"enabled": False},
        "advanced": {"vad_filter": True},
    }
    path = tmp_path / "cfg.yaml"
    path.write_text(yaml.dump(config), encoding="utf-8")
    return str(path)


# --- client -----------------------------------------------------------------

def test_parse_tcp_uri():
    assert parse_tcp_uri("tcp://localhost:10300") == ("localhost", 10300)
    with pytest.raises(ValueError):
        parse_tcp_uri("http://host:1")
    with pytest.raises(ValueError):
        parse_tcp_uri("tcp://host")


def test_transcribe_pcm_sends_protocol_in_order():
    pcm = _pcm()
    with MockWyomingServer("turn on the lamp") as srv:
        text = wyoming_stt.transcribe_pcm(srv.uri, pcm, rate=16000, language="en", timeout=5)
    assert text == "turn on the lamp"
    assert srv.received[0] == Transcribe(language="en").event().type
    assert srv.received[1] == AudioStart(rate=16000, width=2, channels=1).event().type
    assert srv.received[-1] == AudioStop().event().type
    assert bytes(srv.audio) == pcm


def test_transcribe_pcm_server_error_raises():
    with MockWyomingServer(error=True) as srv:
        with pytest.raises(WyomingSttError, match="boom"):
            wyoming_stt.transcribe_pcm(srv.uri, _pcm(0.1), timeout=5)


def test_transcribe_pcm_unreachable_raises():
    with pytest.raises(WyomingSttError):
        wyoming_stt.transcribe_pcm(f"tcp://127.0.0.1:{_free_port()}", _pcm(0.1), timeout=2)


def test_transcribe_pcm_works_inside_running_loop():
    with MockWyomingServer("inside loop") as srv:
        async def caller():
            return wyoming_stt.transcribe_pcm(srv.uri, _pcm(0.1), timeout=5)
        assert asyncio.run(caller()) == "inside loop"


def test_describe():
    with MockWyomingServer() as srv:
        info = wyoming_stt.describe(srv.uri)
    assert info.asr[0].models[0].name == "mock-model"


# --- WhisperTranscriber routing ----------------------------------------------

@patch("whisper_transcriber.WhisperModel")
def test_wyoming_backend_never_loads_local_model(mock_model, tmp_path):
    from whisper_transcriber import WhisperTranscriber

    with MockWyomingServer("dictated sentence") as srv:
        t = WhisperTranscriber(config_path=_write_config(tmp_path, uri=srv.uri), preload=True)
        t._load_model()  # must be a no-op
        assert t.transcribe_audio(_pcm()) == "dictated sentence"
    mock_model.assert_not_called()
    assert t.model is None
    info = t.runtime_model_info()
    assert info["backend"] == "wyoming"
    assert info["model_loaded"] is True
    assert info["device_badge"].startswith("Wyoming")


@patch("whisper_transcriber.WhisperModel")
def test_wyoming_backend_does_not_touch_cuda(mock_model, tmp_path):
    from whisper_transcriber import WhisperTranscriber

    with patch("whisper_transcriber.torch.cuda.is_available") as avail:
        cfg = _write_config(tmp_path)
        WhisperTranscriber(config_path=cfg, device="auto", preload=True)
    avail.assert_not_called()
    mock_model.assert_not_called()


@patch("whisper_transcriber.WhisperModel")
def test_wyoming_unreachable_no_fallback_returns_none(mock_model, tmp_path):
    from whisper_transcriber import WhisperTranscriber

    cfg = _write_config(tmp_path, uri=f"tcp://127.0.0.1:{_free_port()}", fallback=False)
    t = WhisperTranscriber(config_path=cfg)
    assert t.transcribe_audio(_pcm(0.1)) is None
    mock_model.assert_not_called()
    assert t.runtime_model_info()["model_load_error"]


@patch("whisper_transcriber.WhisperModel")
def test_wyoming_unreachable_with_fallback_uses_local(mock_model, tmp_path):
    from whisper_transcriber import WhisperTranscriber

    seg = type("Seg", (), {"text": " local text"})()
    mock_model.return_value.transcribe.return_value = ([seg], None)
    cfg = _write_config(tmp_path, uri=f"tcp://127.0.0.1:{_free_port()}", fallback=True)
    t = WhisperTranscriber(config_path=cfg)
    assert t.transcribe_audio(_pcm(0.1)) == "local text"
    mock_model.assert_called_once()
    assert t.runtime_model_info()["backend"] == "wyoming"
    assert t.device == "cpu"


@patch("whisper_transcriber.WhisperModel")
def test_local_backend_still_loads_model(mock_model, tmp_path):
    from whisper_transcriber import WhisperTranscriber

    t = WhisperTranscriber(config_path=_write_config(tmp_path, backend="local"), preload=True)
    mock_model.assert_called_once()
    assert t.runtime_model_info()["backend"] == "local"
