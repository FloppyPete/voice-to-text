"""Wyoming STT client: send dictation audio to a running Wyoming Whisper server.

Lets the dictation app share the one faster-whisper model that wyoming-whisper
already has loaded, instead of
loading a second copy onto the GPU.

Protocol: Transcribe -> AudioStart -> AudioChunk* -> AudioStop, then read
events until a Transcript arrives.
"""

from __future__ import annotations

import asyncio
import threading
from typing import Optional, Tuple
from urllib.parse import urlparse

from wyoming.asr import Transcribe, Transcript
from wyoming.audio import AudioChunk, AudioStart, AudioStop
from wyoming.client import AsyncTcpClient
from wyoming.error import Error
from wyoming.info import Describe, Info

DEFAULT_URI = "tcp://localhost:10300"
CHUNK_BYTES = 2048  # ~64 ms of 16 kHz 16-bit mono


class WyomingSttError(RuntimeError):
    """Wyoming server unreachable, timed out, or returned an error."""


def parse_tcp_uri(uri: str) -> Tuple[str, int]:
    parsed = urlparse(uri or DEFAULT_URI)
    if parsed.scheme != "tcp" or not parsed.hostname or not parsed.port:
        raise ValueError(f"wyoming_uri must look like tcp://host:port, got {uri!r}")
    return parsed.hostname, parsed.port


def _run(coro, timeout: float):
    """Run a coroutine to completion from sync code (any thread)."""

    async def _with_timeout():
        return await asyncio.wait_for(coro, timeout=timeout)

    try:
        asyncio.get_running_loop()
    except RuntimeError:
        return asyncio.run(_with_timeout())

    # Called from inside a running loop: use a helper thread with its own loop.
    box: dict = {}

    def worker():
        try:
            box["result"] = asyncio.run(_with_timeout())
        except BaseException as exc:  # re-raised below
            box["error"] = exc

    t = threading.Thread(target=worker, daemon=True)
    t.start()
    t.join()
    if "error" in box:
        raise box["error"]
    return box.get("result")


async def _transcribe_async(
    host: str,
    port: int,
    pcm: bytes,
    rate: int,
    width: int,
    channels: int,
    language: Optional[str],
) -> str:
    async with AsyncTcpClient(host, port) as client:
        await client.write_event(Transcribe(language=language).event())
        await client.write_event(AudioStart(rate=rate, width=width, channels=channels).event())
        for i in range(0, len(pcm), CHUNK_BYTES):
            await client.write_event(
                AudioChunk(
                    rate=rate, width=width, channels=channels, audio=pcm[i : i + CHUNK_BYTES]
                ).event()
            )
        await client.write_event(AudioStop().event())
        while True:
            event = await client.read_event()
            if event is None:
                raise WyomingSttError("Wyoming server closed the connection without a transcript")
            if Transcript.is_type(event.type):
                return Transcript.from_event(event).text or ""
            if Error.is_type(event.type):
                err = Error.from_event(event)
                raise WyomingSttError(f"Wyoming server error: {err.text}")


def transcribe_pcm(
    uri: str,
    pcm: bytes,
    rate: int = 16000,
    width: int = 2,
    channels: int = 1,
    language: Optional[str] = None,
    timeout: float = 30.0,
) -> str:
    """Send raw PCM to a Wyoming ASR server and return the transcript text."""
    host, port = parse_tcp_uri(uri)
    try:
        return _run(
            _transcribe_async(host, port, pcm, rate, width, channels, language), timeout
        )
    except WyomingSttError:
        raise
    except asyncio.TimeoutError as exc:
        raise WyomingSttError(f"Wyoming STT at {uri} timed out after {timeout}s") from exc
    except OSError as exc:
        raise WyomingSttError(f"Cannot reach Wyoming STT at {uri}: {exc}") from exc


async def _describe_async(host: str, port: int) -> Info:
    async with AsyncTcpClient(host, port) as client:
        await client.write_event(Describe().event())
        while True:
            event = await client.read_event()
            if event is None:
                raise WyomingSttError("Wyoming server closed the connection without info")
            if Info.is_type(event.type):
                return Info.from_event(event)


def describe(uri: str, timeout: float = 5.0) -> Info:
    """Ask a Wyoming server what it offers (health check)."""
    host, port = parse_tcp_uri(uri)
    try:
        return _run(_describe_async(host, port), timeout)
    except WyomingSttError:
        raise
    except asyncio.TimeoutError as exc:
        raise WyomingSttError(f"Wyoming describe at {uri} timed out") from exc
    except OSError as exc:
        raise WyomingSttError(f"Cannot reach Wyoming STT at {uri}: {exc}") from exc
