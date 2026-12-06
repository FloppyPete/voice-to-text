"""Shared startup for the dictation service and local web UI."""

from __future__ import annotations

import logging
import sys
import threading
import webbrowser
from typing import Callable, Optional

from utils.config_loader import load_config
from utils.enrollment_controller import EnrollmentController
from utils.event_hub import EventHub, NullEventHub
from utils.local_web_server import LocalWebServer
from utils.single_instance import SingleInstanceGuard
from utils.wakeword_controller import WakeWordController

logger = logging.getLogger(__name__)


def _web_settings(config: dict) -> tuple[bool, str, int]:
    web = config.get("web") or {}
    enabled = bool(web.get("enabled", True))
    host = str(web.get("host", "127.0.0.1"))
    port = int(web.get("port", 8765))
    if host not in ("127.0.0.1", "::1"):
        logger.warning("Web host %s is not localhost; forcing 127.0.0.1", host)
        host = "127.0.0.1"
    return enabled, host, port


def create_dictation_stack(
    tray_app_factory: Callable,
    on_raise: Optional[Callable[[], None]] = None,
):
    """
    Returns (tray_app, event_hub, web_server, instance_guard, enrollment_controller).
    tray_app_factory(event_hub) -> WhisperTrayApp
    """
    config = load_config()
    enabled, host, port = _web_settings(config)
    hub: EventHub = EventHub() if enabled else NullEventHub()  # type: ignore

    guard = SingleInstanceGuard(on_raise=on_raise)
    if not guard.try_acquire_primary():
        sys.exit(0)

    tray = tray_app_factory(hub)

    enrollment = EnrollmentController(
        transcriber_getter=lambda: tray.transcriber,
        encoder=tray.speaker_identifier.encoder,
        store=tray.speaker_identifier.store,
        on_voiceprints_changed=tray.speaker_identifier.invalidate_voiceprint_cache,
        on_level=tray._emit_input_level,
    )
    tray.enrollment_controller = enrollment

    wakeword = WakeWordController(tray, config)
    tray.wakeword_controller = wakeword
    wakeword.start_if_configured()

    web: Optional[LocalWebServer] = None
    if enabled and isinstance(hub, EventHub):
        web = LocalWebServer(tray, hub, host=host, port=port, enrollment_controller=enrollment)
        web.start()

    return tray, hub, web, guard, enrollment


def open_local_web_ui(config: Optional[dict] = None) -> None:
    config = config or load_config()
    _, host, port = _web_settings(config)
    url = f"http://{host}:{port}/"
    try:
        webbrowser.open(url)
    except Exception as exc:
        logger.debug("Could not open browser: %s", exc)


def run_headless_main_loop(tray) -> None:
    """Block until tray shuts down (headless service entry)."""
    tray.start_background()
    try:
        while not tray._shutting_down:
            threading.Event().wait(timeout=1.0)
    except KeyboardInterrupt:
        tray.shutdown()
