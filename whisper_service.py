#!/usr/bin/env python3
"""
Headless dictation service: tray + F9 IPC + local web UI (no Tk window).
"""

from __future__ import annotations

import logging

from utils.app_bootstrap import create_dictation_stack, open_local_web_ui, run_headless_main_loop

logger = logging.getLogger(__name__)


def main() -> None:
    from always_on import WhisperTrayApp

    def factory(event_hub):
        return WhisperTrayApp(
            event_hub=event_hub,
            show_window_callback=lambda: open_local_web_ui(),
        )

    tray, _hub, web, guard, _enroll = create_dictation_stack(
        factory,
        on_raise=lambda: open_local_web_ui(),
    )
    tray._web_server = web
    tray._instance_guard = guard

    logger.info("Headless dictation service running (F9 toggle + http://127.0.0.1/)")
    try:
        run_headless_main_loop(tray)
    finally:
        if not tray._shutting_down:
            tray.shutdown()


if __name__ == "__main__":
    main()
