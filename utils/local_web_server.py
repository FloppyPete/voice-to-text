"""127.0.0.1-only HTTP server for live dictation UI and internal event stream (stdlib only)."""

from __future__ import annotations

import json
import logging
import os
import queue
import threading
import time
import urllib.parse
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any, Callable, Optional, TYPE_CHECKING

from utils.enrollment_scripts import ENROLLMENT_SCRIPTS
from utils.event_hub import EventHub

if TYPE_CHECKING:
    from always_on import WhisperTrayApp

logger = logging.getLogger(__name__)

WEB_ROOT = Path(__file__).resolve().parent.parent / "web"


def _localhost_client(handler: BaseHTTPRequestHandler) -> bool:
    host = handler.client_address[0]
    return host in ("127.0.0.1", "::1")


class LocalWebServer:
    def __init__(
        self,
        tray_app: "WhisperTrayApp",
        event_hub: EventHub,
        host: str = "127.0.0.1",
        port: int = 8765,
        enrollment_controller=None,
    ) -> None:
        self.tray_app = tray_app
        self.event_hub = event_hub
        self.host = host
        self.port = int(port)
        self.enrollment_controller = enrollment_controller
        self._httpd: Optional[ThreadingHTTPServer] = None
        self._thread: Optional[threading.Thread] = None

    def start(self) -> None:
        if self._thread and self._thread.is_alive():
            return
        server_ref = self

        class Handler(BaseHTTPRequestHandler):
            def log_message(self, fmt, *args):
                logger.debug("web %s", fmt % args)

            def _reject(self):
                self.send_error(HTTPStatus.FORBIDDEN, "localhost only")

            def _json(self, code: int, obj: Any):
                body = json.dumps(obj).encode("utf-8")
                self.send_response(code)
                self.send_header("Content-Type", "application/json; charset=utf-8")
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)

            def _read_json_body(self) -> dict:
                length = int(self.headers.get("Content-Length", 0))
                if length <= 0:
                    return {}
                raw = self.rfile.read(length)
                return json.loads(raw.decode("utf-8"))

            def do_GET(self):
                if not _localhost_client(self):
                    return self._reject()
                path = urllib.parse.urlparse(self.path).path
                app = server_ref.tray_app
                hub = server_ref.event_hub

                if path == "/" or path == "/index.html":
                    index = WEB_ROOT / "index.html"
                    if not index.is_file():
                        return self.send_error(HTTPStatus.NOT_FOUND)
                    data = index.read_bytes()
                    self.send_response(HTTPStatus.OK)
                    self.send_header("Content-Type", "text/html; charset=utf-8")
                    self.send_header("Content-Length", str(len(data)))
                    self.end_headers()
                    self.wfile.write(data)
                    return

                if path == "/api/status":
                    return self._json(HTTPStatus.OK, app.web_status_snapshot())

                if path == "/api/transcripts":
                    items = []
                    for entry in app.transcript_history.list_newest_first():
                        items.append(
                            {
                                "text": entry.text,
                                "created_at": entry.created_at,
                                "speaker": entry.speaker,
                                "score": entry.speaker_similarity,
                            }
                        )
                    return self._json(HTTPStatus.OK, {"transcripts": items})

                if path == "/api/events":
                    self.send_response(HTTPStatus.OK)
                    self.send_header("Content-Type", "text/event-stream; charset=utf-8")
                    self.send_header("Cache-Control", "no-cache")
                    self.send_header("Connection", "keep-alive")
                    self.end_headers()
                    for line in hub.recent_json_lines(50):
                        self.wfile.write(f"data: {line}\n\n".encode("utf-8"))
                        self.wfile.flush()
                    sub = hub.subscribe()
                    try:
                        while True:
                            try:
                                line = sub.get(timeout=15.0)
                            except queue.Empty:
                                self.wfile.write(b": ping\n\n")
                                self.wfile.flush()
                                continue
                            self.wfile.write(f"data: {line}\n\n".encode("utf-8"))
                            self.wfile.flush()
                    except (BrokenPipeError, ConnectionResetError):
                        pass
                    finally:
                        hub.unsubscribe(sub)
                    return

                if path == "/api/voiceprints":
                    store = app.speaker_identifier.store
                    vps = [
                        {
                            "name": m.name,
                            "slug": m.slug,
                            "script_id": m.script_id,
                            "sample_count": m.sample_count,
                        }
                        for m in store.list_enrolled()
                    ]
                    return self._json(HTTPStatus.OK, {"voiceprints": vps})

                if path == "/api/enrollment/scripts":
                    scripts = {
                        sid: {"label": label, "text": text}
                        for sid, (label, text) in ENROLLMENT_SCRIPTS.items()
                    }
                    return self._json(HTTPStatus.OK, {"scripts": scripts})

                self.send_error(HTTPStatus.NOT_FOUND)

            def do_POST(self):
                if not _localhost_client(self):
                    return self._reject()
                path = urllib.parse.urlparse(self.path).path
                app = server_ref.tray_app
                ctrl = server_ref.enrollment_controller

                if path == "/api/enrollment/start":
                    if ctrl is None:
                        return self._json(HTTPStatus.SERVICE_UNAVAILABLE, {"ok": False, "error": "no enrollment"})
                    ok, msg = ctrl.start_recording()
                    return self._json(
                        HTTPStatus.OK if ok else HTTPStatus.CONFLICT,
                        {"ok": ok, "error": None if ok else msg},
                    )

                if path == "/api/wakeword":
                    ww = getattr(app, "wakeword_controller", None)
                    if ww is None:
                        return self._json(
                            HTTPStatus.SERVICE_UNAVAILABLE,
                            {"ok": False, "error": "wake word not configured"},
                        )
                    try:
                        body = self._read_json_body()
                    except json.JSONDecodeError:
                        return self._json(HTTPStatus.BAD_REQUEST, {"ok": False, "error": "invalid json"})
                    if "enabled" not in body:
                        return self._json(
                            HTTPStatus.BAD_REQUEST,
                            {"ok": False, "error": "enabled (boolean) required"},
                        )
                    ok, msg = ww.set_runtime_enabled(bool(body.get("enabled")))
                    return self._json(
                        HTTPStatus.OK if ok else HTTPStatus.CONFLICT,
                        {"ok": ok, "error": None if ok else msg, **ww.status_snapshot()},
                    )

                if path == "/api/enrollment/stop":
                    if ctrl is None:
                        return self._json(HTTPStatus.SERVICE_UNAVAILABLE, {"ok": False, "error": "no enrollment"})
                    try:
                        body = self._read_json_body()
                    except json.JSONDecodeError:
                        return self._json(HTTPStatus.BAD_REQUEST, {"ok": False, "error": "invalid json"})
                    name = str(body.get("name", "")).strip()
                    script_id = str(body.get("script_id", "default"))
                    if not name:
                        return self._json(HTTPStatus.BAD_REQUEST, {"ok": False, "error": "name required"})
                    ok, msg = ctrl.stop_and_save(name, script_id)
                    return self._json(
                        HTTPStatus.OK if ok else HTTPStatus.BAD_REQUEST,
                        {"ok": ok, "error": None if ok else msg},
                    )

                self.send_error(HTTPStatus.NOT_FOUND)

            def do_DELETE(self):
                if not _localhost_client(self):
                    return self._reject()
                path = urllib.parse.urlparse(self.path).path
                app = server_ref.tray_app

                if path == "/api/transcripts":
                    app.transcript_history.clear()
                    app.transcript_ui_queue.drain()
                    return self._json(HTTPStatus.OK, {"ok": True})

                if path.startswith("/api/voiceprints/"):
                    slug = path.split("/api/voiceprints/", 1)[1].strip("/")
                    if not slug:
                        return self._json(HTTPStatus.BAD_REQUEST, {"ok": False})
                    removed = app.speaker_identifier.store.delete_voiceprint(slug)
                    if removed:
                        app.speaker_identifier.invalidate_voiceprint_cache()
                    return self._json(HTTPStatus.OK, {"ok": removed})

                self.send_error(HTTPStatus.NOT_FOUND)

        self._httpd = ThreadingHTTPServer((self.host, self.port), Handler)
        self._thread = threading.Thread(
            target=self._httpd.serve_forever,
            name="local-web-ui",
            daemon=True,
        )
        self._thread.start()
        logger.info("Local web UI at http://%s:%s/", self.host, self.port)

    def stop(self) -> None:
        if self._httpd:
            self._httpd.shutdown()
            self._httpd.server_close()
            self._httpd = None
        if self._thread:
            self._thread.join(timeout=2.0)
            self._thread = None
