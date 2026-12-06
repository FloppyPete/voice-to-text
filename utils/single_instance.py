"""Single-instance guard via a dedicated Unix domain socket."""

from __future__ import annotations

import logging
import os
import socket
import threading
from typing import Callable, Optional

logger = logging.getLogger(__name__)

DEFAULT_INSTANCE_SOCKET = "/tmp/whisperclone.instance.sock"
RAISE_MESSAGE = "RAISE"


class SingleInstanceGuard:
    """
    Primary instance binds instance_socket and listens for RAISE.
    Secondary instances connect, send RAISE, and should exit.
    """

    def __init__(
        self,
        instance_socket: str = DEFAULT_INSTANCE_SOCKET,
        on_raise: Optional[Callable[[], None]] = None,
    ) -> None:
        self.instance_socket = instance_socket
        self._on_raise = on_raise
        self._server: Optional[socket.socket] = None
        self._thread: Optional[threading.Thread] = None
        self._stop = threading.Event()

    def try_acquire_primary(self) -> bool:
        """Return True if this process became the primary instance."""
        if self.notify_existing_to_raise():
            return False

        try:
            if os.path.exists(self.instance_socket):
                try:
                    os.unlink(self.instance_socket)
                except OSError:
                    pass
            server = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
            server.bind(self.instance_socket)
            try:
                os.chmod(self.instance_socket, 0o600)
            except OSError:
                pass
            server.listen(5)
        except OSError as exc:
            logger.warning("Could not bind instance socket %s: %s", self.instance_socket, exc)
            if self.notify_existing_to_raise():
                return False
            return True

        self._server = server
        self._stop.clear()
        self._thread = threading.Thread(target=self._listen_loop, name="instance-raise", daemon=True)
        self._thread.start()
        return True

    def notify_existing_to_raise(self) -> bool:
        """If another instance is listening, send RAISE and return True."""
        if not os.path.exists(self.instance_socket):
            return False
        try:
            with socket.socket(socket.AF_UNIX, socket.SOCK_STREAM) as client:
                client.settimeout(1.0)
                client.connect(self.instance_socket)
                client.sendall(f"{RAISE_MESSAGE}\n".encode("utf-8"))
            return True
        except OSError:
            return False

    def _listen_loop(self) -> None:
        assert self._server is not None
        while not self._stop.is_set():
            server = self._server
            if server is None:
                break
            try:
                server.settimeout(0.5)
                conn, _ = server.accept()
            except socket.timeout:
                continue
            except OSError:
                break
            with conn:
                try:
                    data = conn.recv(64).decode("utf-8", errors="ignore").strip().upper()
                except OSError:
                    continue
                if data == RAISE_MESSAGE and self._on_raise:
                    try:
                        self._on_raise()
                    except Exception as exc:
                        logger.debug("on_raise callback error: %s", exc)

    def close(self) -> None:
        self._stop.set()
        if self._server:
            try:
                self._server.close()
            except OSError:
                pass
            self._server = None
        if self._thread:
            self._thread.join(timeout=0.5)
            self._thread = None
        try:
            if os.path.exists(self.instance_socket):
                os.unlink(self.instance_socket)
        except OSError:
            pass
