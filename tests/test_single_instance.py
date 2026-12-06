"""Tests for single-instance guard (no display)."""

import os
import socket
import tempfile
import threading
import time
from unittest.mock import MagicMock

from utils.single_instance import RAISE_MESSAGE, SingleInstanceGuard


class TestSingleInstanceGuard:
    def test_secondary_sends_raise(self, tmp_path):
        sock_path = str(tmp_path / "test.instance.sock")
        raised = threading.Event()

        primary = SingleInstanceGuard(sock_path, on_raise=lambda: raised.set())
        assert primary.try_acquire_primary() is True

        secondary = SingleInstanceGuard(sock_path)
        assert secondary.try_acquire_primary() is False
        assert raised.wait(timeout=2.0)

        primary.close()

    def test_primary_acquire_when_stale_file(self, tmp_path):
        sock_path = str(tmp_path / "stale.sock")
        open(sock_path, "w").close()
        guard = SingleInstanceGuard(sock_path)
        assert guard.try_acquire_primary() is True
        guard.close()
        assert not os.path.exists(sock_path)
