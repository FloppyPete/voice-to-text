"""Tests for always_on text injection helpers (no display required)."""

from unittest.mock import patch, MagicMock

import pytest


class TestInjectTextViaXdotool:
    @patch("always_on.subprocess.run")
    def test_uses_argv_and_stdin_not_shell(self, mock_run):
        mock_run.return_value = MagicMock(stderr="")

        from always_on import inject_text_via_xdotool

        tricky = 'Say "hello" \\ world — café'
        inject_text_via_xdotool(tricky)

        mock_run.assert_called_once()
        _, kwargs = mock_run.call_args
        assert kwargs.get("shell") is False
        assert kwargs.get("input") == tricky
        assert kwargs.get("text") is True

        argv = mock_run.call_args[0][0]
        assert argv[0] == "xdotool"
        assert argv[1] == "type"
        assert "--file" in argv
        assert "-" in argv
        assert tricky not in argv

    @patch("always_on.subprocess.run")
    def test_passes_delay_and_timeout(self, mock_run):
        mock_run.return_value = MagicMock(stderr="")

        from always_on import inject_text_via_xdotool

        inject_text_via_xdotool("hi", delay_ms=25, timeout=5)

        argv = mock_run.call_args[0][0]
        assert "--delay" in argv
        delay_idx = argv.index("--delay")
        assert argv[delay_idx + 1] == "25"
        assert mock_run.call_args[1]["timeout"] == 5
