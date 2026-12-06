"""Ensure the supported service entry path does not load tkinter."""

import importlib
import sys


def test_whisper_service_import_does_not_load_tkinter():
    for name in ("whisper_service", "utils.app_bootstrap", "always_on"):
        sys.modules.pop(name, None)
    sys.modules.pop("tkinter", None)

    importlib.import_module("whisper_service")

    assert "tkinter" not in sys.modules
