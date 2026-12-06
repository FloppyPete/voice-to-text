#!/bin/bash
# Headless dictation service + local web UI (no Tk window)

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_ROOT="$(dirname "$SCRIPT_DIR")"
VENV_PYTHON="$PROJECT_ROOT/venv/bin/python"
SERVICE_SCRIPT="$PROJECT_ROOT/whisper_service.py"

if [ ! -f "$VENV_PYTHON" ]; then
    echo "Error: Virtual environment not found at $VENV_PYTHON"
    exit 1
fi

cd "$PROJECT_ROOT" || exit 1

# Single instance: if the service is already running, just open its web UI.
if pgrep -u "$USER" -f "$SERVICE_SCRIPT" >/dev/null; then
    xdg-open http://127.0.0.1:8765/ >/dev/null 2>&1 &
    exit 0
fi
exec 9>"${XDG_RUNTIME_DIR:-/tmp}/whisper_service.lock"
flock -n 9 || exit 0

SP="$("$VENV_PYTHON" -c 'import site;print(site.getsitepackages()[0])')"
export LD_LIBRARY_PATH="$SP/nvidia/cublas/lib:$SP/nvidia/cudnn/lib${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
export HF_HUB_OFFLINE=1

exec "$VENV_PYTHON" "$SERVICE_SCRIPT"
