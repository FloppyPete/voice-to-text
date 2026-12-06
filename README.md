# voice_to_text

Local, privacy-first hotkey dictation for Linux. Press a shortcut, speak, press it again, and the transcript is typed into whatever window has focus. Transcription uses [faster-whisper](https://github.com/SYSTRAN/faster-whisper), either loaded in the app (CPU or NVIDIA GPU) or served by a [Wyoming](https://github.com/OHF-Voice/wyoming) Whisper server. Nothing is sent to a cloud service.

## Features

- **Hotkey dictation.** A small CLI (`scripts/whisper_trigger_once.py --toggle`) sends a TOGGLE message to the running service over a Unix socket. Bind it to any keyboard shortcut in your desktop environment. First press starts recording, second press stops, transcribes and types the text.
- **Local web UI** at `http://127.0.0.1:8765/` (localhost only, no CDN, no telemetry): live state, mic level meter, transcript list and voice enrollment.
- **System tray icon** (optional, via `pystray`). A tray failure never stops dictation.
- **Two transcription backends:** `local` (faster-whisper inside the app) or `wyoming` (a shared server, so the app loads no model and uses no GPU memory).
- **Typing injection** on X11 (`xdotool`, clipboard fallback) and Wayland (`ydotool`, `wl-copy` + paste fallbacks).
- **Speaker identification** (optional): local ECAPA voiceprints via SpeechBrain on CPU. Enrollment data stays on your machine.
- **Wake word** (optional, off by default): local openWakeWord on CPU.
- **Side mouse buttons** as a toggle trigger (optional, X11 `xinput` or Wayland `evdev`).
- **Automatic CPU fallback** if CUDA fails to load or run.

## Platform support

| Platform | Status |
|----------|--------|
| Linux, X11 | Supported (tested on Ubuntu 24.04 + GNOME) |
| Linux, Wayland | Supported (GNOME; needs `ydotool` and `wl-clipboard`, see below) |
| Windows | **Not supported in this release.** The typing, tray and trigger code paths are Linux-specific. The Wyoming client and the unit tests are plain Python, but nothing has been tested on Windows. |

## Requirements

- Linux with Python 3.12+
- A microphone
- Optional: an NVIDIA GPU with CUDA (the pinned PyTorch wheels in `requirements.txt` use the cu128 index). Without one, set `model.device: cpu` and `model.compute_type: int8` in `config.yaml`.
- System packages: `xdotool` (X11 typing) and `portaudio19-dev` (to build PyAudio)

## Setup (Linux)

```bash
sudo apt install xdotool portaudio19-dev

git clone <this repository> voice_to_text
cd voice_to_text
python3.12 -m venv venv
source venv/bin/activate
pip install -r requirements.txt
```

Edit `config.yaml` to taste, then start the service:

```bash
./scripts/launch_whisper_service.sh      # starts the service; open http://127.0.0.1:8765/
```

Running the launcher again while the service is up just opens the web UI. The launcher uses the project venv, points `LD_LIBRARY_PATH` at the pip-shipped cuBLAS/cuDNN, and sets `HF_HUB_OFFLINE=1`. The first run needs the Whisper model to be in your Hugging Face cache. To download it, run the app once with `HF_HUB_OFFLINE=0 venv/bin/python whisper_service.py`.

### Bind the hotkey

The command to bind is:

```bash
/absolute/path/to/voice_to_text/venv/bin/python /absolute/path/to/voice_to_text/scripts/whisper_trigger_once.py --toggle
```

On GNOME: Settings -> Keyboard -> Keyboard Shortcuts -> Custom Shortcuts, add a shortcut with that command and a key such as `F9`. You can also do it from a shell:

```bash
SCHEMA="org.gnome.settings-daemon.plugins.media-keys"
CUSTOM="/org/gnome/settings-daemon/plugins/media-keys/custom-keybindings/custom0/"
ROOT="/absolute/path/to/voice_to_text"

gsettings set "$SCHEMA" custom-keybindings "['$CUSTOM']"
gsettings set "$SCHEMA.custom-keybinding:$CUSTOM" name 'Whisper Toggle'
gsettings set "$SCHEMA.custom-keybinding:$CUSTOM" command "$ROOT/venv/bin/python $ROOT/scripts/whisper_trigger_once.py --toggle"
gsettings set "$SCHEMA.custom-keybinding:$CUSTOM" binding 'F9'
```

Other desktops (KDE, Xfce, i3, ...) work the same way: bind that command to a key. Recording stops by itself after `audio.phrase_time_limit` seconds (override with `ipc.toggle_max_seconds`) if you forget the second press.

### Wayland

The session type is detected from `XDG_SESSION_TYPE` / `WAYLAND_DISPLAY` (override with `WHISPER_SESSION_TYPE=x11|wayland`).

```bash
sudo apt install ydotool wl-clipboard
# ydotool 1.x needs ydotoold running; access to /dev/uinput must be allowed for your user.
```

Typing tries `ydotool type`, then (outside GNOME) `wtype`, then `wl-copy` + a pasted Ctrl+V, and finally leaves the text on the clipboard with a log warning. The "voice prefix by active window title" feature needs X11 and is skipped on Wayland.

### Desktop launcher (optional)

Copy `whisper-transcriber.desktop` to `~/.local/share/applications/` and replace `/path/to/voice_to_text` in `Exec=` and `Icon=` with your clone path.

### Side mouse buttons (optional)

`./scripts/mouse_buttons_trigger.sh` maps mouse buttons 8/9 to the toggle (`xinput` on X11, `scripts/mouse_buttons_evdev.py` on Wayland; force the latter with `MOUSE_TRIGGER_BACKEND=evdev`). It needs read access to your mouse's `/dev/input/event*` device.

## Configuration

All settings live in `config.yaml`. Anything you leave out falls back to built-in defaults (`utils/config_loader.py`).

### Local Whisper (default)

```yaml
transcription:
  backend: "local"
model:
  name: "large-v3-turbo"     # or tiny.en / base.en / small.en for less memory
  device: "auto"             # auto | cuda | cpu
  device_index: 0            # which GPU
  compute_type: "int8_float16"   # use "int8" on CPU
  device_fallback: cpu
```

### Wyoming server

Instead of loading a model, the app can send its audio to a Wyoming Whisper server (for example [wyoming-faster-whisper](https://github.com/rhasspy/wyoming-faster-whisper)) running on this machine or elsewhere on your network. Several clients then share one loaded model.

```yaml
transcription:
  backend: "wyoming"
  wyoming_uri: "tcp://localhost:10300"   # tcp://<host>:<port>
  wyoming_timeout_seconds: 30
  fallback_to_local: false               # true = load the local model if the server is down
```

`config.wyoming.example.yaml` has the same block with comments. The Wyoming protocol has no authentication; only expose the server on a network you trust. If the server is down and `fallback_to_local` is false, dictation returns nothing.

### Other settings

| Section | What it controls |
|---------|------------------|
| `audio` | sample rate, silence detection, phrase time limit |
| `ipc` | Unix socket path (`/tmp/whisperclone.sock`), cooldown between triggers |
| `typing` | keystroke timing (`xdotool` / `ydotool`) |
| `web` | web UI host and port (default `127.0.0.1:8765`) |
| `tray` | tray icon and notifications |
| `logging` | log file under `logs/` (git-ignored) |
| `agent_window` | optional: prefix typed text when the active window title contains a given string |
| `speaker` | voice identification threshold and model path |
| `wake_word` | optional wake word |

## Speaker identification (optional)

1. Download the ECAPA speaker model once while online: `venv/bin/python scripts/download_speaker_model.py` (files go to `models/spkrec-ecapa-voxceleb/`, git-ignored).
2. Start the service, open the web UI and use **Enroll voice** to record a reading script. Voiceprints are stored under `~/.local/share/whisper-transcriber/voiceprints/` (never inside the repo). Edit `utils/enrollment_scripts.py` to change the reading passages.
3. Each transcript then shows `Speaker: Name (score)` or `Unknown`. Tune `speaker.similarity_threshold` in `config.yaml`.

## Wake word (optional)

Off by default (`wake_word.enabled: false`). It uses [openWakeWord](https://github.com/dscripka/openWakeWord) (Apache 2.0) on CPU with the stock `hey_mycroft` model, so the phrase is fixed by that model. One-time setup while online:

```bash
pip install openwakeword==0.6.0 --no-deps scikit-learn onnxruntime
venv/bin/python scripts/download_wakeword_model.py
```

## Tests

Unit tests need no GPU, microphone or display; every model load is mocked.

```bash
CUDA_VISIBLE_DEVICES= venv/bin/python -m pytest tests -q
```

## Troubleshooting

- **No text typed:** check `xdotool` (X11) or `ydotool`/`wl-copy` (Wayland) is installed; look in `logs/` for the typing method that was tried.
- **Toggle does nothing:** make sure the service is running and the shortcut uses absolute paths; the socket path is `ipc.socket_path`.
- **CUDA errors:** `python -c "import torch; print(torch.cuda.is_available())"`; or set `model.device: cpu`.
- **Wyoming errors:** check `wyoming_uri` and that the server port is reachable from this machine.

## Project layout

```
whisper_transcriber.py      core transcription engine
always_on.py                dictation core: tray, IPC, toggle, typing, speaker ID
whisper_service.py          service entry point (web UI + tray + IPC)
whisper-transcriber.desktop launcher template
web/                        local web UI (static)
scripts/                    launcher, trigger CLI, mouse-button helpers, model downloaders
utils/                      config, Wyoming client, typing, voiceprints, web server, ...
tests/                      offline unit tests
config.yaml                 settings
config.wyoming.example.yaml Wyoming server example
```

## Privacy

Audio is processed locally (or by the Wyoming server you choose). The web UI listens on localhost only. Voiceprints and logs stay on your machine and are git-ignored.

## License

MIT. See [LICENSE](LICENSE). Whisper models are by OpenAI; faster-whisper is by SYSTRAN.
