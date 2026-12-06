"""
Always-On Continuous Speech Transcription with System Tray
Background execution with hotkey support and tray control
"""

import os
# GPU selection is handled via config.yaml (model.device_index)

import logging
import socket
import struct
import subprocess
import sys
import threading
import time
from typing import Callable, Optional, Tuple

from PIL import Image, ImageDraw

from whisper_transcriber import WhisperTranscriber
from utils.config_loader import load_config
from utils.toggle_recording import ToggleAction, ToggleRecordingController, ToggleState
from utils.transcript_history import TranscriptHistory
from utils.transcript_ui_queue import TranscriptUiQueue, record_completed_transcript
from utils.live_view_state import live_status_label
from utils.speaker_identifier import SpeakerIdentifier
from utils.event_hub import NullEventHub

IS_LINUX = sys.platform.startswith("linux")
DEFAULT_IPC_SOCKET_PATH = "/tmp/whisperclone.sock"

from utils.session_env import is_wayland, session_type
from utils.text_injection import inject_text_wayland, wayland_capabilities
from utils.tray_backend import load_pystray

# pyautogui is only the X11 clipboard fallback; a failed import (e.g. no
# DISPLAY on Wayland) must not stop dictation.
try:
    import pyautogui

    # Configure pyautogui safety (clipboard fallback when xdotool fails)
    pyautogui.PAUSE = 0.05
    pyautogui.FAILSAFE = True
except Exception as _pyautogui_exc:  # pragma: no cover - depends on display
    pyautogui = None
    _PYAUTOGUI_IMPORT_ERROR = _pyautogui_exc
else:
    _PYAUTOGUI_IMPORT_ERROR = None

# Load configuration
config = load_config()

# Setup logging
if config['logging']['enabled']:
    # Ensure logs directory exists
    os.makedirs('logs', exist_ok=True)
    logging.basicConfig(
        level=logging.INFO,
        format='%(asctime)s - %(name)s - %(levelname)s - %(message)s',
        handlers=[
            logging.FileHandler('logs/always_on.log'),
            logging.StreamHandler()
        ]
    )
logger = logging.getLogger(__name__)

SESSION_TYPE = session_type()
# Tray backend: X11 keeps pystray's default (xorg); Wayland prefers
# AppIndicator, then xorg via XWayland, else no tray (see utils/tray_backend.py).
pystray, TRAY_BACKEND = load_pystray()
item = pystray.MenuItem if pystray is not None else None
logger.info("Session type: %s; tray backend: %s", SESSION_TYPE, TRAY_BACKEND)
if _PYAUTOGUI_IMPORT_ERROR is not None:
    logger.warning("pyautogui unavailable (%s); X11 clipboard fallback disabled", _PYAUTOGUI_IMPORT_ERROR)
if SESSION_TYPE == "wayland":
    logger.info("Wayland typing capabilities: %s", wayland_capabilities())


def _pyautogui_paste() -> None:
    if pyautogui is None:
        raise RuntimeError("pyautogui unavailable for Ctrl+V fallback")
    pyautogui.hotkey("ctrl", "v")


def inject_text_via_xdotool(text: str, delay_ms: int = 10, timeout: float = 10) -> None:
    """
    Type text into the focused X11 window using xdotool.

    Text is passed on stdin (--file -) with shell=False so quotes, backslashes,
    and Unicode are not interpreted by a shell.
    """
    result = subprocess.run(
        [
            "xdotool",
            "type",
            "--delay",
            str(delay_ms),
            "--clearmodifiers",
            "--file",
            "-",
        ],
        input=text,
        capture_output=True,
        timeout=timeout,
        check=True,
        text=True,
        shell=False,
    )
    if result.stderr:
        logger.warning("xdotool stderr: %s", result.stderr.strip())


def get_active_window_title() -> str:
    """Return the title of the active X11 window via xdotool, or empty string."""
    if is_wayland():
        # Wayland gives no portable active-window title; xdotool would only see
        # XWayland windows, so skip (voice prefix simply does not apply).
        return ""
    try:
        out = subprocess.check_output(
            ["xdotool", "getactivewindow", "getwindowname"],
            stderr=subprocess.DEVNULL,
        )
        return out.decode("utf-8", errors="ignore").strip()
    except Exception:
        logger.debug("Failed to get active window title via xdotool", exc_info=True)
        return ""


def maybe_apply_voice_prefix(text: str) -> str:
    """
    If the active window matches the configured agent GUI pattern,
    apply the configured voice prefix to the text.
    """
    agent_cfg = config.get("agent_window") or {}
    if not agent_cfg.get("enabled"):
        return text

    title_substring = agent_cfg.get("title_contains", "")
    if not title_substring:
        return text

    active_title = get_active_window_title()
    if not active_title:
        return text

    if title_substring.lower() not in active_title.lower():
        return text

    prefix = agent_cfg.get("voice_prefix", "")
    if not prefix:
        return text

    stripped = text.lstrip()
    if stripped.startswith(prefix):
        return text

    ensure_space = agent_cfg.get("ensure_space", True)
    if ensure_space and not prefix.endswith(" "):
        final_text = f"{prefix} {text}"
    else:
        final_text = f"{prefix}{text}"

    logger.debug(
        "Applied voice prefix '%s' for active window '%s': %r -> %r",
        prefix,
        active_title,
        text,
        final_text,
    )
    return final_text


class HotkeyBackend:
    """Abstract base for platform hotkey implementations."""

    def start(self) -> None:
        raise NotImplementedError

    def stop(self) -> None:
        raise NotImplementedError


class LinuxHotkeyBackend(HotkeyBackend):
    """Linux implementation that relies on desktop shortcuts + IPC."""

    def __init__(self, combination: str, socket_path: str):
        self.combination = combination
        self.socket_path = socket_path

    def start(self) -> None:
        logger.info(
            "Linux IPC hotkeys active on %s. Use whisper_trigger_once.py --toggle "
            "(start/stop) or whisper_trigger_once.py (TRIGGER, silence-based).",
            self.socket_path,
        )

    def stop(self) -> None:
        logger.info("Linux hotkey backend stopped (no registered shortcut to remove).")


class WhisperTrayApp:
    """System tray application for background speech transcription"""
    
    def __init__(
        self,
        show_window_callback: Optional[Callable[[], None]] = None,
        event_hub=None,
    ):
        self.transcriber = None
        self.hotkey_enabled = False
        self.continuous_running = False
        self.transcription_lock = threading.Lock()
        self.icon = None
        self.event_hub = event_hub if event_hub is not None else NullEventHub()
        self.enrollment_controller = None
        self._web_server = None
        self._instance_guard = None
        self._last_mic_level = 0.0
        self._show_window_callback = show_window_callback
        self.transcript_history = TranscriptHistory()
        self.transcript_ui_queue = TranscriptUiQueue()
        self._hotkey_phase: Optional[str] = None
        self._tray_thread: Optional[threading.Thread] = None
        self._shutting_down = False
        self.hotkey_combination = config['hotkey']['combination']
        self.socket_path = config['ipc']['socket_path']
        self.ipc_cooldown = float(config['ipc'].get('cooldown_seconds', 0.0) or 0.0)
        self.ipc_server: Optional[socket.socket] = None
        self.ipc_thread: Optional[threading.Thread] = None
        self.ipc_stop_event = threading.Event()
        self.last_ipc_trigger = 0.0
        toggle_max = float(
            config.get("ipc", {}).get("toggle_max_seconds")
            or config["audio"]["phrase_time_limit"]
        )
        self.toggle_controller = ToggleRecordingController(toggle_max)
        self._toggle_worker: Optional[threading.Thread] = None
        self._toggle_stop_at: Optional[float] = None
        self.hotkey_backend = self._create_hotkey_backend()
        self.speaker_identifier = SpeakerIdentifier(config)
        self.wakeword_controller = None
        
        logger.info("WhisperTrayApp initialized")

    def _create_hotkey_backend(self) -> HotkeyBackend:
        return LinuxHotkeyBackend(self.hotkey_combination, self.socket_path)
    
    def _get_peer_credentials(self, conn: socket.socket) -> Tuple[Optional[int], Optional[int], Optional[int]]:
        """Return (pid, uid, gid) for a Unix socket peer if available."""
        if not IS_LINUX:
            return None, None, None
        
        try:
            creds = conn.getsockopt(
                socket.SOL_SOCKET,
                socket.SO_PEERCRED,
                struct.calcsize('3i')
            )
            pid, uid, gid = struct.unpack('3i', creds)
            return pid, uid, gid
        except OSError:
            return None, None, None
    
    def _describe_process(self, pid: Optional[int]) -> str:
        """Return human-readable command for a PID (best effort)."""
        if pid is None or pid <= 0 or not IS_LINUX:
            return "unknown"
        
        cmdline_path = f"/proc/{pid}/cmdline"
        try:
            with open(cmdline_path, "rb") as f:
                data = f.read().replace(b"\x00", b" ").strip()
                if data:
                    return data.decode("utf-8", errors="replace")
        except Exception:
            pass
        
        try:
            return os.readlink(f"/proc/{pid}/exe")
        except Exception:
            return "unknown"
    
    def _should_accept_trigger(self, pid: Optional[int]) -> bool:
        """Return True if trigger should be processed (cooldown check)."""
        if self.ipc_cooldown <= 0:
            return True
        
        now = time.monotonic()
        elapsed = now - self.last_ipc_trigger
        if elapsed < self.ipc_cooldown:
            logger.warning(
                "Ignoring IPC trigger from pid=%s (cooldown %.2fs < %.2fs)",
                pid,
                elapsed,
                self.ipc_cooldown
            )
            return False
        
        self.last_ipc_trigger = now
        return True
    
    def start_ipc_listener(self):
        """Start Unix domain socket listener for Linux hotkey triggers."""
        if not IS_LINUX:
            return

        if self.ipc_thread and self.ipc_thread.is_alive():
            logger.debug("IPC listener already running")
            return

        # Clean up stale socket
        try:
            if os.path.exists(self.socket_path):
                os.unlink(self.socket_path)
        except OSError as exc:
            logger.warning("Could not remove stale socket %s: %s", self.socket_path, exc)

        try:
            server = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
            server.bind(self.socket_path)
            os.chmod(self.socket_path, 0o600)
            server.listen(5)
        except OSError as exc:
            logger.error("Failed to start IPC listener on %s: %s", self.socket_path, exc)
            return

        self.ipc_server = server
        self.ipc_stop_event.clear()

        def loop():
            logger.info("IPC listener started on %s", self.socket_path)
            while not self.ipc_stop_event.is_set():
                try:
                    conn, _ = server.accept()
                except OSError:
                    break

                with conn:
                    pid, uid, gid = self._get_peer_credentials(conn)
                    proc_desc = self._describe_process(pid)

                    try:
                        data = conn.recv(1024).decode("utf-8").strip()
                    except Exception as exc:
                        logger.debug("IPC receive error: %s", exc)
                        continue

                    message = data.upper()
                    if message == "TRIGGER":
                        logger.info(
                            "IPC trigger received (pid=%s uid=%s gid=%s cmd=%s)",
                            pid,
                            uid,
                            gid,
                            proc_desc
                        )
                        if self._should_accept_trigger(pid):
                            self.hotkey_transcribe()
                    elif message == "TOGGLE":
                        logger.info(
                            "IPC toggle received (pid=%s uid=%s gid=%s cmd=%s)",
                            pid,
                            uid,
                            gid,
                            proc_desc,
                        )
                        self.handle_ipc_toggle(pid)
                    else:
                        logger.debug("Unknown IPC message: %s", data)

            logger.info("IPC listener stopped")

        self.ipc_thread = threading.Thread(target=loop, daemon=True)
        self.ipc_thread.start()

    def stop_ipc_listener(self):
        """Stop the Unix domain socket listener."""
        if not IS_LINUX:
            return

        self.ipc_stop_event.set()

        if self.ipc_server:
            try:
                self.ipc_server.close()
            except OSError:
                pass
            self.ipc_server = None

        if self.ipc_thread:
            self.ipc_thread.join(timeout=0.5)
            self.ipc_thread = None

        try:
            if os.path.exists(self.socket_path):
                os.unlink(self.socket_path)
        except OSError as exc:
            logger.debug("Could not remove socket %s: %s", self.socket_path, exc)
    
    def create_icon_image(self):
        """Create a simple icon for the system tray"""
        # Create a 64x64 image with a microphone symbol
        width = 64
        height = 64
        image = Image.new('RGB', (width, height), color='white')
        draw = ImageDraw.Draw(image)
        
        # Draw a simple microphone icon
        # Microphone body
        draw.ellipse([20, 15, 44, 35], fill='blue', outline='darkblue')
        # Microphone stand
        draw.rectangle([30, 35, 34, 50], fill='darkblue')
        # Microphone base
        draw.ellipse([24, 48, 40, 56], fill='darkblue')
        
        return image
    
    def initialize_transcriber(self):
        """Initialize the transcriber with preloading and calibration"""
        if self.transcriber is None:
            logger.info("Initializing transcriber...")
            self.transcriber = WhisperTranscriber(preload=True)
            logger.info("Transcriber initialized, calibrating microphone...")
            # Calibrate immediately so first hotkey press is fast
            self.transcriber.calibrate_microphone()
            logger.info("Microphone calibrated and ready")
    
    def type_text(self, text: str):
        """Inject text directly into active window without using clipboard"""
        text = maybe_apply_voice_prefix(text)
        if is_wayland():
            self._type_text_wayland(text)
            return
        try:
            # Longer delay to ensure window focus is stable
            time.sleep(0.2)
            
            logger.info(f"Typing {len(text)} chars into active window")

            try:
                logger.debug(f"Attempting to type {len(text)} characters with xdotool")
                try:
                    active_win_proc = subprocess.run(
                        ["xdotool", "getactivewindow"],
                        capture_output=True,
                        timeout=1,
                        text=True,
                        shell=False,
                    )
                    if active_win_proc.returncode == 0:
                        logger.debug(f"Active window ID: {active_win_proc.stdout.strip()}")
                except Exception as e:
                    logger.warning(f"Error getting active window: {e}")

                inject_text_via_xdotool(text)
                paste_method = "xdotool type (direct keyboard injection, no clipboard)"
                logger.info("xdotool typing completed successfully")
            except FileNotFoundError:
                logger.error("xdotool not found! Install with: sudo apt install xdotool")
                logger.warning("Falling back to clipboard method (not preferred)")
                import pyperclip

                pyperclip.copy(text)
                time.sleep(0.05)
                _pyautogui_paste()
                paste_method = "pyautogui.hotkey (fallback - clipboard, NOT PREFERRED)"
            except subprocess.CalledProcessError as e:
                stderr_msg = (
                    e.stderr
                    if isinstance(e.stderr, str)
                    else (e.stderr.decode() if e.stderr else "unknown error")
                )
                logger.error(f"xdotool failed (exit {e.returncode}): stderr={stderr_msg}")
                logger.warning("Falling back to clipboard method (not preferred)")
                import pyperclip

                pyperclip.copy(text)
                time.sleep(0.05)
                _pyautogui_paste()
                paste_method = "pyautogui.hotkey (fallback - clipboard, NOT PREFERRED)"
            except subprocess.TimeoutExpired:
                logger.error("xdotool timed out after 10 seconds")
                logger.warning("Falling back to clipboard method (not preferred)")
                import pyperclip

                pyperclip.copy(text)
                time.sleep(0.05)
                _pyautogui_paste()
                paste_method = "pyautogui.hotkey (fallback - clipboard, NOT PREFERRED)"

            logger.info("Text injection complete (%s)", paste_method)
            self._publish_event(
                "output.typed",
                chars=len(text),
                method=paste_method,
            )
        except Exception as e:
            logger.error(f"Text injection error: {e}", exc_info=True)
    
    def _type_text_wayland(self, text: str) -> None:
        """Wayland: ydotool -> wtype -> wl-copy + Ctrl+V -> clipboard only."""
        try:
            time.sleep(0.2)
            typing_cfg = config.get("typing", {}) or {}
            logger.info("Typing %d chars into active window (Wayland)", len(text))
            t0 = time.monotonic()
            ok, method = inject_text_wayland(
                text,
                ydotool_key_delay_ms=typing_cfg.get("ydotool_key_delay_ms"),
                ydotool_key_hold_ms=typing_cfg.get("ydotool_key_hold_ms"),
            )
            logger.info("Timing: text injection took %.3fs for %d chars", time.monotonic() - t0, len(text))
            if ok:
                logger.info("Text injection complete (%s)", method)
                self._publish_event("output.typed", chars=len(text), method=method)
            else:
                logger.error("Wayland text injection did not type text: %s", method)
                self._publish_event("output.failed", chars=len(text), method=method)
        except Exception as e:
            logger.error(f"Wayland text injection error: {e}", exc_info=True)

    def hotkey_transcribe(self):
        """Handle hotkey-triggered transcription"""
        # Prevent overlapping transcriptions
        if not self.transcription_lock.acquire(blocking=False):
            logger.warning("Transcription already in progress, ignoring hotkey")
            return
        
        try:
            logger.info("=== Hotkey cycle START ===")
            self._hotkey_phase = "listening"
            self._notify_live_view()
            
            # Ensure transcriber is initialized
            if self.transcriber is None:
                logger.warning("Transcriber not initialized!")
                self.initialize_transcriber()
            
            # Transcribe
            logger.info("Calling transcribe_once with 10 second timeout...")
            logger.info("Please speak now - microphone is listening for speech...")
            self._hotkey_phase = "listening"
            self._notify_live_view()
            text, audio_pcm = self.transcriber.transcribe_once_with_audio(timeout=10)
            self._hotkey_phase = "transcribing"
            self._set_tray_status("Transcribing...")
            logger.info(f"Transcribe returned: {repr(text)}")
            
            if text and text.strip():
                logger.info(f"✓ Transcription successful!")
                logger.info(f"Transcribed text: {repr(text)}")
                logger.info(f"Text length: {len(text)} characters")
                speaker, score = self._identify_speaker_from_pcm(audio_pcm)
                self._remember_transcript(text, speaker=speaker, speaker_similarity=score)
                logger.info("Attempting to type text into active window...")
                try:
                    self.type_text(text)
                    logger.info("✓ Type/paste complete")
                except Exception as e:
                    logger.error(f"✗ Typing failed: {e}", exc_info=True)
                    # Try clipboard fallback as emergency
                    logger.info("Attempting clipboard fallback...")
                    try:
                        import pyperclip
                        pyperclip.copy(text)
                        logger.info(f"Text copied to clipboard: {repr(text)}")
                        logger.warning("xdotool typing failed - text has been copied to clipboard as fallback")
                    except Exception as e2:
                        logger.error(f"Clipboard fallback also failed: {e2}")
            else:
                logger.warning("✗ No speech detected or empty transcription result")
                self._publish_event("transcript.failed", reason="empty_or_no_speech")
                if text is None:
                    logger.warning("transcribe_once returned None - this means:")
                    logger.warning("  - No speech detected within 10 second timeout, OR")
                    logger.warning("  - Audio recording failed, OR")
                    logger.warning("  - Microphone not accessible")
                    logger.info("Tip: Speak clearly and loudly when you press the hotkey")
                elif text == "":
                    logger.warning("transcribe_once returned empty string - speech was detected but transcription was empty")
                
        except Exception as e:
            logger.error(f"Hotkey error: {e}", exc_info=True)
        finally:
            self._hotkey_phase = None
            self._set_tray_status("Idle")
            # Always release the lock
            try:
                self.transcription_lock.release()
                logger.info("Lock released")
            except:
                logger.warning("Lock already released")
            logger.info("=== Hotkey cycle END ===\n")

    def is_busy_for_wakeword(self) -> bool:
        if self.transcription_lock.locked():
            return True
        if self.toggle_controller.state != ToggleState.IDLE:
            return True
        if self._hotkey_phase in ("listening", "transcribing"):
            return True
        enroll = self.enrollment_controller
        if enroll is not None and enroll.is_recording:
            return True
        return False

    def on_wakeword_detected(self, score: float) -> None:
        logger.info("Wake word detected (score=%.3f); starting TRIGGER transcription", score)
        self.hotkey_transcribe()

    def web_status_snapshot(self) -> dict:
        state = self.current_live_status()
        timer = "0:00"
        if self.toggle_controller.state == ToggleState.RECORDING:
            elapsed = self.recording_elapsed_seconds()
            timer = f"{int(elapsed // 60)}:{int(elapsed % 60):02d}"
        snap = {
            "state": state,
            "recording_timer": timer,
            "mic_level": self._last_mic_level,
        }
        if self.transcriber is not None:
            snap.update(self.transcriber.runtime_model_info())
        else:
            snap.update(
                {
                    "device": None,
                    "compute_type": None,
                    "device_index": None,
                    "device_fallback_active": False,
                    "device_badge": "Whisper not loaded",
                    "model_loaded": False,
                    "model_load_error": None,
                }
            )
        if self.wakeword_controller is not None:
            snap.update(self.wakeword_controller.status_snapshot())
        else:
            snap.update(
                {
                    "wake_word_enabled": False,
                    "wake_word_config_enabled": False,
                    "wake_word_listening": False,
                    "wake_word_phrase": "hey mycroft",
                    "wake_word_threshold": 0.5,
                    "wake_word_last_score": None,
                    "wake_word_last_detection_at": None,
                    "wake_word_error": None,
                    "wake_word_model_ready": False,
                }
            )
        return snap

    def _publish_event(self, event_type: str, **payload) -> None:
        try:
            self.event_hub.publish(event_type, **payload)
        except Exception as exc:
            logger.debug("Event publish failed: %s", exc)

    def _publish_state_changed(self) -> None:
        snap = self.web_status_snapshot()
        self._publish_event("state.changed", **snap)

    def _set_tray_status(self, status: str) -> None:
        if self.icon:
            try:
                self.icon.title = f"Whisper ({status})"
            except Exception as exc:
                logger.debug("Could not update tray title: %s", exc)
        self._notify_live_view()

    def _notify_live_view(self) -> None:
        self._publish_state_changed()

    def _emit_input_level(self, level: float) -> None:
        self._last_mic_level = float(level)
        self._publish_state_changed()

    def _identify_speaker_from_pcm(self, pcm: Optional[bytes]):
        if not pcm:
            return None, None
        try:
            return self.speaker_identifier.identify_pcm(pcm)
        except Exception as exc:
            logger.debug("Speaker ID skipped: %s", exc)
            return None, None

    def _remember_transcript(
        self,
        text: str,
        speaker: Optional[str] = None,
        speaker_similarity: Optional[float] = None,
    ) -> None:
        entry = record_completed_transcript(
            self.transcript_history,
            self.transcript_ui_queue,
            text,
            speaker=speaker,
            speaker_similarity=speaker_similarity,
        )
        if entry is None:
            return
        self._publish_event(
            "transcript.final",
            text=entry.text,
            created_at=entry.created_at,
            speaker=entry.speaker,
            score=entry.speaker_similarity,
        )
        if entry.speaker == "Unknown":
            self._publish_event("speaker.unknown", score=entry.speaker_similarity)

    def current_live_status(self) -> str:
        return live_status_label(self.toggle_controller, hotkey_phase=self._hotkey_phase)

    def recording_elapsed_seconds(self) -> float:
        return self.toggle_controller.recording_elapsed(time.monotonic())

    def handle_ipc_toggle(self, pid: Optional[int] = None) -> None:
        """Start or stop toggle recording via IPC TOGGLE message."""
        action = self.toggle_controller.on_toggle()
        if action == ToggleAction.IGNORED_BUSY:
            logger.warning(
                "TOGGLE ignored: transcription already in progress (pid=%s)",
                pid,
            )
            return

        if action == ToggleAction.STOP_RECORDING:
            self._toggle_stop_at = time.monotonic()
            logger.info("TOGGLE: stop recording, will transcribe (pid=%s)", pid)
            self._set_tray_status("Transcribing...")
            return

        if not self.transcription_lock.acquire(blocking=False):
            self.toggle_controller.revert_start()
            logger.warning(
                "TOGGLE ignored: transcription already in progress (pid=%s)",
                pid,
            )
            return

        self._toggle_stop_at = None
        logger.info("TOGGLE: start recording (pid=%s)", pid)
        self._set_tray_status("Recording...")
        self._toggle_worker = threading.Thread(
            target=self._toggle_session_worker,
            name="toggle-recording",
            daemon=True,
        )
        self._toggle_worker.start()

    def _toggle_safety_watch(self) -> None:
        stop_event = self.toggle_controller.stop_event
        while not stop_event.is_set():
            if self.toggle_controller.safety_timeout_reached(time.monotonic()):
                logger.warning(
                    "Toggle recording safety timeout (%.0fs) — stopping",
                    self.toggle_controller.max_record_seconds,
                )
                self.toggle_controller.enter_transcribing()
                stop_event.set()
                self._set_tray_status("Transcribing...")
                return
            time.sleep(0.25)

    def _toggle_session_worker(self) -> None:
        try:
            logger.info("=== Toggle session START ===")
            if self.transcriber is None:
                self.initialize_transcriber()

            safety_thread = threading.Thread(
                target=self._toggle_safety_watch,
                name="toggle-safety",
                daemon=True,
            )
            safety_thread.start()

            audio = self.transcriber.record_audio_manual(
                self.toggle_controller.stop_event,
                self.toggle_controller.max_record_seconds,
                on_level=self._emit_input_level,
            )

            t_audio = time.monotonic()
            stop_at = self._toggle_stop_at
            if stop_at is not None:
                logger.info("Timing: stop press -> audio ready %.3fs", t_audio - stop_at)
            self.toggle_controller.enter_transcribing()
            self._set_tray_status("Transcribing...")

            if not audio:
                logger.warning("Toggle session: no audio captured")
                self._publish_event("transcript.failed", reason="no_audio")
                return

            logger.info("Toggle session: transcribing %d bytes", len(audio))
            t0 = time.monotonic()
            text = self.transcriber.transcribe_audio(audio)
            logger.info("Timing: transcription %.3fs", time.monotonic() - t0)
            if text and text.strip():
                logger.info("Toggle session: typing %d characters", len(text))
                t0 = time.monotonic()
                speaker, score = self._identify_speaker_from_pcm(audio)
                logger.info("Timing: speaker ID %.3fs", time.monotonic() - t0)
                t0 = time.monotonic()
                self._remember_transcript(text, speaker=speaker, speaker_similarity=score)
                logger.info("Timing: transcript history/events %.3fs", time.monotonic() - t0)
                t0 = time.monotonic()
                self.type_text(text)
                logger.info("Timing: type_text total %.3fs", time.monotonic() - t0)
                if stop_at is not None:
                    logger.info("Timing: stop press -> last char typed %.3fs", time.monotonic() - stop_at)
            else:
                logger.warning("Toggle session: empty transcription")
                self._publish_event("transcript.failed", reason="empty_transcription")
        except Exception as exc:
            logger.error("Toggle session error: %s", exc, exc_info=True)
        finally:
            self.toggle_controller.reset_idle()
            self._set_tray_status("Idle")
            try:
                self.transcription_lock.release()
            except RuntimeError:
                pass
            logger.info("=== Toggle session END ===")

    def start_hotkey_mode(self, icon=None, item=None):
        """Start hotkey listening mode"""
        if self.hotkey_enabled:
            logger.warning("Hotkey mode already running")
            return
        
        logger.info("Starting hotkey mode...")
        self.hotkey_enabled = True
        
        # Initialize transcriber immediately (not in background thread)
        # This ensures calibration happens before first hotkey press
        self.initialize_transcriber()
        
        # Register hotkey
        try:
            self.hotkey_backend.start()
            
            if icon:
                icon.title = "Whisper (Idle)"
                description = (
                    "Bind a GNOME shortcut to whisper_trigger_once.py --toggle; "
                    "TRIGGER shortcut still works."
                )
                self.show_notification("Hotkey Mode Active", description)
        except Exception as e:
            logger.error(f"Failed to start hotkey backend: {e}")
            self.hotkey_enabled = False
    
    def stop_hotkey_mode(self, icon=None, item=None):
        """Stop hotkey listening mode"""
        if not self.hotkey_enabled:
            return
        
        logger.info("Stopping hotkey mode...")
        self.hotkey_enabled = False
        
        try:
            self.hotkey_backend.stop()
            
            if icon:
                icon.title = "Whisper (Stopped)"
                self.show_notification("Hotkey Mode Stopped", "Transcription inactive")
        except Exception as e:
            logger.error(f"Error stopping hotkey backend: {e}")
    
    def start_continuous_mode(self, icon=None, item=None):
        """Start continuous transcription mode"""
        if self.continuous_running:
            logger.warning("Continuous mode already running")
            return
        
        logger.info("Starting continuous mode...")
        self.continuous_running = True
        
        def run_continuous():
            try:
                if self.transcriber is None:
                    self.initialize_transcriber()
                
                if icon:
                    icon.title = "Whisper (Continuous)"
                    self.show_notification("Continuous Mode", "Listening...")
                
                def on_text(text):
                    logger.info(f"Continuous: {text}")
                
                self.transcriber.transcribe_continuous(on_transcription=on_text)
                
            except Exception as e:
                logger.error(f"Continuous mode error: {e}")
            finally:
                self.continuous_running = False
                if icon:
                    icon.title = "Whisper (Stopped)"
        
        # Run in background thread
        threading.Thread(target=run_continuous, daemon=True).start()
    
    def stop_continuous_mode(self, icon=None, item=None):
        """Stop continuous mode"""
        if not self.continuous_running:
            return
        
        logger.info("Stopping continuous mode...")
        self.continuous_running = False
        # Note: The transcription loop will exit on next iteration
        
        if icon:
            icon.title = "Whisper (Stopped)"
            self.show_notification("Continuous Mode Stopped", "No longer listening")
    
    def show_notification(self, title, message):
        """Show system notification"""
        try:
            if self.icon:
                self.icon.notify(title=title, message=message)
        except Exception as e:
            logger.debug(f"Notification error: {e}")
    
    def quit_app(self, icon, item):
        """Quit the application"""
        if self._shutting_down:
            return
        self._shutting_down = True
        logger.info("Quitting application...")
        self.transcript_history.clear()
        self.transcript_ui_queue.drain()
        self.stop_hotkey_mode()
        self.stop_continuous_mode()
        self.stop_ipc_listener()
        
        if self.transcriber:
            self.transcriber.cleanup()

        if icon:
            icon.stop()
        sys.exit(0)

    def _show_window_from_tray(self, icon=None, item=None):
        if self._show_window_callback:
            try:
                self._show_window_callback()
            except Exception as exc:
                logger.debug("Show window failed: %s", exc)
    
    def create_menu(self):
        """Create the system tray menu"""
        items = [
            item('Start Hotkey Mode', self.start_hotkey_mode),
            item('Stop Hotkey Mode', self.stop_hotkey_mode),
            pystray.Menu.SEPARATOR,
            item('Start Continuous Mode', self.start_continuous_mode),
            item('Stop Continuous Mode', self.stop_continuous_mode),
            pystray.Menu.SEPARATOR,
        ]
        if self._show_window_callback:
            items.append(item('Open web UI', self._show_window_from_tray))
            items.append(pystray.Menu.SEPARATOR)
        items.append(item('Quit', self.quit_app))
        return pystray.Menu(*items)

    def start_background(self) -> None:
        """Start IPC and system tray on a background thread."""
        if self._tray_thread and self._tray_thread.is_alive():
            return
        self._tray_thread = threading.Thread(
            target=self._run_tray_loop,
            name="whisper-tray",
            daemon=True,
        )
        self._tray_thread.start()

    def shutdown(self) -> None:
        """Stop services without sys.exit (unified GUI quit)."""
        if self._shutting_down:
            return
        self._shutting_down = True
        self.transcript_history.clear()
        self.transcript_ui_queue.drain()
        self.stop_hotkey_mode()
        self.stop_continuous_mode()
        self.stop_ipc_listener()
        if self.transcriber:
            self.transcriber.cleanup()
        if hasattr(self, "speaker_identifier") and self.speaker_identifier:
            self.speaker_identifier.shutdown()
        if self._web_server:
            try:
                self._web_server.stop()
            except Exception as exc:
                logger.debug("Web server stop failed: %s", exc)
            self._web_server = None
        if self._instance_guard:
            try:
                self._instance_guard.close()
            except Exception as exc:
                logger.debug("Instance guard close failed: %s", exc)
            self._instance_guard = None
        if self.wakeword_controller:
            try:
                self.wakeword_controller.shutdown()
            except Exception as exc:
                logger.debug("Wake word shutdown failed: %s", exc)
        if self.icon:
            try:
                self.icon.stop()
            except Exception:
                pass

    def _run_tray_loop(self) -> None:
        logger.info("Starting system tray (background)...")
        if IS_LINUX:
            self.start_ipc_listener()

        if pystray is None or SESSION_TYPE == "wayland":
            self._run_tray_loop_safe()
            return

        # X11: unchanged startup order; a tray failure falls back to no-tray.
        try:
            image = self.create_icon_image()
            self.icon = pystray.Icon(
                "whisper_transcriber",
                image,
                "Whisper Transcriber",
                self.create_menu(),
            )
            self.icon.run_detached()
            time.sleep(0.3)
            self.start_hotkey_mode(self.icon)
            self.icon.run()
        except Exception as exc:
            logger.error("Tray failed (%s); dictation continues without tray", exc, exc_info=True)
            self.icon = None
            if not self.hotkey_enabled and not self._shutting_down:
                self.start_hotkey_mode(None)
    
    def _run_tray_loop_safe(self) -> None:
        """Wayland / no-tray path: dictation first, tray optional.

        Hotkey mode (transcriber + F9 IPC) starts before the tray so a tray
        failure can never stop dictation.
        """
        self.start_hotkey_mode(None)
        if pystray is None:
            logger.warning("No tray icon (backend unavailable); use F9 and the web UI")
            return
        try:
            self.icon = pystray.Icon(
                "whisper_transcriber",
                self.create_icon_image(),
                "Whisper Transcriber",
                self.create_menu(),
            )
            logger.info("Tray icon running (backend %s)", TRAY_BACKEND)
            self.icon.run()
        except Exception as exc:
            logger.error("Tray icon failed (%s); dictation continues without tray", exc, exc_info=True)
            self.icon = None

    def run(self):
        """Run the system tray application"""
        logger.info("Starting system tray application...")

        if IS_LINUX:
            self.start_ipc_listener()
        
        # Create icon
        image = self.create_icon_image()
        menu = self.create_menu()
        
        self.icon = pystray.Icon(
            "whisper_transcriber",
            image,
            "Whisper Transcriber",
            menu
        )
        
        # Start hotkey mode by default
        self.icon.run_detached()
        time.sleep(0.5)
        self.start_hotkey_mode(self.icon)
        
        # Keep the icon running
        self.icon.run()


def console_mode():
    """Run continuous transcription in the terminal (no tray/GUI)."""
    print("=" * 60)
    print("WHISPER TRANSCRIPTION (console)")
    print("=" * 60)
    print("\nFor F9 toggle and the web UI, run: ./scripts/launch_whisper_service.sh\n")
    transcriber = WhisperTranscriber()
    try:
        transcriber.transcribe_continuous()
    except KeyboardInterrupt:
        print("\n[STOPPED]")
    finally:
        transcriber.cleanup()


if __name__ == "__main__":
    if "--console" in sys.argv:
        console_mode()
    else:
        from whisper_service import main as service_main

        service_main()
