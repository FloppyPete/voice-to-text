"""
Whisper-based Speech Transcription System
Production-ready version with logging, config, and error handling
Linux (X11) with NVIDIA GPU acceleration
"""

# CRITICAL: Set cuDNN library path BEFORE importing any C libraries (Linux)
import os
# GPU selection is now handled via config.yaml (device_index)
# if 'CUDA_VISIBLE_DEVICES' not in os.environ:
#     os.environ['CUDA_VISIBLE_DEVICES'] = '1'
if os.name == 'posix':
    import site
    import ctypes
    import sys
    
    cudnn_paths = []
    
    # Check all site-packages directories for nvidia/cudnn/lib
    for site_pkg in site.getsitepackages():
        cudnn_lib_path = os.path.join(site_pkg, 'nvidia', 'cudnn', 'lib')
        if os.path.exists(cudnn_lib_path):
            cudnn_paths.append(cudnn_lib_path)
            break  # Use first found
    
    # Also check relative to script location (for venv; any Python minor version)
    script_dir = os.path.dirname(os.path.abspath(__file__))
    py_lib_dir = f"python{sys.version_info.major}.{sys.version_info.minor}"
    venv_cudnn_path = os.path.join(
        script_dir, '..', 'venv', 'lib', py_lib_dir, 'site-packages', 'nvidia', 'cudnn', 'lib'
    )
    venv_cudnn_path = os.path.abspath(venv_cudnn_path)
    if os.path.exists(venv_cudnn_path) and venv_cudnn_path not in cudnn_paths:
        cudnn_paths.append(venv_cudnn_path)
    
    # Add standard system paths
    cudnn_paths.extend(['/usr/lib/x86_64-linux-gnu', '/usr/local/cuda/lib64'])
    
    # Set LD_LIBRARY_PATH in environment
    current_ld_path = os.environ.get('LD_LIBRARY_PATH', '')
    for path in cudnn_paths:
        if os.path.exists(path) and path not in current_ld_path:
            os.environ['LD_LIBRARY_PATH'] = f"{path}:{current_ld_path}" if current_ld_path else path
    
    # CRITICAL: Use ctypes to set library search path for C++ runtime loader
    # This affects dlopen() calls made by CTranslate2
    try:
        if sys.platform.startswith('linux'):
            # Use dlopen with RTLD_GLOBAL to make libraries available to subsequent loads
            libdl = ctypes.CDLL('libdl.so.2')
            libdl.dlopen.argtypes = [ctypes.c_char_p, ctypes.c_int]
            libdl.dlopen.restype = ctypes.c_void_p
            
            RTLD_LAZY = 1
            RTLD_GLOBAL = 0x00100
            
            # Preload cuDNN libraries so they're available when CTranslate2 needs them
            for cudnn_path in cudnn_paths:
                if os.path.exists(cudnn_path):
                    # Try to load libcudnn_ops.so.9 (the version we have)
                    cudnn_ops_path = os.path.join(cudnn_path, 'libcudnn_ops.so.9')
                    if os.path.exists(cudnn_ops_path):
                        try:
                            libdl.dlopen(cudnn_ops_path.encode('utf-8'), RTLD_LAZY | RTLD_GLOBAL)
                        except:
                            pass  # Ignore errors, library might already be loaded
                    
                    # Also try the main cuDNN library
                    cudnn_main_path = os.path.join(cudnn_path, 'libcudnn.so.9')
                    if os.path.exists(cudnn_main_path):
                        try:
                            libdl.dlopen(cudnn_main_path.encode('utf-8'), RTLD_LAZY | RTLD_GLOBAL)
                        except:
                            pass
                    break  # Only need to do this once
    except Exception:
        pass  # Fallback to LD_LIBRARY_PATH if ctypes approach fails

import pyaudio
import numpy as np
import torch
from faster_whisper import WhisperModel
from typing import Optional, Callable, Dict, Any, Iterator
import logging
from logging.handlers import RotatingFileHandler
import time
import contextlib
from utils.config_loader import load_config
from utils.whisper_model_config import (
    is_cuda_load_failure,
    normalize_compute_type,
    resolve_device_fallback_mode,
)
from utils.wyoming_stt import DEFAULT_URI as WYOMING_DEFAULT_URI
from utils.wyoming_stt import WyomingSttError, transcribe_pcm as wyoming_transcribe_pcm

# Suppress ALSA/JACK warnings on Linux
@contextlib.contextmanager
def suppress_stderr() -> Iterator[None]:
    """Context manager to suppress stderr output from ALSA/JACK (including C libraries).

    Saves a duplicate of the real stderr fd and restores it afterwards. (The old
    version restored fd 2 onto itself, which left stderr pointed at /dev/null for
    the rest of the process, and broke pytest's fd capture.)
    """
    import sys
    saved_fd = None
    devnull_fd = None
    target_fd = None
    if os.name == 'posix':
        try:
            target_fd = sys.stderr.fileno()
            saved_fd = os.dup(target_fd)
            devnull_fd = os.open(os.devnull, os.O_WRONLY)
            sys.stderr.flush()
            os.dup2(devnull_fd, target_fd)
        except (OSError, AttributeError, ValueError):
            # No real fd (e.g. redirected sys.stderr): fall back to doing nothing
            for fd in (saved_fd, devnull_fd):
                if fd is not None:
                    os.close(fd)
            saved_fd = devnull_fd = None
    try:
        yield
    finally:
        if saved_fd is not None:
            os.dup2(saved_fd, target_fd)
            os.close(saved_fd)
        if devnull_fd is not None:
            os.close(devnull_fd)


class WhisperTranscriber:
    """
    Production-ready real-time speech transcription using faster-whisper with GPU support
    """
    
    def __init__(
        self, 
        model_name: Optional[str] = None,
        device: Optional[str] = None,
        compute_type: Optional[str] = None,
        language: Optional[str] = None,
        config_path: str = "config.yaml",
        preload: Optional[bool] = None,
        beam_size: Optional[int] = None,
        device_index: Optional[int] = None
    ):
        """
        Initialize the transcriber with faster-whisper
        
        Args:
            model_name: Whisper model size (tiny, base, small, medium, large)
            device: Device to run on ("cpu", "cuda", or "auto"). Auto-detects if None.
            compute_type: Quantization type ("int8", "float16", "float32")
            language: Language code for transcription (e.g., "en")
            config_path: Path to config.yaml file
            preload: Preload model at init to reduce first-run latency
            preload: Preload model at init to reduce first-run latency
            beam_size: Beam search size for transcription
            device_index: Index of the GPU to use (0, 1, etc.)
        """
        # Load configuration
        self.config = load_config(config_path)
        
        # Setup logging
        self._setup_logging()
        self.logger.info("Initializing WhisperTranscriber...")
        
        # Model settings (command line args override config)
        self.model_name = model_name or self.config['model']['name']
        self.language = language or self.config['model']['language']
        self.compute_type = compute_type or self.config['model']['compute_type']
        self.beam_size = beam_size or self.config['model']['beam_size']
        self.preload = preload if preload is not None else self.config['model']['preload']
        self.device_index = device_index if device_index is not None else self.config['model'].get('device_index', 0)
        self.device_fallback_mode = resolve_device_fallback_mode(self.config)
        self._device_fallback_active = False
        self._model_load_error: Optional[str] = None
        
        # Transcription backend: "local" loads faster-whisper in this process;
        # "wyoming" sends audio to an already-running Wyoming Whisper server
        # (shares that server's model; no GPU memory used here).
        tcfg = self.config.get('transcription') or {}
        self.backend = str(tcfg.get('backend', 'local')).strip().lower()
        if self.backend not in ('local', 'wyoming'):
            self.logger.warning("Unknown transcription.backend=%r; using local", self.backend)
            self.backend = 'local'
        self.wyoming_uri = tcfg.get('wyoming_uri') or WYOMING_DEFAULT_URI
        self.wyoming_timeout = float(tcfg.get('wyoming_timeout_seconds', 30))
        self.fallback_to_local = bool(tcfg.get('fallback_to_local', False))
        self._local_active = self.backend == 'local'
        self._wyoming_error: Optional[str] = None

        # Device selection (deferred in wyoming mode so nothing touches CUDA)
        self._device_config = device or self.config['model']['device']
        self.device = None
        if self._local_active:
            self._resolve_device()

        self.logger.info(
            "Configuration: backend=%s, wyoming_uri=%s, fallback_to_local=%s, "
            "model=%s, device=%s, index=%s, compute=%s, device_fallback=%s",
            self.backend,
            self.wyoming_uri if self.backend == 'wyoming' else None,
            self.fallback_to_local,
            self.model_name,
            self.device,
            self.device_index,
            self.compute_type,
            self.device_fallback_mode,
        )
        
        # Audio settings from config
        audio_config = self.config['audio']
        self.sample_rate = audio_config['sample_rate']
        self.chunk_size = 1024
        self.format = pyaudio.paInt16
        self.channels = 1
        
        # Detection thresholds
        self.energy_threshold = audio_config['energy_threshold']
        self.silence_duration = audio_config['silence_duration']
        self.dynamic_silence = audio_config['dynamic_silence']
        self.timeout = audio_config['timeout']
        self.phrase_time_limit = audio_config['phrase_time_limit']
        self.calibration_duration = audio_config['calibration_duration']
        
        # Performance settings
        self.max_retries = self.config['performance']['max_retries']
        
        # Initialize model
        self.model = None
        self._audio = None
        self._calibrated = False
        
        if self.preload and self._local_active:
            self.logger.info("Preloading model...")
            self._load_model()
        elif self.backend == 'wyoming':
            self.logger.info("Wyoming backend: not loading a local Whisper model")

    def _resolve_device(self) -> None:
        """Pick cuda/cpu for the local model and validate compute_type."""
        if self.device is not None:
            return
        if self._device_config == "auto":
            self.device = "cuda" if torch.cuda.is_available() else "cpu"
        else:
            self.device = self._device_config
        self.compute_type = normalize_compute_type(self.compute_type, self.device, self.logger)

    def _activate_local(self) -> None:
        """Switch to the in-process faster-whisper model (fallback path)."""
        if not self._local_active:
            self.logger.warning("Activating local Whisper model (fallback from Wyoming)")
            self._local_active = True
        self._resolve_device()
    
    def _setup_logging(self):
        """Setup logging system"""
        log_config = self.config.get('logging', {})
        
        if not log_config.get('enabled', True):
            self.logger = logging.getLogger(__name__)
            self.logger.addHandler(logging.NullHandler())
            return
        
        # Create logger
        self.logger = logging.getLogger(__name__)
        self.logger.setLevel(getattr(logging, log_config.get('level', 'INFO')))
        
        # Remove existing handlers
        self.logger.handlers = []
        
        # File handler with rotation
        log_file = log_config.get('file', 'logs/whisper_transcriber.log')
        # Ensure logs directory exists
        os.makedirs(os.path.dirname(log_file) if os.path.dirname(log_file) else 'logs', exist_ok=True)
        max_bytes = log_config.get('max_bytes', 10485760)
        backup_count = log_config.get('backup_count', 3)
        
        file_handler = RotatingFileHandler(
            log_file, 
            maxBytes=max_bytes, 
            backupCount=backup_count
        )
        file_handler.setLevel(logging.DEBUG)
        
        # Console handler
        console_handler = logging.StreamHandler()
        console_handler.setLevel(logging.INFO)
        
        # Formatter
        formatter = logging.Formatter(
            '%(asctime)s - %(name)s - %(levelname)s - %(message)s',
            datefmt='%Y-%m-%d %H:%M:%S'
        )
        file_handler.setFormatter(formatter)
        console_handler.setFormatter(formatter)
        
        self.logger.addHandler(file_handler)
        self.logger.addHandler(console_handler)
        
        self.logger.info("Logging system initialized")
    
    def runtime_model_info(self) -> Dict[str, Any]:
        """Active Whisper runtime device/compute for status UI."""
        badge = self._device_badge_label()
        if self.backend == 'wyoming' and not self._local_active:
            return {
                "backend": "wyoming",
                "wyoming_uri": self.wyoming_uri,
                "device": "wyoming",
                "compute_type": None,
                "device_index": None,
                "device_fallback_active": False,
                "device_badge": badge,
                "model_loaded": True,
                "model_load_error": self._wyoming_error,
            }
        return {
            "backend": self.backend,
            "device": self.device,
            "compute_type": self.compute_type,
            "device_index": self.device_index if self.device == "cuda" else None,
            "device_fallback_active": self._device_fallback_active,
            "device_badge": badge,
            "model_loaded": self.model is not None,
            "model_load_error": self._model_load_error,
        }

    def _device_badge_label(self) -> str:
        if self.backend == 'wyoming' and not self._local_active:
            return f"Wyoming · {self.wyoming_uri.replace('tcp://', '')}"
        if self._device_fallback_active:
            return f"CPU fallback (slower) · {self.compute_type}"
        if self.device == "cuda":
            return f"GPU {self.device_index} · {self.compute_type}"
        return f"CPU · {self.compute_type}"

    def _instantiate_whisper_model(self) -> None:
        self.logger.info(
            "Loading model: %s on %s (index=%s) with %s",
            self.model_name,
            self.device,
            self.device_index,
            self.compute_type,
        )
        self.model = WhisperModel(
            self.model_name,
            device=self.device,
            device_index=self.device_index,
            compute_type=self.compute_type,
        )
        self.logger.info("Model loaded successfully on %s", self.device)

    def _fallback_to_cpu(self, reason: BaseException, context: str) -> bool:
        if self.device_fallback_mode != "cpu" or self.device != "cuda":
            return False
        self.logger.warning(
            "Whisper CUDA %s failed (%s); falling back to CPU with compute_type=int8",
            context,
            reason,
        )
        self._device_fallback_active = True
        self.device = "cpu"
        self.compute_type = normalize_compute_type("int8", "cpu", self.logger)
        self.model = None
        return True

    def _load_model(self):
        """Load the Whisper model with error handling"""
        if self.model is not None:
            return
        if not self._local_active:
            return  # wyoming backend: no local model
        self._resolve_device()

        self._model_load_error = None
        try:
            self._instantiate_whisper_model()
            return
        except Exception as e:
            if self._fallback_to_cpu(e, "load"):
                try:
                    self._instantiate_whisper_model()
                    return
                except Exception as cpu_err:
                    self._model_load_error = str(cpu_err)
                    self.logger.error(
                        "Whisper CPU fallback load also failed: %s", cpu_err, exc_info=True
                    )
                    return
            if is_cuda_load_failure(e, "cuda") and self.device == "cuda":
                self._model_load_error = str(e)
                self.logger.error(
                    "Whisper CUDA load failed and device_fallback=%s: %s",
                    self.device_fallback_mode,
                    e,
                    exc_info=True,
                )
                if self.device_fallback_mode == "none":
                    raise
                return
            self._model_load_error = str(e)
            self.logger.error("Failed to load model: %s", e, exc_info=True)
            if self.device_fallback_mode == "none":
                raise
        
    def calibrate_microphone(self, duration: Optional[int] = None):
        """Calibrate microphone for ambient noise"""
        duration = duration or self.calibration_duration
        self.logger.info(f"Calibrating microphone for {duration} seconds...")
        print("Calibrating microphone for ambient noise...")
        
        if self._audio is None:
            with suppress_stderr():
                self._audio = pyaudio.PyAudio()
        
        try:
            with suppress_stderr():
                stream = self._audio.open(
                    format=self.format,
                    channels=self.channels,
                    rate=self.sample_rate,
                    input=True,
                    frames_per_buffer=self.chunk_size
                )
            
            # Collect ambient noise samples
            frames = []
            for _ in range(0, int(self.sample_rate / self.chunk_size * duration)):
                data = stream.read(self.chunk_size, exception_on_overflow=False)
                frames.append(data)
            
            stream.stop_stream()
            stream.close()
            
            # Calculate average energy
            audio_data = np.frombuffer(b''.join(frames), dtype=np.int16)
            avg_energy = np.sqrt(np.mean(audio_data.astype(np.float32) ** 2))
            
            # Set threshold slightly above ambient noise
            self.energy_threshold = max(300, avg_energy * 1.5)
            
            # Adjust silence duration if dynamic
            if self.dynamic_silence:
                noise_level = avg_energy
                if noise_level > 500:
                    self.silence_duration = 1.2  # Noisy environment, longer silence
                elif noise_level > 300:
                    self.silence_duration = 0.8  # Normal
                else:
                    self.silence_duration = 0.5  # Quiet, shorter silence
            
            self._calibrated = True
            self.logger.info(f"Calibration complete! Threshold: {self.energy_threshold:.1f}, Silence: {self.silence_duration}s")
            print(f"Calibration complete! Energy threshold: {self.energy_threshold:.1f}")
            
        except Exception as e:
            self.logger.warning(f"Calibration failed: {e}, using defaults")
            print(f"Calibration warning: {e}, using default threshold")
            self.energy_threshold = 300
            self._calibrated = True
            
    def _get_audio_energy(self, audio_chunk: bytes) -> float:
        """Calculate RMS energy of audio chunk"""
        audio_data = np.frombuffer(audio_chunk, dtype=np.int16)
        return np.sqrt(np.mean(audio_data.astype(np.float32) ** 2))
    
    def _record_audio(self, timeout: Optional[int] = None) -> Optional[bytes]:
        """
        Record audio until silence is detected with retry logic
        
        Args:
            timeout: Maximum seconds to wait for speech to start
            
        Returns:
            Audio data as bytes or None if timeout/error
        """
        timeout = timeout or self.timeout
        
        if not self._calibrated:
            self.calibrate_microphone()
            
        if self._audio is None:
            with suppress_stderr():
                self._audio = pyaudio.PyAudio()
        
        for attempt in range(self.max_retries):
            stream = None
            try:
                self.logger.debug(f"Opening audio stream (attempt {attempt+1}/{self.max_retries})...")
                with suppress_stderr():
                    stream = self._audio.open(
                        format=self.format,
                        channels=self.channels,
                        rate=self.sample_rate,
                        input=True,
                        frames_per_buffer=self.chunk_size
                    )
                self.logger.debug("Audio stream opened successfully")
                
                frames = []
                silence_chunks = 0
                max_silence_chunks = int(self.silence_duration * self.sample_rate / self.chunk_size)
                speech_started = False
                chunks_waited = 0
                max_wait_chunks = int(timeout * self.sample_rate / self.chunk_size)
                max_phrase_chunks = int(self.phrase_time_limit * self.sample_rate / self.chunk_size)
                
                while len(frames) < max_phrase_chunks:
                    try:
                        data = stream.read(self.chunk_size, exception_on_overflow=False)
                        energy = self._get_audio_energy(data)
                        
                        if energy > self.energy_threshold:
                            speech_started = True
                            silence_chunks = 0
                            frames.append(data)
                            self.logger.debug(f"Speech detected: energy={energy:.1f} > threshold={self.energy_threshold:.1f}")
                        elif speech_started:
                            silence_chunks += 1
                            frames.append(data)
                            
                            if silence_chunks > max_silence_chunks:
                                self.logger.debug(f"Silence detected after speech: {silence_chunks} chunks")
                                break
                        else:
                            chunks_waited += 1
                            if chunks_waited > max_wait_chunks:
                                self.logger.warning(f"No speech detected within timeout: waited {chunks_waited} chunks, energy threshold={self.energy_threshold:.1f}")
                                stream.stop_stream()
                                stream.close()
                                return None
                                
                    except Exception as e:
                        self.logger.error(f"Error reading audio chunk: {e}")
                        break
                        
                # Always close stream properly
                try:
                    if stream.is_active():
                        stream.stop_stream()
                    stream.close()
                    self.logger.debug("Audio stream closed")
                except Exception as e:
                    self.logger.warning(f"Error closing audio stream: {e}")
                
                if not frames:
                    self.logger.warning("No audio frames recorded")
                    return None
                
                total_bytes = len(b''.join(frames))
                self.logger.debug(f"Recorded {total_bytes} bytes of audio ({len(frames)} frames)")
                return b''.join(frames)
                
            except OSError as e:
                # PyAudio errors are typically OSError
                self.logger.error(f"Audio device error (attempt {attempt+1}/{self.max_retries}): {e}", exc_info=True)
                # Clean up stream if it exists
                if stream is not None:
                    try:
                        if stream.is_active():
                            stream.stop_stream()
                        stream.close()
                    except:
                        pass
                # Try reinitializing audio interface
                if attempt < self.max_retries - 1:
                    self.logger.debug("Attempting to reinitialize audio interface...")
                    try:
                        if self._audio is not None:
                            try:
                                self._audio.terminate()
                            except:
                                pass
                        with suppress_stderr():
                            self._audio = pyaudio.PyAudio()
                        time.sleep(0.5)  # Wait before retry
                        continue
                    except Exception as init_e:
                        self.logger.error(f"Failed to reinitialize audio: {init_e}")
                else:
                    self.logger.error("Max retries reached for audio recording - microphone may be busy or unavailable")
                    return None
            except Exception as e:
                self.logger.error(f"Unexpected error recording audio: {e}", exc_info=True)
                # Clean up stream if it exists
                if stream is not None:
                    try:
                        if stream.is_active():
                            stream.stop_stream()
                        stream.close()
                    except:
                        pass
                return None
                
        return None

    def record_audio_manual(
        self,
        stop_event,
        max_seconds: Optional[float] = None,
        on_level: Optional[Callable[[float], None]] = None,
    ) -> Optional[bytes]:
        """
        Record until stop_event is set or max_seconds elapsed (toggle mode; no silence stop).
        """
        limit = max_seconds if max_seconds is not None else float(self.phrase_time_limit)
        max_phrase_chunks = int(limit * self.sample_rate / self.chunk_size)

        if not self._calibrated:
            self.calibrate_microphone()

        if self._audio is None:
            with suppress_stderr():
                self._audio = pyaudio.PyAudio()

        stream = None
        try:
            with suppress_stderr():
                stream = self._audio.open(
                    format=self.format,
                    channels=self.channels,
                    rate=self.sample_rate,
                    input=True,
                    frames_per_buffer=self.chunk_size,
                )

            frames = []
            while not stop_event.is_set() and len(frames) < max_phrase_chunks:
                try:
                    data = stream.read(self.chunk_size, exception_on_overflow=False)
                    frames.append(data)
                    if on_level is not None:
                        energy = self._get_audio_energy(data)
                        cap = max(float(self.energy_threshold) * 3.0, 1.0)
                        on_level(min(1.0, energy / cap))
                except Exception as e:
                    self.logger.error(f"Error reading audio during toggle record: {e}")
                    break

            if stream.is_active():
                stream.stop_stream()
            stream.close()
            stream = None

            if on_level is not None:
                on_level(0.0)

            if not frames:
                return None
            return b"".join(frames)
        except Exception as e:
            self.logger.error(f"Toggle recording error: {e}", exc_info=True)
            if stream is not None:
                try:
                    if stream.is_active():
                        stream.stop_stream()
                    stream.close()
                except Exception:
                    pass
            return None

    def transcribe_audio(self, audio_data: bytes, **kwargs) -> Optional[str]:
        """Transcribe raw PCM audio bytes (16-bit mono at sample_rate)."""
        if not audio_data:
            return None

        if not self._local_active:
            try:
                text = wyoming_transcribe_pcm(
                    self.wyoming_uri,
                    audio_data,
                    rate=self.sample_rate,
                    width=2,
                    channels=self.channels,
                    language=self.language,
                    timeout=self.wyoming_timeout,
                ).strip()
                self._wyoming_error = None
                self.logger.info("Wyoming transcription successful: %d chars", len(text))
                return text if text else None
            except WyomingSttError as e:
                self._wyoming_error = str(e)
                self.logger.error("Wyoming transcription failed: %s", e)
                if not self.fallback_to_local:
                    return None
                self._activate_local()

        if self.model is None:
            self._load_model()
        if self.model is None:
            self.logger.error("Transcription skipped: Whisper model not loaded")
            return None

        try:
            audio_np = (
                np.frombuffer(audio_data, dtype=np.int16).astype(np.float32) / 32768.0
            )
            use_vad = self.config["advanced"].get("vad_filter", True)
            segments, _info = self.model.transcribe(
                audio_np,
                language=self.language,
                beam_size=self.beam_size,
                vad_filter=use_vad,
                **kwargs,
            )
            text = " ".join(segment.text for segment in segments).strip()
            self.logger.info("Transcription successful: %d chars", len(text))
            return text if text else None
        except Exception as e:
            if self._fallback_to_cpu(e, "transcription"):
                self._load_model()
                if self.model is not None:
                    return self.transcribe_audio(audio_data, **kwargs)
            self.logger.error("Transcription error: %s", e)
            return None
    
    def transcribe_once(
        self, 
        timeout: Optional[int] = None,
        **kwargs
    ) -> Optional[str]:
        """
        Transcribe a single speech utterance
        
        Args:
            timeout: Seconds to wait for speech to start
            **kwargs: Additional arguments for transcription
            
        Returns:
            Transcribed text or None if failed
        """
        self.logger.debug("Starting single transcription...")
        print("\n[LISTENING]")
        
        # Load model if not already loaded
        if self.model is None:
            self._load_model()
        
        audio_data = self._record_audio(timeout)
        
        if audio_data is None:
            self.logger.warning("_record_audio returned None - no audio recorded")
            print("[TIMEOUT] No speech detected")
            return None
        
        self.logger.debug(f"Audio recorded: {len(audio_data)} bytes")
            
        print("[TRANSCRIBING]", end="", flush=True)
        text = self.transcribe_audio(audio_data, **kwargs)
        if text:
            print("\r[TRANSCRIBED]                ")
        else:
            print("\r[NO TEXT]                    ")
        return text

    def transcribe_once_with_audio(
        self,
        timeout: Optional[int] = None,
        **kwargs,
    ) -> tuple[Optional[str], Optional[bytes]]:
        """Record once and return (transcript text, raw PCM bytes) for speaker ID."""
        if self.model is None:
            self._load_model()
        audio_data = self._record_audio(timeout)
        if audio_data is None:
            return None, None
        text = self.transcribe_audio(audio_data, **kwargs)
        return text, audio_data

    def transcribe_continuous(
        self,
        on_transcription: Optional[Callable[[str], None]] = None,
        stop_phrase: str = "stop listening",
        timeout: Optional[int] = None,
        **kwargs
    ):
        """
        Continuously transcribe speech until stop phrase is detected
        
        Args:
            on_transcription: Callback function called with each transcription
            stop_phrase: Phrase to stop listening (case-insensitive)
            timeout: Seconds to wait for speech to start
            **kwargs: Additional arguments for transcription
        """
        if not self._calibrated:
            self.calibrate_microphone()
            
        self.logger.info("Starting continuous transcription...")
        print(f"\nStarting continuous transcription...")
        print(f"TIP: Say '{stop_phrase}' to stop\n")
        
        try:
            while True:
                text = self.transcribe_once(timeout, **kwargs)
                
                if text:
                    print(f"\n>> {text}")
                    
                    # Check for stop phrase
                    if stop_phrase.lower() in text.lower():
                        self.logger.info("Stop phrase detected")
                        print(f"\n[STOP] Stop phrase detected. Ending transcription.")
                        break
                        
                    # Call callback if provided
                    if on_transcription:
                        try:
                            on_transcription(text)
                        except Exception as e:
                            self.logger.error(f"Callback error: {e}")
                            print(f"[ERROR] Callback error: {e}")
                        
        except KeyboardInterrupt:
            self.logger.info("Transcription stopped by user")
            print("\n\n[STOPPED] Transcription stopped by user")
        finally:
            self.cleanup()
    
    def cleanup(self):
        """Clean up audio resources"""
        self.logger.info("Cleaning up resources...")
        if self._audio is not None:
            try:
                self._audio.terminate()
                self._audio = None
                self.logger.debug("PyAudio terminated successfully")
            except Exception as e:
                self.logger.error(f"Error terminating PyAudio: {e}")


def main():
    """Main function for testing the transcriber"""
    print("=" * 60)
    print("Whisper Speech Transcriber (GPU Accelerated - Production)")
    print("=" * 60)
    
    # Check for CUDA
    if torch.cuda.is_available():
        print(f"[CUDA] Available: {torch.cuda.get_device_name(0)}")
    else:
        print("[INFO] Running on CPU (CUDA not available)")
    
    # Choose mode
    print("\nSelect mode:")
    print("1. Single transcription")
    print("2. Continuous transcription")
    
    try:
        choice = input("\nEnter choice (1 or 2): ").strip()
    except KeyboardInterrupt:
        print("\n\nExiting...")
        return
    
    # Initialize transcriber
    transcriber = WhisperTranscriber()
    
    if choice == "1":
        # Single transcription
        print("\n" + "=" * 60)
        result = transcriber.transcribe_once()
        if result:
            print(f"\n[SUCCESS] Final transcription: {result}")
        else:
            print("\n[FAIL] No transcription available")
            
    elif choice == "2":
        # Continuous transcription
        print("\n" + "=" * 60)
        transcriber.transcribe_continuous()
        
    else:
        print("Invalid choice!")
        
    print("\n" + "=" * 60)
    print("Done!")
    print("=" * 60)


if __name__ == "__main__":
    main()
