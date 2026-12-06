"""
Unit tests for WhisperTranscriber
Run with: pytest test_whisper_transcriber.py -v
"""

import pytest
import numpy as np
from unittest.mock import Mock, patch, MagicMock
import yaml
import logging


class TestWhisperTranscriber:
    """Test suite for WhisperTranscriber class"""
    
    @pytest.fixture
    def mock_config(self, tmp_path):
        """Create a temporary config file"""
        config = {
            'model': {'name': 'tiny', 'device': 'cpu', 'compute_type': 'int8',
                     'device_fallback': 'cpu', 'language': 'en', 'beam_size': 5, 'preload': False},
            'audio': {'sample_rate': 16000, 'energy_threshold': 300, 
                     'silence_duration': 0.8, 'dynamic_silence': False,
                     'timeout': 10, 'phrase_time_limit': 30, 'calibration_duration': 2},
            'performance': {'cpu_fallback': True, 'max_retries': 2},
            'logging': {'enabled': False, 'level': 'INFO'},
            'hotkey': {'combination': 'ctrl+alt'},
            'typing': {'interval': 0.01},
            'advanced': {'vad_filter': True}
        }
        
        config_path = tmp_path / "test_config.yaml"
        with open(config_path, 'w') as f:
            yaml.dump(config, f)
        
        return str(config_path)
    
    @pytest.fixture
    def transcriber(self, mock_config):
        """Create a transcriber instance with mocked config"""
        with patch('whisper_transcriber.WhisperModel'):
            from whisper_transcriber import WhisperTranscriber
            return WhisperTranscriber(config_path=mock_config, preload=False)
    
    def test_initialization(self, transcriber):
        """Test transcriber initialization"""
        assert transcriber.model_name == "tiny"
        assert transcriber.device == "cpu"
        assert transcriber.compute_type == "int8"
        assert transcriber.language == "en"
    
    def test_load_config(self, transcriber, mock_config):
        """Test configuration loading"""
        assert transcriber.config is not None
        assert 'model' in transcriber.config
        assert transcriber.config['model']['name'] == 'tiny'
    
    def test_load_config_missing_file(self):
        """Test default config when file is missing"""
        with patch('whisper_transcriber.WhisperModel'):
            from whisper_transcriber import WhisperTranscriber
            transcriber = WhisperTranscriber(config_path="nonexistent.yaml", preload=False)
            assert transcriber.config is not None
            assert 'model' in transcriber.config
    
    def test_get_audio_energy(self, transcriber):
        """Test audio energy calculation"""
        # Create test audio chunk
        audio_chunk = np.array([100, 200, -150, 50], dtype=np.int16).tobytes()
        energy = transcriber._get_audio_energy(audio_chunk)
        
        assert energy > 0
        assert isinstance(energy, (float, np.floating))
    
    @patch('whisper_transcriber.pyaudio.PyAudio')
    def test_calibrate_microphone(self, mock_pyaudio, transcriber):
        """Test microphone calibration"""
        # Mock audio stream
        mock_stream = MagicMock()
        mock_stream.read.return_value = np.random.randint(-1000, 1000, 1024, dtype=np.int16).tobytes()
        
        mock_audio_instance = MagicMock()
        mock_audio_instance.open.return_value = mock_stream
        mock_pyaudio.return_value = mock_audio_instance
        
        transcriber._audio = mock_audio_instance
        transcriber.calibrate_microphone(duration=1)
        
        assert transcriber._calibrated == True
        assert transcriber.energy_threshold >= 300
    
    @patch('whisper_transcriber.pyaudio.PyAudio')
    def test_record_audio_timeout(self, mock_pyaudio, transcriber):
        """Test audio recording with timeout"""
        # Mock audio stream that never detects speech
        mock_stream = MagicMock()
        mock_stream.read.return_value = np.zeros(1024, dtype=np.int16).tobytes()
        
        mock_audio_instance = MagicMock()
        mock_audio_instance.open.return_value = mock_stream
        mock_pyaudio.return_value = mock_audio_instance
        
        transcriber._audio = mock_audio_instance
        transcriber._calibrated = True
        transcriber.energy_threshold = 300
        
        result = transcriber._record_audio(timeout=1)
        assert result is None  # Should timeout
    
    @patch('whisper_transcriber.pyaudio.PyAudio')
    def test_record_audio_with_speech(self, mock_pyaudio, transcriber):
        """Test audio recording with speech detected"""
        # Mock audio stream with loud audio (simulating speech)
        mock_stream = MagicMock()
        loud_audio = np.random.randint(500, 1000, 1024, dtype=np.int16).tobytes()
        quiet_audio = np.zeros(1024, dtype=np.int16).tobytes()
        
        # Simulate speech followed by silence
        mock_stream.read.side_effect = [loud_audio] * 10 + [quiet_audio] * 20
        
        mock_audio_instance = MagicMock()
        mock_audio_instance.open.return_value = mock_stream
        mock_pyaudio.return_value = mock_audio_instance
        
        transcriber._audio = mock_audio_instance
        transcriber._calibrated = True
        transcriber.energy_threshold = 300
        transcriber.silence_duration = 0.5
        
        result = transcriber._record_audio(timeout=5)
        assert result is not None
        assert len(result) > 0
    
    @patch('whisper_transcriber.WhisperModel')
    def test_model_loading(self, mock_whisper_model, transcriber):
        """Test model loading"""
        transcriber._load_model()
        
        assert transcriber.model is not None
        mock_whisper_model.assert_called_once()
    
    @patch('whisper_transcriber.WhisperModel')
    def test_cpu_fallback_on_oom(self, mock_whisper_model, mock_config):
        """Test CPU fallback when GPU load fails (device_fallback=cpu)."""
        mock_whisper_model.side_effect = [
            RuntimeError("CUDA out of memory"),
            MagicMock(),
        ]

        from whisper_transcriber import WhisperTranscriber

        transcriber = WhisperTranscriber(config_path=mock_config, preload=False)
        transcriber.device = "cuda"
        transcriber.device_fallback_mode = "cpu"
        transcriber._load_model()

        assert transcriber.device == "cpu"
        assert transcriber.compute_type == "int8"
        assert transcriber._device_fallback_active is True
    
    def test_cleanup(self, transcriber):
        """Test cleanup method"""
        mock_audio = MagicMock()
        transcriber._audio = mock_audio
        
        transcriber.cleanup()
        
        mock_audio.terminate.assert_called_once()
        assert transcriber._audio is None
    
    @patch('whisper_transcriber.pyaudio.PyAudio')
    def test_microphone_failure_retry(self, mock_pyaudio, transcriber):
        """Test retry logic on microphone failure"""
        # First call fails, second succeeds
        mock_stream_success = MagicMock()
        mock_stream_success.read.return_value = np.random.randint(500, 1000, 1024, dtype=np.int16).tobytes()
        
        mock_audio_instance = MagicMock()
        # Simulate OSError on first open, success on second
        mock_audio_instance.open.side_effect = [
            OSError("Mic error"),
            mock_stream_success
        ]
        mock_pyaudio.return_value = mock_audio_instance
        
        transcriber._audio = mock_audio_instance
        transcriber._calibrated = True
        transcriber.max_retries = 2
        
        # Should handle the error gracefully with retry logic
        result = transcriber._record_audio(timeout=1)
        # May be None due to timeout or error, but shouldn't raise exception
        assert result is None or isinstance(result, bytes)


class TestConfigLoading:
    """Test configuration loading"""
    
    def test_yaml_parsing(self, tmp_path):
        """Test YAML config file parsing"""
        config_data = {
            'model': {'name': 'base'},
            'audio': {'sample_rate': 16000}
        }
        
        config_path = tmp_path / "test.yaml"
        with open(config_path, 'w') as f:
            yaml.dump(config_data, f)
        
        with open(config_path, 'r') as f:
            loaded = yaml.safe_load(f)
        
        assert loaded['model']['name'] == 'base'
        assert loaded['audio']['sample_rate'] == 16000


def test_numpy_audio_conversion():
    """Test audio data conversion"""
    # Create test audio
    audio_int16 = np.array([100, -200, 300, -400], dtype=np.int16)
    audio_bytes = audio_int16.tobytes()
    
    # Convert back
    recovered = np.frombuffer(audio_bytes, dtype=np.int16)
    
    assert np.array_equal(audio_int16, recovered)
    
    # Convert to float32 for whisper
    audio_float32 = recovered.astype(np.float32) / 32768.0
    assert audio_float32.dtype == np.float32
    assert audio_float32.min() >= -1.0
    assert audio_float32.max() <= 1.0


if __name__ == "__main__":
    pytest.main([__file__, "-v"])

