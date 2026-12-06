import os
import sys
from typing import Dict, Any, Optional
import yaml

# Define default configuration
DEFAULT_CONFIG = {
    'transcription': {
        'backend': 'local',
        'wyoming_uri': 'tcp://localhost:10300',
        'wyoming_timeout_seconds': 30,
        'fallback_to_local': False,
    },
    'model': {
        'name': 'base.en', 
        'device': 'auto', 
        'device_index': 0,
        'compute_type': 'int8',
        'device_fallback': 'cpu',
        'language': 'en', 
        'beam_size': 5, 
        'preload': True
    },
    'audio': {
        'sample_rate': 16000, 
        'energy_threshold': 300, 
        'silence_duration': 0.8,
        'dynamic_silence': True, 
        'timeout': 10, 
        'phrase_time_limit': 30, 
        'calibration_duration': 2
    },
    'performance': {
        'cpu_fallback': True, 
        'max_retries': 2,
        'thread_timeout': 30
    },
    'logging': {
        'enabled': True, 
        'level': 'INFO', 
        'file': 'logs/whisper_transcriber.log', 
        'max_bytes': 10485760, 
        'backup_count': 3
    },
    'hotkey': {
        'combination': 'ctrl+alt', 
        'enabled': True, 
        'retry_attempts': 2
    },
    'typing': {
        'interval': 0.01, 
        'pause': 0.05, 
        'failsafe': True
    },
    'agent_window': {
        'enabled': True,
        'title_contains': 'My Agent App',
        'voice_prefix': '[voice]',
        'ensure_space': True,
    },
    'ipc': {
        'socket_path': '/tmp/whisperclone.sock',
        'cooldown_seconds': 1.0
    },
    'tray': {
        'enabled': True,
        'show_notifications': True,
        'start_minimized': False
    },
    'advanced': {
        'vad_filter': True,
        'suppress_errors': False,
        'auto_start': False
    },
    'wake_word': {
        'enabled': False,
        'phrase': 'hey mycroft',
        'model': 'hey_mycroft',
        'model_dir': 'models/openwakeword',
        'threshold': 0.5,
        'cooldown_seconds': 3.0,
        'post_detection_delay_ms': 400,
        'inference_framework': 'onnx',
    },
}

def get_project_root() -> str:
    """Get the absolute path to the project root directory"""
    # Assuming this file is in utils/config_loader.py, root is one level up
    current_dir = os.path.dirname(os.path.abspath(__file__))
    return os.path.dirname(current_dir)

def get_config_path(filename: str = "config.yaml") -> str:
    """Get absolute path to configuration file"""
    return os.path.join(get_project_root(), filename)

def merge_configs(default: Dict[str, Any], user: Dict[str, Any]) -> Dict[str, Any]:
    """Recursively merge user config into default config"""
    result = default.copy()
    for key, value in user.items():
        if key in result and isinstance(result[key], dict) and isinstance(value, dict):
            result[key] = merge_configs(result[key], value)
        else:
            result[key] = value
    return result

def load_config(config_path: Optional[str] = None) -> Dict[str, Any]:
    """
    Load configuration from YAML file and merge with defaults.
    
    Args:
        config_path: Optional path to config file. If None, looks for config.yaml in project root.
        
    Returns:
        Dict containing the configuration
    """
    if config_path is None:
        config_path = get_config_path()
        
    # Start with deep copy of defaults to avoid modifying the global constant
    config = merge_configs(DEFAULT_CONFIG, {})
    
    if not os.path.exists(config_path):
        print(f"Warning: Config file not found at {config_path}. Using defaults.")
        return config
        
    try:
        with open(config_path, 'r', encoding='utf-8') as f:
            user_config = yaml.safe_load(f)
            
        if user_config and isinstance(user_config, dict):
            config = merge_configs(config, user_config)
        else:
            print(f"Warning: Config file at {config_path} is empty or invalid. Using defaults.")
            
    except Exception as e:
        print(f"Error loading config file {config_path}: {e}. Using defaults.")
        
    return config
