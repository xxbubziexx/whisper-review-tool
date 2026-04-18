"""
Standalone configuration manager for the Review Tool dataset creation application.
"""

import json
import logging
from pathlib import Path
from typing import Any, Dict, Optional

from constants import (
    DEFAULT_MODEL,
    DEFAULT_CSV_FILENAME,
    DEFAULT_AUDIO_INPUT_DIR,
    DEFAULT_AUDIO_OUTPUT_DIR,
)

logger = logging.getLogger(__name__)

DEFAULT_CONFIG = {
    "ReviewTool": {
        "model": DEFAULT_MODEL,
        "input_dir": str(DEFAULT_AUDIO_INPUT_DIR),
        "output_dir": str(DEFAULT_AUDIO_OUTPUT_DIR),
        "csv_file": DEFAULT_CSV_FILENAME,
        "include_timestamps": False,
        "model_history": "openai/whisper-small|openai/whisper-base|openai/whisper-medium",
    },
    "TrainingData": {
        "output_format": "whisper_finetune",
        "include_timestamps": False,
    },
}


class ConfigManager:
    """Configuration manager for the Review Tool with batch save support."""

    def __init__(self, config_file: str = "review_tool_config.json"):
        self.config_file = config_file
        self.config_dir = Path.home() / ".review_tool"
        self.config_dir.mkdir(exist_ok=True)
        self.full_config_path = self.config_dir / config_file
        self._config: Dict[str, Dict[str, Any]] = {}
        self._dirty = False
        self.load_config()

    def load_config(self) -> None:
        """Load configuration from file."""
        if self.full_config_path.exists():
            try:
                with open(self.full_config_path, "r", encoding="utf-8") as f:
                    loaded = json.load(f)
                self._config = self._merge_with_defaults(loaded)
            except (json.JSONDecodeError, OSError) as e:
                logger.warning("Could not load config: %s. Using defaults.", e)
                self._config = {k: v.copy() for k, v in DEFAULT_CONFIG.items()}
        else:
            self._config = {k: v.copy() for k, v in DEFAULT_CONFIG.items()}

    def _merge_with_defaults(self, loaded: Dict) -> Dict:
        """Merge loaded config with defaults. Migrates old keys (e.g. audio_dir -> input_dir)."""
        rt = loaded.get("ReviewTool", {})
        if "audio_dir" in rt and "input_dir" not in rt:
            rt = {**rt, "input_dir": rt["audio_dir"]}
        if "show_timestamps" in rt and "include_timestamps" not in rt:
            rt = {**rt, "include_timestamps": rt["show_timestamps"]}
        loaded = {**loaded, "ReviewTool": rt}

        merged = {}
        for section, defaults in DEFAULT_CONFIG.items():
            section_data = loaded.get(section, {})
            merged[section] = {**defaults, **{k: v for k, v in section_data.items() if k in defaults}}
        return merged

    def save_config(self) -> None:
        """Save configuration to file."""
        if not self._dirty:
            return
        try:
            with open(self.full_config_path, "w", encoding="utf-8") as f:
                json.dump(self._config, f, indent=2, ensure_ascii=False)
            self._dirty = False
        except OSError as e:
            logger.warning("Could not save config: %s", e)

    def get_setting(self, section: str, key: str, default: Any = None) -> Any:
        """Get a setting value."""
        if section in self._config and key in self._config[section]:
            return self._config[section][key]
        return default

    def set_setting(self, section: str, key: str, value: Any) -> None:
        """Set a setting value. Marks config dirty; call save_config() to persist."""
        if section not in self._config:
            self._config[section] = {}
        self._config[section][key] = value
        self._dirty = True

    def get_section(self, section: str) -> Dict[str, Any]:
        """Get all settings for a section."""
        return self._config.get(section, {})

    def set_section(self, section: str, settings: Dict[str, Any]) -> None:
        """Set all settings for a section."""
        self._config[section] = settings
        self._dirty = True

    def reset_to_defaults(self) -> None:
        """Reset configuration to defaults."""
        self._config = {k: v.copy() for k, v in DEFAULT_CONFIG.items()}
        self._dirty = True
        self.save_config()

    def get_config_path(self) -> str:
        """Get the full path to the configuration file."""
        return str(self.full_config_path)
