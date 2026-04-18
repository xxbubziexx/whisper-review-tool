"""
Standalone local model manager for the Review Tool dataset creation application.
Replaces the scanscribe_components.core.local_model_manager dependency.
"""

import os
import json
from pathlib import Path
from typing import Dict, List, Optional, Any


class LocalModelManager:
    """Manager for local Whisper models used in transcription."""

    def __init__(self, models_dir: str = "models"):
        self.models_dir = Path(models_dir)
        self.models_dir.mkdir(exist_ok=True)
        self.models_config_file = self.models_dir / "models.json"

        # Default model configurations
        self.default_models = {
            "openai/whisper-small": {
                "type": "huggingface",
                "size": "small",
                "description": "OpenAI Whisper Small (HuggingFace)"
            },
            "openai/whisper-base": {
                "type": "huggingface",
                "size": "base",
                "description": "OpenAI Whisper Base (HuggingFace)"
            },
            "openai/whisper-medium": {
                "type": "huggingface",
                "size": "medium",
                "description": "OpenAI Whisper Medium (HuggingFace)"
            },
            "openai/whisper-large": {
                "type": "huggingface",
                "size": "large",
                "description": "OpenAI Whisper Large (HuggingFace)"
            }
        }

        self._available_models = {}
        self.load_models_config()

    def load_models_config(self):
        """Load the models configuration file."""
        if self.models_config_file.exists():
            try:
                with open(self.models_config_file, 'r', encoding='utf-8') as f:
                    self._available_models = json.load(f)
            except Exception as e:
                print(f"Warning: Could not load models config: {e}")
                self._available_models = {}
        else:
            # Initialize with default models
            self._available_models = self.default_models.copy()

    def save_models_config(self):
        """Save the models configuration file."""
        try:
            with open(self.models_config_file, 'w', encoding='utf-8') as f:
                json.dump(self._available_models, f, indent=2, ensure_ascii=False)
        except Exception as e:
            print(f"Warning: Could not save models config: {e}")

    @property
    def available_models(self) -> Dict[str, Dict[str, Any]]:
        """Get all available models."""
        return self._available_models

    def add_model(self, model_name: str, model_path: str, model_type: str = "local", description: str = ""):
        """Add a new model to the manager."""
        model_info = {
            "path": model_path,
            "type": model_type,
            "description": description,
            "size": "unknown"
        }

        if model_type == "huggingface":
            model_info["path"] = model_name

        self._available_models[model_name] = model_info
        self.save_models_config()

    def remove_model(self, model_name: str) -> bool:
        """Remove a model from the manager."""
        if model_name in self._available_models:
            del self._available_models[model_name]
            self.save_models_config()
            return True
        return False

    def get_model_info(self, model_name: str) -> Optional[Dict[str, Any]]:
        """Get information about a specific model."""
        return self._available_models.get(model_name)

    def is_model_available(self, model_name: str) -> bool:
        """Check if a model is available."""
        return model_name in self._available_models

    def get_local_models(self) -> Dict[str, Dict[str, Any]]:
        """Get only local models (not HuggingFace)."""
        return {
            name: info for name, info in self._available_models.items()
            if info.get("type") == "local"
        }

    def get_huggingface_models(self) -> Dict[str, Dict[str, Any]]:
        """Get only HuggingFace models."""
        return {
            name: info for name, info in self._available_models.items()
            if info.get("type") == "huggingface"
        }

    def scan_for_models(self) -> List[str]:
        """Scan the models directory for new local models."""
        new_models = []

        if not self.models_dir.exists():
            return new_models

        # Look for model directories or files
        for item in self.models_dir.iterdir():
            if item.is_dir():
                model_name = item.name
                model_path = str(item)

                if model_name not in self._available_models:
                    # Try to determine if this is a valid model
                    if self._validate_model_directory(model_path):
                        self.add_model(
                            model_name,
                            model_path,
                            "local",
                            f"Local Whisper model: {model_name}"
                        )
                        new_models.append(model_name)

        return new_models

    def _validate_model_directory(self, model_path: str) -> bool:
        """Validate if a directory contains a valid Whisper model."""
        model_dir = Path(model_path)

        # Look for common Whisper model files
        required_files = [
            "config.json",
            "model.safetensors",
            "pytorch_model.bin",
            "tokenizer.json",
            "preprocessor_config.json"
        ]

        # Check if any of the required files exist
        for file_name in required_files:
            if (model_dir / file_name).exists():
                return True

        # Also check for common patterns
        config_files = list(model_dir.glob("*.json"))
        model_files = list(model_dir.glob("*.bin")) + list(model_dir.glob("*.safetensors"))

        return len(config_files) > 0 and len(model_files) > 0

    def get_latest_finetuned_model(self) -> Optional[str]:
        """Get the most recently fine-tuned model if available."""
        local_models = self.get_local_models()

        if not local_models:
            return None

        # Look for models that might be fine-tuned versions
        finetuned_candidates = []

        for model_name, model_info in local_models.items():
            # Look for patterns that suggest this is a fine-tuned model
            if any(keyword in model_name.lower() for keyword in ["finetune", "tuned", "v2", "v3", "custom"]):
                finetuned_candidates.append((model_name, model_info))

        if finetuned_candidates:
            # Return the first fine-tuned model found (could be enhanced to find the latest)
            return finetuned_candidates[0][0]

        # If no obvious fine-tuned models, return the first local model
        return next(iter(local_models.keys())) if local_models else None

    def get_model_display_name(self, model_name: str) -> str:
        """Get a display-friendly name for a model."""
        if model_name in self._available_models:
            model_info = self._available_models[model_name]
            model_type = model_info.get("type", "unknown")

            if model_type == "local":
                return f"🤖 {model_name} (Local)"
            elif model_type == "huggingface":
                size = model_info.get("size", "unknown")
                return f"🌐 Whisper {size.title()} (HuggingFace)"

        return f"❓ {model_name} (Unknown)"
