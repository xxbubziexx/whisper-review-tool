"""
Constants and configuration for the Dataset Review Tool.
"""

import os
from pathlib import Path

# Application constants
APP_NAME = "Dataset Review Tool - Whisper AI Fine-tuning"
WINDOW_SIZE = (1400, 900)
WINDOW_POSITION = (100, 100)

# Directory structure
DEFAULT_BASE_DIR = Path("dataset_review")
DEFAULT_AUDIO_INPUT_DIR = DEFAULT_BASE_DIR / "audio_to_process"
DEFAULT_AUDIO_OUTPUT_DIR = DEFAULT_BASE_DIR / "training_audio"
DEFAULT_PROCESSED_DIR = DEFAULT_BASE_DIR / "processed_audio"
DEFAULT_DELETED_DIR = DEFAULT_BASE_DIR / "deleted_audio_files"
DEFAULT_SKIPPED_DIR = DEFAULT_BASE_DIR / "skipped_for_later"

# File formats and extensions
SUPPORTED_AUDIO_EXTENSIONS = ['.mp3', '.wav', '.flac', '.m4a', '.ogg', '.aac']
DEFAULT_CSV_FILENAME = "training_dataset.csv"

# Model configuration
DEFAULT_MODEL = "openai/whisper-small"
SUPPORTED_MODELS = [
    "openai/whisper-small",
    "openai/whisper-base",
    "openai/whisper-medium",
    "openai/whisper-large"
]

# UI Configuration
DEFAULT_FONT_SIZE = 10
DEFAULT_FONT_SIZE_LARGE = 11
DEFAULT_FONT_SIZE_XLARGE = 15
DEFAULT_FONT_FAMILY = "'Segoe UI', Arial, sans-serif"

# Thread timeout settings (milliseconds)
THREAD_TIMEOUT_MS = 2000


# Color scheme
COLOR_PRIMARY = "#4a90e2"
COLOR_SUCCESS = "#4CAF50"
COLOR_ERROR = "#f44336"
COLOR_WARNING = "#ff9800"
COLOR_BACKGROUND = "#2d2d2d"
COLOR_SURFACE = "#363636"
COLOR_TEXT = "#ffffff"
COLOR_TEXT_MUTED = "#cccccc"
COLOR_BORDER = "#555555"

# File size limits (MB)
MAX_AUDIO_FILE_SIZE_MB = 100

# Batch processing settings
DEFAULT_BATCH_SIZE = 8
DEFAULT_CHUNK_LENGTH_SECONDS = 30
DEFAULT_STRIDE_LENGTH_SECONDS = 5
