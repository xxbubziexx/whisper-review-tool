"""
Standalone utility functions for the Review Tool dataset creation application.
"""

import glob
import os
import shutil
from pathlib import Path
from typing import List, Optional, Tuple

from PySide6.QtWidgets import QFileDialog, QWidget

from constants import SUPPORTED_AUDIO_EXTENSIONS


def browse_directory(parent: QWidget, title: str, default_path: str = "") -> Optional[str]:
    """Browse for a directory using QFileDialog."""
    directory = QFileDialog.getExistingDirectory(
        parent,
        title,
        default_path if default_path else os.getcwd()
    )
    return directory if directory else None


def browse_save_file(parent: QWidget, title: str, default_path: str = "", file_filter: str = "") -> Optional[str]:
    """Browse for a save file location using QFileDialog."""
    file_path, _ = QFileDialog.getSaveFileName(
        parent,
        title,
        default_path if default_path else os.getcwd(),
        file_filter
    )
    return file_path if file_path else None


def normalize_filename(path_or_name: str) -> str:
    """Keep only letters, digits, and extension. Remove spaces, -, _, #, and other special chars."""
    p = Path(path_or_name)
    stem = p.stem
    ext = p.suffix
    kept = "".join(c for c in stem if c.isalnum())
    stem = kept if kept else "file"
    return stem + ext


def get_audio_files(directory: str) -> List[Path]:
    """Get all audio files from a directory."""
    audio_files: List[Path] = []
    if not os.path.exists(directory):
        return audio_files

    patterns = [f"*{ext}" for ext in SUPPORTED_AUDIO_EXTENSIONS]
    for pattern in patterns:
        audio_files.extend(Path(directory).glob(pattern))

    # Sort by modification time (newest first)
    audio_files.sort(key=lambda x: x.stat().st_mtime, reverse=True)
    return audio_files


def move_audio_file(source_path: str, target_directory: str) -> Tuple[bool, str, Optional[str]]:
    """Move an audio file to a target directory. Returns (success, message, target_path)."""
    try:
        source = Path(source_path)
        target_dir = Path(target_directory)

        if not source.exists():
            return False, f"Source file does not exist: {source_path}", None

        if not target_dir.exists():
            target_dir.mkdir(parents=True, exist_ok=True)

        normalized_name = normalize_filename(source.name)
        target_path = target_dir / normalized_name

        # Handle file conflicts by adding counter
        counter = 1
        norm_stem = Path(normalized_name).stem
        norm_suffix = Path(normalized_name).suffix
        while target_path.exists():
            target_path = target_dir / f"{norm_stem}_{counter}{norm_suffix}"
            counter += 1

        try:
            shutil.move(str(source), str(target_path))
        except OSError:
            # Fallback: copy then remove (handles files held open on Windows)
            shutil.copy2(str(source), str(target_path))
            try:
                source.unlink()
            except OSError as e2:
                return False, f"Copied but could not remove original: {e2}", str(target_path)
        return True, f"Moved {source.name} -> {target_path.name}", str(target_path)

    except Exception as e:
        return False, f"Error moving file: {str(e)}", None


def validate_audio_file(file_path: str) -> Tuple[bool, str]:
    """Validate if a file is a proper audio file."""
    try:
        from pydub import AudioSegment

        audio = AudioSegment.from_file(file_path)

        # Check basic properties
        if len(audio) == 0:
            return False, "Audio file is empty"

        if audio.duration_seconds == 0:
            return False, "Audio file has zero duration"

        # Check sample rate and channels
        sample_rate = audio.frame_rate
        channels = audio.channels

        return True, f"Valid audio: {sample_rate}Hz, {channels}ch, {audio.duration_seconds:.1f}s"

    except Exception as e:
        return False, f"Invalid audio file: {str(e)}"


def format_duration(seconds: float) -> str:
    """Format duration in seconds to a readable string."""
    minutes = int(seconds // 60)
    seconds = int(seconds % 60)
    return f"{minutes}:{seconds:02d}"
