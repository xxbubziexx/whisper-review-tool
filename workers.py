"""
Worker thread classes for the Dataset Review Tool.
Handles transcription and audio playback operations in background threads.
"""

import os
import platform
import shutil
import subprocess
from pathlib import Path
from typing import Optional

from constants import DEFAULT_CHUNK_LENGTH_SECONDS, DEFAULT_STRIDE_LENGTH_SECONDS, DEFAULT_BATCH_SIZE

try:
    import torch
    TORCH_AVAILABLE = True
except ImportError:
    TORCH_AVAILABLE = False
    torch = None

import librosa
import numpy as np
from transformers import pipeline
from pydub import AudioSegment

from PySide6.QtCore import QObject, Signal, QThread, Slot
from model_manager import LocalModelManager


class DatasetCreationWorker(QObject):
    """Worker that loads the model once and transcribes multiple files per session."""

    finished = Signal()
    transcription_finished = Signal(str, str, float)  # transcription, file_path, duration
    model_loaded = Signal(str)
    error_occurred = Signal(str)
    progress_update = Signal(int, str)

    def __init__(self, model_id: str, model_manager: LocalModelManager):
        super().__init__()
        self.model_id = model_id
        self.model_manager = model_manager
        self.transcriber = None
        self._device = None

    @Slot(str)
    def transcribe_file(self, audio_file: str):
        """Transcribe a single file. Loads model on first call, reuses for subsequent calls."""
        try:
            if self.transcriber is None:
                self.progress_update.emit(10, "Loading model...")
                self._device = "cuda:0" if (TORCH_AVAILABLE and torch.cuda.is_available()) else "cpu"
                if TORCH_AVAILABLE and torch.cuda.is_available():
                    print(f"[DatasetTool] Using GPU: {torch.cuda.get_device_name(0)}")
                else:
                    print("[DatasetTool] Using CPU")

                model_info = self.model_manager.get_model_info(self.model_id)
                if not model_info:
                    raise RuntimeError(f"Model '{self.model_id}' not found")

                model_type = model_info.get("type", "huggingface")
                if model_type == "local":
                    model_path = model_info.get("path")
                    if not model_path or not os.path.exists(model_path):
                        raise RuntimeError(f"Local model path not found: {model_path}")
                    self.transcriber = self._load_local_whisper_pipeline(model_path, self._device)
                else:
                    self.transcriber = self._load_huggingface_whisper_pipeline(self.model_id, self._device)

                self.progress_update.emit(30, "Model loaded, preprocessing audio...")
                self.model_loaded.emit(self.model_id)

            self.progress_update.emit(40, "Transcribing...")
            transcription, duration = self._transcribe_audio_file(audio_file)
            self.progress_update.emit(100, "Transcription complete")
            self.transcription_finished.emit(transcription, audio_file, duration)

        except OSError as e:
            if e.errno == 1455 or "paging file" in str(e).lower():
                self.error_occurred.emit(
                    f"Out of memory loading model: {e}\n\n"
                    "Try: (1) Increase Windows virtual memory, (2) Use whisper-small, or (3) Close other apps."
                )
            else:
                self.error_occurred.emit(f"Dataset creation error: {str(e)}")
        except Exception as e:
            self.error_occurred.emit(f"Dataset creation error: {str(e)}")
        finally:
            self.finished.emit()

    def release_model(self):
        """Release the model to free memory. Call when session ends."""
        self.transcriber = None

    def _load_local_whisper_pipeline(self, model_path: str, device: str):
        """Load local Whisper model with optimized settings."""
        print(f"[DatasetTool] Loading local model: {model_path}")

        # Prepare model kwargs: low_cpu_mem_usage reduces peak RAM (helps with "paging file too small")
        model_kwargs = {"low_cpu_mem_usage": True}
        try:
            import flash_attn
            model_kwargs["attn_implementation"] = "flash_attention_2"
            print("[DatasetTool] Using Flash Attention 2 for faster inference")
        except ImportError:
            pass

        pipeline_kwargs = {
            "chunk_length_s": DEFAULT_CHUNK_LENGTH_SECONDS,
            "return_timestamps": True,
            "batch_size": DEFAULT_BATCH_SIZE,
            "ignore_warning": True,
            "model_kwargs": model_kwargs,
        }

        if device.startswith("cuda") and TORCH_AVAILABLE:
            pipeline_kwargs["torch_dtype"] = torch.bfloat16
        elif TORCH_AVAILABLE:
            pipeline_kwargs["torch_dtype"] = torch.float32

        # Use forward slashes for local paths (avoids path issues on Windows)
        model_path_str = str(Path(model_path).resolve())

        return pipeline(
            "automatic-speech-recognition",
            model=model_path_str,
            device=device,
            **pipeline_kwargs
        )

    def _load_huggingface_whisper_pipeline(self, model_name: str, device: str):
        """Load HuggingFace Whisper model with optimized settings."""
        print(f"[DatasetTool] Loading HuggingFace model: {model_name}")

        model_kwargs = {"low_cpu_mem_usage": True}
        try:
            import flash_attn
            model_kwargs["attn_implementation"] = "flash_attention_2"
            print("[DatasetTool] Using Flash Attention 2 for faster inference")
        except ImportError:
            pass

        pipeline_kwargs = {
            "chunk_length_s": DEFAULT_CHUNK_LENGTH_SECONDS,
            "return_timestamps": True,
            "batch_size": DEFAULT_BATCH_SIZE,
            "ignore_warning": True,
            "model_kwargs": model_kwargs,
        }

        if device.startswith("cuda") and TORCH_AVAILABLE:
            pipeline_kwargs["torch_dtype"] = torch.bfloat16
        elif TORCH_AVAILABLE:
            pipeline_kwargs["torch_dtype"] = torch.float32

        return pipeline(
            "automatic-speech-recognition",
            model=model_name,
            device=device,
            **pipeline_kwargs
        )

    def _transcribe_audio_file(self, audio_file: str) -> tuple[str, float]:
        """Transcribe the audio file and return transcription and duration."""
        if not self.transcriber:
            raise RuntimeError("Transcriber not loaded")

        audio, duration, sr = self._preprocess_audio_for_training(audio_file)

        if audio is None:
            raise RuntimeError("Audio preprocessing failed")

        print(f"[DatasetTool] Transcribing {Path(audio_file).name} ({duration:.1f}s, {sr}Hz)...")

        # Pipeline accepts dict with sampling_rate so it can resample internally
        result = self.transcriber(
            {"array": audio, "sampling_rate": sr},
            return_timestamps=True,
            chunk_length_s=DEFAULT_CHUNK_LENGTH_SECONDS,
            stride_length_s=DEFAULT_STRIDE_LENGTH_SECONDS,
            batch_size=DEFAULT_BATCH_SIZE,
            ignore_warning=True,
        )

        transcription = result.get('text', '').strip()
        print(f"[DatasetTool] Transcription complete: {len(transcription)} characters")

        return transcription, duration

    def _preprocess_audio_for_training(self, file_path: str) -> tuple[Optional[np.ndarray], float, int]:
        """Load audio for transcription (no conversion). Returns (audio, duration, sample_rate)."""
        try:
            print(f"[DatasetTool] Loading audio: {file_path}")

            audio, sr = librosa.load(file_path, sr=None, mono=True, dtype=np.float32)
            sr = int(sr)

            if len(audio) == 0:
                print("[DatasetTool] Audio file is empty")
                return None, 0.0, sr

            duration = float(len(audio) / sr)
            print(f"[DatasetTool] Loaded audio: {duration:.1f}s duration, {sr}Hz")
            return audio, duration, sr

        except Exception as e:
            print(f"[DatasetTool] Audio load failed: {e}")
            return None, 0.0, 16000


class AudioPlaybackWorker(QObject):
    """Worker for audio playback operations."""

    finished = Signal()
    error = Signal(str)

    def __init__(self, file_path: str):
        super().__init__()
        self.file_path = file_path

    def _find_ffplay(self) -> str:
        """Find ffplay: bundled Include/ffmpeg, or system PATH."""
        script_dir = os.path.dirname(os.path.abspath(__file__))
        ext = ".exe" if platform.system() == "Windows" else ""
        bundled = Path(script_dir) / "Include" / "ffmpeg" / "bin" / f"ffplay{ext}"
        if bundled.exists():
            return str(bundled)
        path_ffplay = shutil.which("ffplay")
        if path_ffplay:
            return path_ffplay
        raise FileNotFoundError(
            "ffplay not found. Install ffmpeg (https://ffmpeg.org) or place it in Include/ffmpeg/bin/"
        )

    def run(self):
        """Play the audio file."""
        try:
            ffplay_path = self._find_ffplay()

            # Play the original file directly with ffplay
            print(f"[PlaybackWorker] Playing audio file: {self.file_path}")
            creationflags = getattr(subprocess, "CREATE_NO_WINDOW", 0)
            try:
                proc = subprocess.Popen([
                    ffplay_path, "-nodisp", "-autoexit", self.file_path
                ], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
                   creationflags=creationflags)

                proc.wait()
                print(f"[PlaybackWorker] Playback completed successfully")

            except FileNotFoundError:
                raise FileNotFoundError(f"Failed to execute ffplay at: {ffplay_path}. The executable may be corrupted or missing.")
            except Exception as e:
                raise RuntimeError(f"Error running ffplay: {str(e)}")

        except Exception as e:
            print(f"[PlaybackWorker] Error during playback: {str(e)}")
            self.error.emit(f"Playback error: {str(e)}")
        finally:
            self.finished.emit()
