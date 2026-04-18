"""
Review Tool Module for ScanScribe
Handles audio file review, transcription, and data management for fine-tuning.
"""

import os
import csv

from pathlib import Path
from datetime import datetime
from typing import Optional, Callable

import torch
import librosa
import numpy as np

# Required dependencies
from transformers import pipeline
from pydub import AudioSegment



# Import standalone modules
from config_manager import ConfigManager
from utils import (
    browse_directory, browse_save_file,
    get_audio_files, move_audio_file
)

# Configure ffmpeg path for audio playback
import os
ffmpeg_path = os.path.join(os.path.dirname(__file__), "Include", "ffmpeg", "bin")
if os.path.exists(ffmpeg_path):
    os.environ["PATH"] = ffmpeg_path + os.pathsep + os.environ["PATH"]
from PySide6.QtWidgets import (
    QWidget, QVBoxLayout, QHBoxLayout, QLabel, QPushButton, 
    QTextEdit, QComboBox, QLineEdit, QMessageBox,
    QGroupBox, QFormLayout, QSplitter, QScrollArea
)
from PySide6.QtCore import Qt, Signal, QThread, QObject


class ReviewWorker(QObject):
    """Worker thread for review operations."""
    
    session_finished = Signal()
    error_occurred = Signal(str)
    model_loaded = Signal(str)  # Signal when model is successfully loaded
    
    def __init__(self, audio_dir: str, model_id: str):
        super().__init__()
        self.audio_dir = audio_dir
        self.model_id = model_id
        self.transcriber = None
        
        # Initialize local model manager with proper models directory
        try:
            from model_manager import LocalModelManager
            # Use the same models directory structure as the web version
            from pathlib import Path
            project_root = Path(__file__).resolve().parent.parent.parent
            models_dir = project_root / "models"
            self.model_manager = LocalModelManager(models_dir=str(models_dir))
        except ImportError:
            self.model_manager = None
        
    def run(self):
        """Run the review process."""
        try:
            # Load transcriber using local model manager logic
            device = "cuda:0" if torch.cuda.is_available() else "cpu"
            
            # Try to load the selected model only (no fallback)
            pipeline_loaded = False
            
            try:
                # Check if this is a local model
                if self.model_manager and self.model_id in self.model_manager.available_models:
                    # Local model - use the enhanced model manager
                    self.transcriber = self._load_local_whisper_pipeline(self.model_id, device)
                    pipeline_loaded = True
                    actual_model = self.model_id
                else:
                    # HuggingFace model or custom path - try direct loading with optimizations
                    self.transcriber = self._load_huggingface_whisper_pipeline(self.model_id, device)
                    pipeline_loaded = True
                    actual_model = self.model_id
                    
            except Exception as e:
                # No fallback: propagate a clear error
                raise RuntimeError(f"Failed to load model '{self.model_id}': {e}")
            
            if not pipeline_loaded:
                raise RuntimeError("Failed to load any Whisper model")
            
            # Emit model loaded signal with the actual model name
            self.model_loaded.emit(actual_model)
            self.session_finished.emit()
            
        except Exception as e:
            self.error_occurred.emit(f"Error loading model: {str(e)}")
    
    def _load_local_whisper_pipeline(self, model_name: str, device: str):
        """Load local Whisper model with optimized settings."""
        print(f"[ReviewTool] Loading local model: {model_name}")
        
        # Import torch for dtype settings
        import torch
        
        model_path = os.path.join(self.model_manager.models_dir, model_name)
        
        # Prepare model kwargs with Flash Attention 2 if available
        model_kwargs = {}
        try:
            import flash_attn
            model_kwargs["attn_implementation"] = "flash_attention_2"
            print(f"[ReviewTool] Using Flash Attention 2 for faster inference")
        except ImportError:
            print(f"[ReviewTool] Flash Attention 2 not available, using default attention")
        
        # Configure pipeline with optimized settings
        pipeline_kwargs = {
            "chunk_length_s": 30,
            "return_timestamps": True,
            "batch_size": 8,
            "ignore_warning": True  # Suppress chunking experimental warning
        }
        
        if device.startswith("cuda"):
            pipeline_kwargs.update({
                "torch_dtype": torch.bfloat16,
                "model_kwargs": model_kwargs
            })
        else:
            pipeline_kwargs.update({
                "torch_dtype": torch.float32,
                "model_kwargs": model_kwargs
            })
        
        return pipeline(
            "automatic-speech-recognition",
            model=model_path,
            device=device,
            **pipeline_kwargs
        )
    
    def _load_huggingface_whisper_pipeline(self, model_name: str, device: str):
        """Load HuggingFace Whisper model with optimized settings."""
        print(f"[ReviewTool] Loading HuggingFace model: {model_name}")
        
        # Import torch for dtype settings
        import torch
        
        # Prepare model kwargs with Flash Attention 2 if available
        model_kwargs = {}
        try:
            import flash_attn
            model_kwargs["attn_implementation"] = "flash_attention_2"
            print(f"[ReviewTool] Using Flash Attention 2 for faster inference")
        except ImportError:
            print(f"[ReviewTool] Flash Attention 2 not available, using default attention")
        
        # Configure pipeline with optimized settings
        pipeline_kwargs = {
            "chunk_length_s": 30,
            "return_timestamps": True,
            "batch_size": 8,
            "ignore_warning": True  # Suppress chunking experimental warning
        }
        
        if device.startswith("cuda"):
            pipeline_kwargs.update({
                "torch_dtype": torch.bfloat16,
                "model_kwargs": model_kwargs
            })
        else:
            pipeline_kwargs.update({
                "torch_dtype": torch.float32,
                "model_kwargs": model_kwargs
            })
        
        return pipeline(
            "automatic-speech-recognition",
            model=model_name,
            device=device,
            **pipeline_kwargs
        )
    
    def transcribe_file(self, file_path: str) -> str:
        """Transcribe a single file with enhanced audio preprocessing."""
        if not self.transcriber:
            return "Error: Transcriber not loaded"
        
        # Use enhanced audio preprocessing
        try:
            # Create a simple logging function for status updates
            def _log(message: str):
                print(f"[ReviewTool] {message}")
            
            # Apply enhanced audio preprocessing
            audio, audio_seconds = self._preprocess_audio_enhanced(file_path, _log)
            if audio is None:
                return "Error: Audio preprocessing failed"
            
            # Run optimized pipeline with enhanced settings
            _log("[transcribing] Starting transcription...")
            result = self.transcriber(
                audio, 
                return_timestamps=True,
                chunk_length_s=30,
                stride_length_s=5,
                batch_size=8,
                ignore_warning=True
            )
            transcript = result.get('text', '').strip()
            _log("[done] Transcription complete")
            
            return transcript
            
        except Exception as e:
            return f"Error: {str(e)}"
    
    def _preprocess_audio_enhanced(self, file_path: str, _log: Callable[[str], None]) -> tuple[Optional[np.ndarray], float]:
        """
        Enhanced audio preprocessing with validation, normalization, and quality checks.
        Returns (audio_array, duration_seconds) or (None, 0.0) if failed.
        """
        try:
            _log("[audio_check] Starting enhanced audio preprocessing...")
            
            # 1. Load audio with validation
            try:
                audio, sr = librosa.load(file_path, sr=16000, mono=True, dtype=np.float32)
                _log(f"[audio_check] Loaded audio: {len(audio)} samples @ {sr}Hz")
            except Exception as load_err:
                _log(f"[audio_error] Failed to load audio file: {load_err}")
                return None, 0.0
            
            # 2. Basic validation checks
            audio_seconds = float(len(audio) / 16000.0) if audio is not None else 0.0
            
            if len(audio) == 0:
                _log("[audio_error] Audio file is empty (0 samples)")
                return None, 0.0
            
            if np.all(audio == 0):
                _log("[audio_error] Audio contains only silence (all zeros)")
                return None, 0.0
            
            if np.any(np.isnan(audio)) or np.any(np.isinf(audio)):
                _log("[audio_error] Audio contains NaN or infinite values")
                return None, 0.0
            
            # 3. Signal quality analysis
            rms = librosa.feature.rms(y=audio)[0]
            mean_rms = np.mean(rms)
            max_amplitude = np.max(np.abs(audio))
            
            _log(f"[audio_check] RMS level: {mean_rms:.4f}, Peak: {max_amplitude:.4f}")
            
            # Check if audio is too quiet
            if mean_rms < 0.001:  # Very conservative threshold
                _log(f"[audio_warning] Audio may be too quiet (RMS: {mean_rms:.4f})")
            
            # Check for clipping
            clipping_threshold = 0.99
            clipped_samples = np.sum(np.abs(audio) > clipping_threshold)
            if clipped_samples > len(audio) * 0.01:  # More than 1% clipped
                clipping_percent = (clipped_samples / len(audio)) * 100
                _log(f"[audio_warning] Potential clipping detected: {clipping_percent:.1f}% of samples")
            
            # 4. Audio normalization for consistent levels
            try:
                # Normalize to prevent clipping while preserving dynamics
                if max_amplitude > 0:
                    # Gentle normalization - don't over-amplify quiet recordings
                    if max_amplitude < 0.1:  # Very quiet
                        normalize_factor = 0.3 / max_amplitude  # Boost to 30% of max
                        audio = audio * normalize_factor
                        _log(f"[audio_check] Applied gentle normalization (boost: {normalize_factor:.2f}x)")
                    elif max_amplitude > 0.95:  # Very loud, reduce slightly
                        normalize_factor = 0.9 / max_amplitude
                        audio = audio * normalize_factor
                        _log(f"[audio_check] Applied gentle normalization (reduce: {normalize_factor:.2f}x)")
                    else:
                        _log("[audio_check] Audio levels acceptable, no normalization needed")
                else:
                    _log("[audio_error] Audio has zero amplitude")
                    return None, 0.0
            except Exception as norm_err:
                _log(f"[audio_warning] Normalization failed: {norm_err}")
                # Continue with original audio
            
            # 5. Final validation
            if np.any(np.isnan(audio)) or np.any(np.isinf(audio)):
                _log("[audio_error] Audio corrupted during preprocessing")
                return None, 0.0
            
            _log(f"[audio_check] Preprocessing complete: {audio_seconds:.2f}s duration")
            return audio, audio_seconds
            
        except Exception as e:
            _log(f"[audio_error] Audio preprocessing failed: {e}")
            return None, 0.0
    



class AudioPlayer(QObject):
    """Audio playback manager."""
    
    playback_finished = Signal()
    error_occurred = Signal(str)
    
    def __init__(self):
        super().__init__()
        self.current_audio = None
        self.is_playing = False
        
    def play_audio(self, file_path: str) -> bool:
        """Play audio file by exporting to a temp mp3 and using ffplay."""
        import tempfile
        import subprocess
        from pydub import AudioSegment
        import os
        
        try:
            # Load the audio file (any format)
            audio = AudioSegment.from_file(file_path)
            # Create a unique temp mp3 file
            with tempfile.NamedTemporaryFile(suffix=".mp3", delete=False) as tmp:
                temp_file_path = tmp.name
            try:
                audio.export(temp_file_path, format="mp3")
                # Play with ffplay (must be installed and in PATH)
                creationflags = getattr(subprocess, "CREATE_NO_WINDOW", 0)
                proc = subprocess.Popen([
                    "ffplay", "-nodisp", "-autoexit", temp_file_path
                ], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, creationflags=creationflags)
                self.is_playing = True
                proc.wait()
                self.is_playing = False
                self.current_audio = None
                self.playback_finished.emit()
                return True
            finally:
                if os.path.exists(temp_file_path):
                    try:
                        os.remove(temp_file_path)
                    except Exception as e:
                        print(f"Warning: Could not remove temp file {temp_file_path}: {e}")
        except Exception as e:
            self.error_occurred.emit(f"Audio playback error: {str(e)}")
            return False
    
    def stop_audio(self):
        # No-op for ffplay, but method kept for interface compatibility
        pass


class PlaybackWorker(QObject):
    finished = Signal()
    error = Signal(str)

    def __init__(self, file_path, audio_player, parent=None):
        super().__init__(parent)
        self.file_path = file_path
        self.audio_player = audio_player

    def run(self):
        try:
            success = self.audio_player.play_audio(self.file_path)
            if not success:
                self.error.emit("Playback failed")
        except Exception as e:
            self.error.emit(str(e))
        self.finished.emit()


class TranscriptionWorker(QObject):
    finished = Signal(str)
    error = Signal(str)

    def __init__(self, file_path, review_worker, parent=None):
        super().__init__(parent)
        self.file_path = file_path
        self.review_worker = review_worker

    def run(self):
        try:
            transcription = self.review_worker.transcribe_file(self.file_path)
            self.finished.emit(transcription)
        except Exception as e:
            self.error.emit(str(e))


class ReviewTool(QWidget):
    """Review Tool widget with automatic session workflow."""
    
    session_started = Signal()
    session_finished = Signal()
    # Add signals to communicate with main GUI
    status_update = Signal(str)  # For general status updates
    model_status_update = Signal(str)  # For model status updates
    engine_status_update = Signal(str)  # For engine status updates
    
    CONFIG_FILE = "config.ini"
    CONFIG_SECTION = "ReviewTool"

    def __init__(self, config_manager, parent=None):
        super().__init__(parent)
        self.config_manager = config_manager
        
        # Session state
        self.session_active = False
        self.current_file_index = 0
        self.audio_files = []
        self.processed_files = set()
        
        # Workers
        self.review_worker = None
        self.review_thread = None
        self.audio_player = AudioPlayer()
        
        # Directories (now under Review_Tool)
        self.base_dir = Path("dataset_review")
        self.skipped_dir = self.base_dir / "skipped_for_later"
        self.processed_dir = self.base_dir / "processed_audio"
        self.deleted_dir = self.base_dir / "deleted_audio_files"
        
        # Create directories
        self.create_directories()
        
        self.setup_ui()
        self.load_user_settings()
        self.setup_connections()
        
    def create_directories(self):
        """Create necessary directories if they don't exist."""
        for directory in [self.skipped_dir, self.processed_dir, self.deleted_dir]:
            directory.mkdir(parents=True, exist_ok=True)
    
    def setup_ui(self):
        """Setup the user interface."""
        scroll_area = QScrollArea(self)
        scroll_area.setWidgetResizable(True)
        scroll_area.setStyleSheet("QScrollArea { background: #232323; border: none; } QScrollBar:vertical { background: #444; width: 12px; margin: 0px; border-radius: 6px; } QScrollBar::handle:vertical { background: #888; min-height: 20px; border-radius: 6px; } QScrollBar::add-line:vertical, QScrollBar::sub-line:vertical { height: 0; }")
        container = QWidget()
        layout = QVBoxLayout(container)
        layout.setSpacing(10)
        layout.setContentsMargins(15, 15, 15, 15)
        
        # Header
        header_label = QLabel("Review Tool - Automatic Session")
        header_label.setAlignment(Qt.AlignCenter)
        header_label.setStyleSheet("font-size: 18pt; font-weight: bold; margin: 10px; color: #fff;")
        layout.addWidget(header_label)
        
        # Add some spacing
        layout.addSpacing(10)
        
        # Session control
        session_group = QGroupBox("Session Control")
        session_group.setStyleSheet("QGroupBox { font-weight: bold; margin-top: 15px; padding-top: 10px; }")
        session_layout = QHBoxLayout(session_group)
        session_layout.setSpacing(10)
        session_layout.setContentsMargins(10, 15, 10, 10)
        
        self.start_session_button = QPushButton("🚀 Start Session")
        self.start_session_button.setStyleSheet("font-size: 12pt; padding: 10px; margin: 5px; background-color: #4CAF50;")
        self.start_session_button.clicked.connect(self.start_session)
        session_layout.addWidget(self.start_session_button)
        
        self.stop_session_button = QPushButton("⏹️ Stop Session")
        self.stop_session_button.setStyleSheet("font-size: 12pt; padding: 10px; margin: 5px; background-color: #f44336;")
        self.stop_session_button.clicked.connect(self.stop_session)
        self.stop_session_button.setEnabled(False)
        session_layout.addWidget(self.stop_session_button)
        
        layout.addWidget(session_group)
        
        # Add spacing between sections
        layout.addSpacing(5)
        
        # Configuration
        config_group = QGroupBox("Configuration")
        config_group.setStyleSheet("QGroupBox { font-weight: bold; margin-top: 15px; padding-top: 10px; }")
        config_layout = QFormLayout(config_group)
        config_layout.setSpacing(8)
        config_layout.setContentsMargins(10, 15, 10, 10)
        
        # Model selection
        self.model_combo = QComboBox()
        self.model_combo.setEditable(True)
        # Load model history from config if available
        model_history = []
        try:
            history_str = self.config_manager.get_setting(self.CONFIG_SECTION, 'model_history', '')
            if history_str:
                model_history = [m for m in history_str.split('|') if m.strip()]
        except:
            pass
            
        if not model_history:
            model_history = [
                "openai-whisper-small",
                "xxbubziexx-whisper-small-public-safety-v10",
                "openai/whisper-base",
                "openai/whisper-medium"
            ]
        
        # Add local models if available
        try:
            from model_manager import LocalModelManager
            local_model_manager = LocalModelManager()
            for model_name in local_model_manager.available_models.keys():
                if model_name != "silero-vad" and model_name not in model_history:
                    model_history.insert(0, model_name)  # Add local models at the top
        except ImportError:
            pass
        
        self.model_combo.addItems(model_history)
        
        # Set last used model if available
        try:
            last_model = self.config_manager.get_setting(self.CONFIG_SECTION, 'model', model_history[0] if model_history else "")
            self.model_combo.setCurrentText(last_model)
        except:
            if model_history:
                self.model_combo.setCurrentText(model_history[0])
        # Model selection with refresh button
        model_layout_row = QHBoxLayout()
        model_layout_row.addWidget(self.model_combo)
        
        self.refresh_models_button = QPushButton("🔄")
        self.refresh_models_button.setToolTip("Refresh local models")
        self.refresh_models_button.setMaximumWidth(40)
        self.refresh_models_button.clicked.connect(self.refresh_models)
        model_layout_row.addWidget(self.refresh_models_button)
        
        config_layout.addRow("Model:", model_layout_row)
        
        # Audio directory selection
        audio_layout_row = QHBoxLayout()
        self.audio_dir_edit = QLineEdit()
        self.audio_dir_edit.setPlaceholderText("Select audio directory...")
        self.audio_dir_edit.setText("audio_to_process")
        self.browse_audio_button = QPushButton("Browse...")
        self.browse_audio_button.clicked.connect(self.browse_audio_directory)
        audio_layout_row.addWidget(self.audio_dir_edit)
        audio_layout_row.addWidget(self.browse_audio_button)
        config_layout.addRow("Audio Directory:", audio_layout_row)
        
        # Processed Audio directory selection
        processed_audio_layout_row = QHBoxLayout()
        self.processed_audio_dir_edit = QLineEdit()
        self.processed_audio_dir_edit.setPlaceholderText("Select processed audio directory...")
        self.processed_audio_dir_edit.setText(str(self.processed_dir))
        self.browse_processed_audio_button = QPushButton("Browse...")
        self.browse_processed_audio_button.clicked.connect(self.browse_processed_audio_directory)
        processed_audio_layout_row.addWidget(self.processed_audio_dir_edit)
        processed_audio_layout_row.addWidget(self.browse_processed_audio_button)
        config_layout.addRow("Processed Audio Dir:", processed_audio_layout_row)

        # Output CSV file
        output_csv_layout_row = QHBoxLayout()
        self.output_csv_edit = QLineEdit()
        self.output_csv_edit.setPlaceholderText("Output CSV file...")
        self.output_csv_edit.setText("metadata.csv")
        self.browse_output_csv_button = QPushButton("Browse...")
        self.browse_output_csv_button.clicked.connect(self.browse_output_csv_file)
        output_csv_layout_row.addWidget(self.output_csv_edit)
        output_csv_layout_row.addWidget(self.browse_output_csv_button)
        config_layout.addRow("Output CSV:", output_csv_layout_row)
        
        layout.addWidget(config_group)
        
        # Add spacing between sections
        layout.addSpacing(5)
        
        # Progress display
        progress_group = QGroupBox("Progress")
        progress_group.setStyleSheet("QGroupBox { font-weight: bold; margin-top: 15px; padding-top: 10px; }")
        progress_layout = QVBoxLayout(progress_group)
        progress_layout.setSpacing(5)
        progress_layout.setContentsMargins(10, 15, 10, 10)
        
        self.progress_label = QLabel("Ready to start session")
        self.progress_label.setStyleSheet("font-weight: bold; color: #fff;")
        progress_layout.addWidget(self.progress_label)
        
        self.file_progress_label = QLabel("0 / 0 files")
        self.file_progress_label.setStyleSheet("color: #ccc;")
        progress_layout.addWidget(self.file_progress_label)
        
        layout.addWidget(progress_group)
        
        # Add spacing between sections
        layout.addSpacing(5)
        
        # Current file display
        current_group = QGroupBox("Current File")
        current_group.setStyleSheet("QGroupBox { font-weight: bold; margin-top: 15px; padding-top: 10px; }")
        current_layout = QVBoxLayout(current_group)
        current_layout.setSpacing(8)
        current_layout.setContentsMargins(10, 15, 10, 10)
        
        # Only two text boxes, no labels or extra text
        self.transcription_text = QTextEdit()
        self.transcription_text.setPlaceholderText("Transcription will appear here...")
        self.transcription_text.setMinimumHeight(80)
        
        self.edited_text = QTextEdit()
        self.edited_text.setPlaceholderText("Edit the transcription here...")
        self.edited_text.setMinimumHeight(80)
        
        splitter = QSplitter()
        splitter.setOrientation(Qt.Vertical)
        splitter.addWidget(self.transcription_text)
        splitter.addWidget(self.edited_text)
        splitter.setSizes([200, 200])
        current_layout.addWidget(splitter)
        current_layout.addStretch(1)
        
        layout.addWidget(current_group)
        
        # Add spacing between sections
        layout.addSpacing(5)
        
        # Action buttons
        action_group = QGroupBox("Actions")
        action_group.setStyleSheet("QGroupBox { font-weight: bold; margin-top: 15px; padding-top: 10px; }")
        action_layout = QHBoxLayout(action_group)
        action_layout.setSpacing(10)
        action_layout.setContentsMargins(10, 15, 10, 10)
        
        self.accept_button = QPushButton("✅ Accept")
        self.accept_button.clicked.connect(self.accept_transcription)
        self.accept_button.setEnabled(False)
        action_layout.addWidget(self.accept_button)
        
        self.no_speech_button = QPushButton("🔇 No Speech")
        self.no_speech_button.clicked.connect(self.mark_no_speech)
        self.no_speech_button.setEnabled(False)
        action_layout.addWidget(self.no_speech_button)
        
        self.replay_button = QPushButton("🔄 Replay")
        self.replay_button.clicked.connect(self.replay_audio)
        self.replay_button.setEnabled(False)
        action_layout.addWidget(self.replay_button)

        self.retry_button = QPushButton("♻️ Retry")
        self.retry_button.clicked.connect(self.retry_transcription)
        self.retry_button.setEnabled(False)
        action_layout.addWidget(self.retry_button)
        
        self.skip_button = QPushButton("⏩ Skip")
        self.skip_button.clicked.connect(self.skip_file)
        self.skip_button.setEnabled(False)
        action_layout.addWidget(self.skip_button)
        
        self.delete_button = QPushButton("🗑️ Delete")
        self.delete_button.clicked.connect(self.delete_file)
        self.delete_button.setEnabled(False)
        action_layout.addWidget(self.delete_button)
        

        
        layout.addWidget(action_group)
        
        # Status display
        self.status_display = QTextEdit()
        self.status_display.setMaximumHeight(150)
        self.status_display.setPlaceholderText("Status messages will appear here...")
        layout.addWidget(QLabel("Status:"))
        layout.addWidget(self.status_display)
        
        # Initially disable all controls except start session
        self.set_controls_enabled(False)
        scroll_area.setWidget(container)
        main_layout = QVBoxLayout(self)
        main_layout.addWidget(scroll_area)
        self.setLayout(main_layout)

    def setup_connections(self):
        """Setup signal connections."""
        self.audio_player.playback_finished.connect(self.on_playback_finished)
        self.audio_player.error_occurred.connect(self.on_audio_error)
        self.model_combo.currentIndexChanged.connect(self.on_model_changed)
        self.audio_dir_edit.textChanged.connect(self.on_audio_dir_changed)
        self.output_csv_edit.textChanged.connect(self.on_csv_file_changed)
        
        # Initial model refresh
        self.refresh_models()

    def refresh_models(self):
        """Refresh the list of available models."""
        try:
            from model_manager import LocalModelManager
            local_model_manager = LocalModelManager()
            
            # Get current selection
            current_model = self.model_combo.currentText()
            
            # Clear and repopulate with local models first
            self.model_combo.clear()
            
            # Add local models at the top
            local_models = []
            for model_name in local_model_manager.available_models.keys():
                if model_name != "silero-vad":
                    local_models.append(model_name)
            
            # Add HuggingFace models
            huggingface_models = [
                "openai/whisper-small",
                "openai/whisper-base", 
                "openai/whisper-medium"
            ]
            
            # Combine and add to combo
            all_models = local_models + huggingface_models
            self.model_combo.addItems(all_models)
            
            # Try to restore previous selection
            if current_model and current_model in all_models:
                self.model_combo.setCurrentText(current_model)
            elif local_models:
                # Default to first local model if available
                self.model_combo.setCurrentText(local_models[0])
            elif all_models:
                # Fallback to first available model
                self.model_combo.setCurrentText(all_models[0])
                
            self.status_display.append(f"🔄 Refreshed models: {len(local_models)} local, {len(huggingface_models)} HuggingFace")
            self.status_display.append(f"📋 Current selection: {self.model_combo.currentText()}")
            
        except ImportError:
            self.status_display.append("⚠️ Could not refresh models - local model manager not available")
        except Exception as e:
            self.status_display.append(f"❌ Error refreshing models: {e}")
    
    def show_current_model_status(self):
        """Show the current model selection status."""
        current_model = self.model_combo.currentText()
        
        if current_model.startswith("models/"):
            # Local model
            model_display = current_model.replace("models/", "").replace("\\", "/")
            self.status_display.append(f"🤖 Selected local model: {model_display}")
        elif "/" in current_model:
            # HuggingFace model
            model_display = current_model.split("/")[-1]
            self.status_display.append(f"🌐 Selected HuggingFace model: {model_display}")
        else:
            # Unknown format
            self.status_display.append(f"❓ Selected model: {current_model}")
        
        # Add additional status info
        self.status_display.append(f"📊 Model selection updated and saved")

    def set_controls_enabled(self, enabled: bool):
        """Enable or disable controls based on session state."""
        self.model_combo.setEnabled(not enabled)  # Disable during session
        self.audio_dir_edit.setEnabled(not enabled)
        self.browse_audio_button.setEnabled(not enabled)
        self.output_csv_edit.setEnabled(not enabled)
        
        # Action buttons
        self.accept_button.setEnabled(enabled)
        self.no_speech_button.setEnabled(enabled)
        self.replay_button.setEnabled(enabled)
        self.retry_button.setEnabled(enabled)
        self.skip_button.setEnabled(enabled)
        self.delete_button.setEnabled(enabled)
    
    def set_action_buttons_enabled(self, enabled: bool):
        self.accept_button.setEnabled(enabled)
        self.no_speech_button.setEnabled(enabled)
        self.replay_button.setEnabled(enabled)
        self.retry_button.setEnabled(enabled)
        self.skip_button.setEnabled(enabled)
        self.delete_button.setEnabled(enabled)

    def browse_audio_directory(self):
        """Browse for audio directory."""
        directory = browse_directory(
            self, "Select Audio Directory", 
            self.audio_dir_edit.text()
        )
        if directory:
            self.audio_dir_edit.setText(directory)
    
    def start_session(self):
        """Start the review session."""
        audio_dir = self.audio_dir_edit.text().strip()
        if not audio_dir or not os.path.exists(audio_dir):
            QMessageBox.warning(self, "Invalid Directory", "Please select a valid audio directory.")
            return
        
        # Load audio files using centralized utility
        self.audio_files = get_audio_files(audio_dir)
        if not self.audio_files:
            QMessageBox.warning(self, "No Files", "No audio files found in the selected directory.")
            return
        
        if not self.audio_files:
            QMessageBox.warning(self, "No Audio Files", "No supported audio files found.")
            return
        
        self.status_display.append(f"📁 Loaded {len(self.audio_files)} audio files")
        
        # Check if selected model is available
        model_id = self.model_combo.currentText()
        
        # Validate model selection
        try:
            from model_manager import LocalModelManager
            local_model_manager = LocalModelManager()
            
            # Check if this is a local model and if it's available
            if model_id in local_model_manager.available_models:
                self.status_display.append(f"🤖 Using local model: {model_id}")
            elif "/" in model_id:
                self.status_display.append(f"🌐 Using HuggingFace model: {model_id}")
            else:
                self.status_display.append(f"⚠️ Unknown model format: {model_id}")
                
        except ImportError:
            self.status_display.append("⚠️ Could not validate model - local model manager not available")
        
        # Start review worker
        self.review_worker = ReviewWorker(audio_dir, model_id)
        self.review_thread = QThread()
        self.review_worker.moveToThread(self.review_thread)
        
        self.review_thread.started.connect(self.review_worker.run)
        self.review_worker.model_loaded.connect(self.on_model_loaded)
        self.review_worker.session_finished.connect(self.on_session_ready)
        self.review_worker.error_occurred.connect(self.on_model_error)
        
        self.review_thread.start()
        
        # Update UI
        self.start_session_button.setEnabled(False)
        self.stop_session_button.setEnabled(True)
        self.session_active = True
        self.current_file_index = 0
        self.processed_files.clear()
        

        
        self.set_controls_enabled(False)  # Disable until model loads
        self.progress_label.setText(f"Loading model: {model_id}...")
        self.status_display.append(f"🔄 Starting model loading for: {model_id}")
        self.status_display.append(f"🚀 Session started with {len(self.audio_files)} files")
        self.update_file_progress()
        
        # Emit signals to update main GUI status
        self.engine_status_update.emit("Review Tool: Starting session...")
        self.model_status_update.emit(f"Loading: {model_id}")
        self.status_update.emit(f"Review session started with {len(self.audio_files)} files")
        
        # Emit session started signal immediately
        self.session_started.emit()
        
        self.save_user_settings()
    
    def on_model_loaded(self, model_name: str):
        """Handle model loading completion."""
        # Extract just the model name for display
        if model_name.startswith("models/"):
            # Local model - extract the model folder name
            model_display = model_name.replace("models/", "").replace("\\", "/")
        elif "/" in model_name:
            # HuggingFace model - extract the model name
            model_display = model_name.split("/")[-1]
        else:
            # Unknown format - use as is
            model_display = model_name
        
        self.status_display.append(f"✅ Model loaded successfully: {model_display}")
        self.progress_label.setText(f"Model loaded: {model_display}")
        
        # Update the model combo to show the actual loaded model
        if model_name not in [self.model_combo.itemText(i) for i in range(self.model_combo.count())]:
            self.model_combo.addItem(model_name)
        self.model_combo.setCurrentText(model_name)
        
        # Emit signals to update main GUI status
        self.model_status_update.emit(f"Review Tool: {model_display}")
        self.engine_status_update.emit("Review Tool: Model loaded, ready")
        self.status_update.emit(f"Review Tool model loaded: {model_display}")
    
    def on_session_ready(self):
        """Handle session ready after model loading."""
        self.progress_label.setText("Session active - processing files...")
        self.status_display.append("🎯 Session ready - starting file processing...")
        self.set_controls_enabled(True)
        
        # Emit signals to update main GUI status
        self.engine_status_update.emit("Review Tool: Active, processing files")
        self.status_update.emit("Review Tool session active")
        
        # Session is now ready and active
        # Note: session_started signal was already emitted in start_session
        
        self.process_next_file()
    
    def on_model_error(self, error: str):
        """Handle model loading error."""
        self.status_display.append(f"❌ {error}")
        
        # Emit signals to update main GUI status
        self.engine_status_update.emit("Review Tool: Error")
        self.model_status_update.emit("Review Tool: Model failed")
        self.status_update.emit(f"Review Tool error: {error}")
        
        # Emit session finished signal due to error
        self.session_finished.emit()
        
        self.stop_session()
        QMessageBox.critical(self, "Model Error", error)
    
    def process_next_file(self):
        """Process the next file in the queue."""
        if not self.session_active or self.current_file_index >= len(self.audio_files):
            self.finish_session()
            return
        current_file = self.audio_files[self.current_file_index]
        # Skip if already processed
        if str(current_file) in self.processed_files:
            self.current_file_index += 1
            self.process_next_file()
            return
        self.update_file_progress()
        self.set_action_buttons_enabled(True)
        self.transcription_text.clear()
        self.edited_text.clear()
        self.status_display.append(f"Ready to process: {current_file.name}")
        # Automatically start transcription
        self.status_display.append(f"🎤 Transcribing: {current_file.name}")
        self.transcription_thread = QThread()
        self.transcription_worker = TranscriptionWorker(str(current_file), self.review_worker)
        self.transcription_worker.moveToThread(self.transcription_thread)
        self.transcription_thread.started.connect(self.transcription_worker.run)
        self.transcription_worker.finished.connect(self._on_transcription_then_playback)
        self.transcription_worker.error.connect(self.on_transcription_error)
        self.transcription_worker.finished.connect(self.transcription_thread.quit)
        self.transcription_worker.finished.connect(self.transcription_worker.deleteLater)
        self.transcription_thread.finished.connect(self.transcription_thread.deleteLater)
        self.transcription_thread.start()

    def _on_transcription_then_playback(self, transcription):
        self.transcription_text.setText(transcription)
        self.edited_text.setText(transcription)
        self.status_display.append(f"✅ Transcription complete.")
        # Automatically play audio after transcription using QThread
        current_file = self.audio_files[self.current_file_index]
        processed_path = self.processed_dir / (current_file.stem + ".wav")
        if processed_path.exists():
            file_to_play = str(processed_path)
        else:
            file_to_play = str(current_file)
        # Disable action buttons during playback
        self.set_action_buttons_enabled(False)
        self.playback_thread = QThread()
        self.playback_worker = PlaybackWorker(file_to_play, self.audio_player)
        self.playback_worker.moveToThread(self.playback_thread)
        self.playback_thread.started.connect(self.playback_worker.run)
        self.playback_worker.finished.connect(self.on_playback_finished)
        self.playback_worker.error.connect(self.on_audio_error)
        self.playback_worker.finished.connect(self.playback_thread.quit)
        self.playback_worker.finished.connect(self.playback_worker.deleteLater)
        self.playback_thread.finished.connect(self.playback_thread.deleteLater)
        self.playback_thread.start()

    def accept_transcription(self):
        """Accept the current transcription."""
        transcription = self.edited_text.toPlainText()
        if not transcription.strip():
            QMessageBox.warning(self, "Empty Transcription", "Please enter a transcription or mark as no speech.")
            return
        current_file = self.audio_files[self.current_file_index]
        
        # Add status update
        self.status_display.append(f"✅ Accepting transcription for: {current_file.name}")
        
        # Convert to 16kHz, 16-bit, mono WAV and save to processed_audio
        from pydub import AudioSegment
        audio = AudioSegment.from_file(str(current_file))
        audio = audio.set_channels(1).set_frame_rate(16000).set_sample_width(2)
        processed_path = self.processed_dir / (current_file.stem + ".wav")
        audio.export(str(processed_path), format="wav")
        
        # Save to CSV if needed
        csv_file = self.output_csv_edit.text().strip()
        if csv_file:
            import csv
            processed_rel_path = f"processed_audio/{current_file.stem}.wav"
            if not os.path.exists(csv_file):
                with open(csv_file, 'w', newline='', encoding='utf-8') as f:
                    writer = csv.writer(f)
                    writer.writerow(['file_name', 'transcription'])
            with open(csv_file, 'a', newline='', encoding='utf-8') as f:
                writer = csv.writer(f)
                writer.writerow([processed_rel_path, transcription])
            self.status_display.append(f"💾 Saved to CSV: {csv_file}")
        
        # Move original file to processed_audio and remove from audio_to_process
        self.move_file_to_directory(self.processed_dir, "accepted")
        self.advance_to_next()

    def skip_file(self):
        """Skip the current file."""
        current_file = self.audio_files[self.current_file_index]
        self.status_display.append(f"⏩ Skipping file: {current_file.name}")
        self.move_file_to_directory(self.skipped_dir, "skipped")
        self.advance_to_next()

    def delete_file(self):
        """Delete the current file."""
        current_file = self.audio_files[self.current_file_index]
        reply = QMessageBox.question(
            self, 
            "Delete File", 
            f"Are you sure you want to delete {current_file.name}?",
            QMessageBox.Yes | QMessageBox.No
        )
        if reply == QMessageBox.Yes:
            self.status_display.append(f"🗑️ Deleting file: {current_file.name}")
            self.move_file_to_directory(self.deleted_dir, "deleted")
            self.advance_to_next()

    def mark_no_speech(self):
        """Mark the current file as having no speech."""
        current_file = self.audio_files[self.current_file_index]
        
        # Add status update
        self.status_display.append(f"🔇 Marking as no speech: {current_file.name}")
        
        csv_file = self.output_csv_edit.text().strip()
        if csv_file:
            import csv
            processed_rel_path = f"processed_audio/{current_file.stem}.wav"
            if not os.path.exists(csv_file):
                with open(csv_file, 'w', newline='', encoding='utf-8') as f:
                    writer = csv.writer(f)
                    writer.writerow(['file_name', 'transcription'])
            with open(csv_file, 'a', newline='', encoding='utf-8') as f:
                writer = csv.writer(f)
                writer.writerow([processed_rel_path, "<|nospeech|>"])
            self.status_display.append(f"💾 Saved to CSV: {csv_file}")
        
        # Move the file to processed_audio and remove from audio_to_process
        self.move_file_to_directory(self.processed_dir, "accepted")
        self.advance_to_next()

    def replay_audio(self):
        """Replay the file currently being transcribed."""
        current_file = self.audio_files[self.current_file_index]
        
        # Add status update
        self.status_display.append(f"🔄 Replaying audio: {current_file.name}")
        
        # If accepted, replay the processed wav; else, replay the original
        processed_path = self.processed_dir / (current_file.stem + ".wav")
        if processed_path.exists():
            file_to_play = str(processed_path)
        else:
            file_to_play = str(current_file)
        # Disable action buttons during playback
        self.set_action_buttons_enabled(False)
        self.playback_thread = QThread()
        self.playback_worker = PlaybackWorker(file_to_play, self.audio_player)
        self.playback_worker.moveToThread(self.playback_thread)
        self.playback_thread.started.connect(self.playback_worker.run)
        self.playback_worker.finished.connect(self.on_playback_finished)
        self.playback_worker.error.connect(self.on_audio_error)
        self.playback_worker.finished.connect(self.playback_thread.quit)
        self.playback_worker.finished.connect(self.playback_worker.deleteLater)
        self.playback_thread.finished.connect(self.playback_thread.deleteLater)
        self.playback_thread.start()

    def retry_transcription(self):
        """Retry transcription for the current file and auto-play the result."""
        if not self.session_active or not self.audio_files:
            return
        if self.current_file_index >= len(self.audio_files):
            return
        current_file = self.audio_files[self.current_file_index]
        self.status_display.append(f"♻️ Retrying transcription: {current_file.name}")
        # Disable interactions during retry
        self.set_action_buttons_enabled(False)
        # Clear current texts before retry
        self.transcription_text.clear()
        self.edited_text.clear()
        # Start a new transcription thread for the same file
        self.transcription_thread = QThread()
        self.transcription_worker = TranscriptionWorker(str(current_file), self.review_worker)
        self.transcription_worker.moveToThread(self.transcription_thread)
        self.transcription_thread.started.connect(self.transcription_worker.run)
        self.transcription_worker.finished.connect(self._on_transcription_then_playback)
        self.transcription_worker.error.connect(self.on_transcription_error)
        self.transcription_worker.finished.connect(self.transcription_thread.quit)
        self.transcription_worker.finished.connect(self.transcription_worker.deleteLater)
        self.transcription_thread.finished.connect(self.transcription_thread.deleteLater)
        self.transcription_thread.start()

    def on_playback_finished(self):
        self.set_action_buttons_enabled(True)
    
    def on_audio_error(self, error: str):
        """Handle audio playback error."""
        self.status_display.append(f"⚠️ Audio error: {error}")
        # Ensure controls are re-enabled in case of error
        self.set_action_buttons_enabled(True)
    
    def advance_to_next(self):
        """Advance to the next file."""
        self.current_file_index += 1
        
        # Add status update
        if self.current_file_index < len(self.audio_files):
            next_file = self.audio_files[self.current_file_index]
            self.status_display.append(f"⏭️ Moving to next file: {next_file.name}")
        else:
            self.status_display.append("🏁 All files processed!")
        
        self.process_next_file()
    
    def update_file_progress(self):
        """Update the file progress display, including files remaining in audio_to_process."""
        total = len(self.audio_files)
        current = self.current_file_index + 1 if self.audio_files else 0
        # Count files remaining in audio_to_process
        audio_dir = Path(self.audio_dir_edit.text().strip())
        if audio_dir.exists():
            remaining = len([f for f in audio_dir.glob('*.*') if f.is_file()])
        else:
            remaining = 0
        self.file_progress_label.setText(f"{current} / {total} files | {remaining} remaining in audio_to_process")
    
    def stop_session(self):
        """Stop the review session."""
        self.session_active = False
        
        # Stop audio playback
        self.audio_player.stop_audio()
        
        # Stop worker thread
        if self.review_thread:
            self.review_thread.quit()
            self.review_thread.wait()
        
        # Update UI
        self.start_session_button.setEnabled(True)
        self.stop_session_button.setEnabled(False)
        self.set_controls_enabled(False)
        self.progress_label.setText("Session stopped - ready to start new session")
        
        # Reset file progress
        self.current_file_index = 0
        self.update_file_progress()
        
        # Clear current file display
        self.transcription_text.clear()
        self.edited_text.clear()
        
        # Add status message
        self.status_display.append("⏹️ Session stopped - ready to start new session")
        self.status_display.append("🔄 Session reset - all controls enabled")
        
        # Emit signals to update main GUI status
        self.engine_status_update.emit("Review Tool: Stopped")
        self.model_status_update.emit("Review Tool: No model loaded")
        self.status_update.emit("Review Tool session stopped")
        
        # Emit session finished signal
        self.session_finished.emit()
        
        self.save_user_settings()
    
    def finish_session(self):
        """Finish the review session."""
        self.status_display.append("✅ Session completed - all files processed!")
        self.progress_label.setText("Session completed - ready to start new session")
        
        # Stop session without overwriting the completion status
        self.session_active = False
        
        # Stop audio playback
        self.audio_player.stop_audio()
        
        # Stop worker thread
        if self.review_thread:
            self.review_thread.quit()
            self.review_thread.wait()
        
        # Update UI
        self.start_session_button.setEnabled(True)
        self.stop_session_button.setEnabled(False)
        self.set_controls_enabled(False)
        
        # Reset file progress
        self.current_file_index = 0
        self.update_file_progress()
        
        # Clear current file display
        self.transcription_text.clear()
        self.edited_text.clear()
        
        # Add final status update
        self.status_display.append("🎉 Ready to start new session!")
        
        # Emit signals to update main GUI status
        self.engine_status_update.emit("Review Tool: Completed")
        self.model_status_update.emit("Review Tool: No model loaded")
        self.status_update.emit("Review Tool session completed")
        
        # Emit session finished signal
        self.session_finished.emit()
        
        self.save_user_settings()
        
        QMessageBox.information(self, "Session Complete", "All audio files have been processed!")
    
    def closeEvent(self, event):
        """Handle widget close event."""
        if self.session_active:
            reply = QMessageBox.question(
                self, 
                "Active Session", 
                "A review session is active. Do you want to stop it?",
                QMessageBox.Yes | QMessageBox.No
            )
            if reply == QMessageBox.Yes:
                self.stop_session()
            else:
                event.ignore()
                return
        
        # Clean up any remaining processed files
        self.cleanup_processed_files()
        self.save_user_settings()
        
        event.accept()
    
    def cleanup_processed_files(self):
        """Clean up any files in audio_to_process that have been processed."""
        try:
            audio_dir = Path(self.audio_dir_edit.text().strip())
            if not audio_dir.exists():
                return
            
            cleaned_count = 0
            for file_path in audio_dir.glob("*.*"):
                if str(file_path) in self.processed_files:
                    try:
                        os.remove(str(file_path))
                        cleaned_count += 1
                    except Exception as e:
                        print(f"Could not clean up {file_path}: {e}")
            
            if cleaned_count > 0:
                print(f"Cleaned up {cleaned_count} remaining processed files")
        except Exception as e:
            print(f"Error during cleanup: {e}")
    
 

    def load_user_settings(self):
        """Load current user settings using ConfigManager."""
        try:
            # Load model selection
            model = self.config_manager.get_setting(self.CONFIG_SECTION, 'model', '')
            if model:
                idx = self.model_combo.findText(model)
                if idx != -1:
                    self.model_combo.setCurrentIndex(idx)
            
            # Load audio directory
            audio_dir = self.config_manager.get_setting(self.CONFIG_SECTION, 'audio_dir', '')
            if audio_dir:
                self.audio_dir_edit.setText(audio_dir)
            
            # Load CSV file path
            csv_file = self.config_manager.get_setting(self.CONFIG_SECTION, 'csv_file', '')
            if csv_file:
                self.output_csv_edit.setText(csv_file)
                
        except Exception as e:
            print(f"Error loading user settings: {e}")

    def save_user_settings(self):
        """Save current user settings using ConfigManager."""
        try:
            # Save current settings
            self.config_manager.set_setting(self.CONFIG_SECTION, 'model', self.model_combo.currentText())
            self.config_manager.set_setting(self.CONFIG_SECTION, 'audio_dir', self.audio_dir_edit.text())
            self.config_manager.set_setting(self.CONFIG_SECTION, 'csv_file', self.output_csv_edit.text())
            
            # Save model history
            history = [self.model_combo.itemText(i) for i in range(self.model_combo.count())]
            current = self.model_combo.currentText()
            if current and current not in history:
                history.insert(0, current)
            
            # Keep only unique and most recent 10
            seen = set()
            unique_history = []
            for m in history:
                if m not in seen and m.strip():
                    unique_history.append(m)
                    seen.add(m)
                if len(unique_history) >= 10:
                    break
            
            self.config_manager.set_setting(self.CONFIG_SECTION, 'model_history', '|'.join(unique_history))
            
        except Exception as e:
            print(f"Error saving user settings: {e}")

    # Save settings on relevant changes
    def on_model_changed(self, idx):
        self.save_user_settings()
        self.show_current_model_status()
    def on_audio_dir_changed(self):
        self.save_user_settings()
    def on_csv_file_changed(self):
        self.save_user_settings() 

    def on_transcription_error(self, error):
        self.status_display.append(f"❌ Transcription error: {error}")
        self.set_action_buttons_enabled(True) 

    def move_file_to_directory(self, target_dir: Path, action: str):
        """Move current file to specified directory and remove from audio_to_process."""
        if not self.audio_files or self.current_file_index >= len(self.audio_files):
            return
        current_file = self.audio_files[self.current_file_index]
        
        # Use centralized file movement utility
        success, message = move_audio_file(str(current_file), str(target_dir))
        
        if success:
            self.status_display.append(f"✅ {message}")
        else:
            self.status_display.append(f"❌ {message}")
        
        # Remove from audio_to_process list
        self.processed_files.add(str(current_file))
        
        # Remove any processed wav if not accepted
        if action != "accepted":
            processed_wav = self.processed_dir / (current_file.stem + ".wav")
            if processed_wav.exists():
                try:
                    os.remove(processed_wav)
                    self.status_display.append(f"🗑️ Removed leftover processed wav: {processed_wav.name}")
                except Exception as e:
                    self.status_display.append(f"⚠️ Could not remove processed wav: {e}") 

    def browse_processed_audio_directory(self):
        """Browse for processed audio directory."""
        directory = browse_directory(
            self, "Select Processed Audio Directory", 
            self.processed_audio_dir_edit.text()
        )
        if directory:
            self.processed_audio_dir_edit.setText(directory)

    def browse_output_csv_file(self):
        """Browse for output CSV file."""
        file_path = browse_save_file(
            self, "Select Output CSV File", 
            self.output_csv_edit.text(),
            "CSV Files (*.csv);;All Files (*.*)"
        )
        if file_path:
            self.output_csv_edit.setText(file_path) 