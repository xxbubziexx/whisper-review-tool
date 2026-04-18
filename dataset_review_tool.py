"""
Standalone Dataset Review Tool for Whisper AI Fine-tuning

Modular application that imports from separate modules for better organization.
Creates training datasets by manually correcting automatic transcriptions.
"""

import logging
import os

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
    datefmt="%H:%M:%S",
)
logger = logging.getLogger("DatasetReviewTool")
import csv
import json
from pathlib import Path
from datetime import datetime
from typing import Optional, Callable, Dict, Any

try:
    import torch
    TORCH_AVAILABLE = True
except ImportError:
    TORCH_AVAILABLE = False
    torch = None

import numpy as np

# Required dependencies
import shutil
from transformers import pipeline
from pydub import AudioSegment

# Configure ffmpeg path for audio playback
ffmpeg_path = os.path.join(os.path.dirname(__file__), "Include", "ffmpeg", "bin")
if os.path.exists(ffmpeg_path):
    os.environ["PATH"] = ffmpeg_path + os.pathsep + os.environ["PATH"]

# Import modular components
from PySide6.QtWidgets import QMessageBox, QTableWidgetItem
from PySide6.QtCore import Qt, QThread, QTimer, QUrl, QMetaObject, Q_ARG
from PySide6.QtGui import QKeySequence, QShortcut, QTextOption

try:
    from PySide6.QtMultimedia import QMediaPlayer, QAudioOutput
    QT_MULTIMEDIA_AVAILABLE = True
except ImportError:
    QT_MULTIMEDIA_AVAILABLE = False
    QMediaPlayer = None
    QAudioOutput = None

# Import modular components
from config_manager import ConfigManager
from model_manager import LocalModelManager
from utils import (
    browse_directory, browse_save_file, get_audio_files,
    move_audio_file, validate_audio_file, format_duration
)
from workers import DatasetCreationWorker, AudioPlaybackWorker
from ui_components import UIDatasetReviewTool
from constants import (
    DEFAULT_FONT_SIZE_XLARGE, COLOR_SUCCESS, COLOR_ERROR, COLOR_WARNING,
    THREAD_TIMEOUT_MS, DEFAULT_CSV_FILENAME,
    SUPPORTED_AUDIO_EXTENSIONS
)


class DatasetReviewTool(UIDatasetReviewTool):
    """Main application class that extends the UI with business logic."""

    def __init__(self, parent=None):
        super().__init__(ConfigManager(), LocalModelManager(), parent)
        self._scrubber_user_dragging = False
        self._setup_shortcuts()
        if QT_MULTIMEDIA_AVAILABLE:
            self._setup_media_player()
        else:
            self._media_player = None
            if hasattr(self, "status_text"):
                self.status_text.append("⚠️ QtMultimedia not available; scrubber disabled, using basic playback")

    def _setup_media_player(self):
        """Create QMediaPlayer and wire scrubber for seekable playback."""
        self._media_player = QMediaPlayer()
        self._audio_output = QAudioOutput()
        self._media_player.setAudioOutput(self._audio_output)

        self._media_player.positionChanged.connect(self._on_media_position_changed)
        self._media_player.durationChanged.connect(self._on_media_duration_changed)
        self._media_player.playbackStateChanged.connect(self._on_playback_state_changed)
        self._media_player.mediaStatusChanged.connect(self._on_media_status_changed)

        self.audio_scrubber.sliderPressed.connect(self._on_scrubber_pressed)
        self.audio_scrubber.sliderReleased.connect(self._on_scrubber_released)
        self.audio_scrubber.sliderMoved.connect(self._on_scrubber_moved)
        self.audio_scrubber.valueChanged.connect(self._on_scrubber_value_changed)

    def _on_media_position_changed(self, position_ms: int):
        if not self._scrubber_user_dragging and self.audio_scrubber.maximum() > 0:
            self.audio_scrubber.blockSignals(True)
            self.audio_scrubber.setValue(position_ms)
            self.audio_scrubber.blockSignals(False)
        self.scrubber_position_label.setText(format_duration(position_ms / 1000.0))

    def _on_media_duration_changed(self, duration_ms: int):
        self.audio_scrubber.setRange(0, max(0, duration_ms))
        self.scrubber_duration_label.setText(format_duration(duration_ms / 1000.0))

    def _on_playback_state_changed(self, state):
        from PySide6.QtMultimedia import QMediaPlayer
        PlayingState = getattr(QMediaPlayer.PlaybackState, "PlayingState", 1)
        playing = state == PlayingState
        if playing:
            self.play_audio_btn.setText("⏸ Pause")
            self._set_review_buttons_enabled(False)
        else:
            self.play_audio_btn.setText("🔊 Play")
            self._set_review_buttons_enabled(True)

    def _on_media_status_changed(self, status):
        from PySide6.QtMultimedia import QMediaPlayer
        if status == QMediaPlayer.MediaStatus.EndOfMedia:
            self._media_player.stop()
            self._media_player.setPosition(0)
            self._set_review_buttons_enabled(True)
            self.on_playback_finished()

    def _set_review_buttons_enabled(self, enabled: bool):
        """Enable/disable Accept, Reject, Skip, Retry (disabled during playback)."""
        self.accept_btn.setEnabled(enabled)
        self.reject_btn.setEnabled(enabled)
        self.skip_btn.setEnabled(enabled)
        self.retry_btn.setEnabled(enabled)

    def _on_scrubber_pressed(self):
        self._scrubber_user_dragging = True

    def _on_scrubber_released(self):
        self._seek_scrubber()
        self._scrubber_user_dragging = False

    def _seek_scrubber(self):
        if self._media_player and self._media_player.isSeekable():
            self._media_player.setPosition(self.audio_scrubber.value())

    def _release_current_audio_file(self):
        """Release file handles (QMediaPlayer, etc.) so the file can be moved."""
        if getattr(self, "_media_player", None):
            self._media_player.stop()
            self._media_player.setSource(QUrl())

    def _on_scrubber_value_changed(self, _value: int):
        self._seek_scrubber()

    def _on_scrubber_moved(self, value: int):
        self.scrubber_position_label.setText(format_duration(value / 1000.0))

    def _setup_shortcuts(self):
        """Register keyboard shortcuts for review workflow."""
        QShortcut(QKeySequence(Qt.Key.Key_Return), self, self._shortcut_accept)
        QShortcut(QKeySequence(Qt.Key.Key_Enter), self, self._shortcut_accept)
        QShortcut(QKeySequence(Qt.Key.Key_Space), self, self._shortcut_play)
        QShortcut(QKeySequence(Qt.Key.Key_Escape), self, self._shortcut_skip)

    def _focus_in_transcription(self):
        """True if focus is in manual transcription (don't steal Enter/Space)."""
        f = self.focusWidget()
        return f == self.manual_transcription_text if hasattr(self, "manual_transcription_text") else False

    def _shortcut_accept(self):
        if not self._focus_in_transcription() and self.accept_btn.isEnabled():
            self.accept_correction()

    def _shortcut_play(self):
        if not self._focus_in_transcription() and self.play_audio_btn.isEnabled():
            self.play_current_audio()

    def _shortcut_skip(self):
        if self.skip_btn.isEnabled():
            self.skip_file()

    # Business logic methods implementation

    def load_configuration(self):
        """Load configuration from the config manager."""
        try:
            # Model selection restored in refresh_models() after combo is populated

            # Load directory settings
            input_dir = self.config_manager.get_setting("ReviewTool", "input_dir", str(self.audio_to_process_dir))
            self.input_dir_edit.setText(input_dir)

            output_dir = self.config_manager.get_setting("ReviewTool", "output_dir", str(self.audio_output_dir))
            self.output_dir_edit.setText(output_dir)

            csv_file = self.config_manager.get_setting("ReviewTool", "csv_file", "training_dataset.csv")
            self.csv_file_edit.setText(csv_file)

            # Load settings
            timestamps = self.config_manager.get_setting("ReviewTool", "include_timestamps", False)
            self.include_timestamps_cb.setChecked(timestamps)

        except Exception as e:
            print(f"Error loading configuration: {e}")

    def save_configuration(self):
        """Save current configuration."""
        try:
            model_id = self.model_combo.currentData() or self.model_combo.currentText()
            self.config_manager.set_setting("ReviewTool", "model", model_id)
            self.config_manager.set_setting("ReviewTool", "input_dir", self.input_dir_edit.text().strip())
            self.config_manager.set_setting("ReviewTool", "output_dir", self.output_dir_edit.text().strip())
            self.config_manager.set_setting("ReviewTool", "csv_file", self.csv_file_edit.text().strip())
            self.config_manager.set_setting("ReviewTool", "include_timestamps", self.include_timestamps_cb.isChecked())
            self.config_manager.save_config()
        except Exception as e:
            self.status_text.append(f"❌ Error saving configuration: {e}")

    def refresh_models(self):
        """Refresh the list of available models."""
        try:
            # Scan for new models
            new_models = self.model_manager.scan_for_models()

            # Clear and repopulate combo box
            self.model_combo.clear()

            # Add local models first
            local_models = self.model_manager.get_local_models()
            for model_name in local_models.keys():
                display_name = self.model_manager.get_model_display_name(model_name)
                self.model_combo.addItem(display_name, model_name)

            # Add HuggingFace models
            hf_models = self.model_manager.get_huggingface_models()
            for model_name in hf_models.keys():
                display_name = self.model_manager.get_model_display_name(model_name)
                self.model_combo.addItem(display_name, model_name)

            # Restore previous selection by model_id
            current_model = self.config_manager.get_setting("ReviewTool", "model", "")
            if current_model:
                for i in range(self.model_combo.count()):
                    if self.model_combo.itemData(i) == current_model:
                        self.model_combo.setCurrentIndex(i)
                        break

            self.status_text.append(f"🔄 Refreshed models: {len(local_models)} local, {len(hf_models)} HuggingFace")

            if new_models:
                self.status_text.append(f"🆕 Found new models: {', '.join(new_models)}")

        except Exception as e:
            self.status_text.append(f"❌ Error refreshing models: {e}")

    def load_audio_files(self):
        """Load audio files from the input directory."""
        input_dir = self.input_dir_edit.text().strip()
        if not input_dir or not os.path.exists(input_dir):
            QMessageBox.warning(self, "Invalid Directory", "Please select a valid input directory.")
            return

        self.audio_files = get_audio_files(input_dir)
        if not self.audio_files:
            QMessageBox.warning(self, "No Files", "No audio files found in the selected directory.")
            return

        self.status_text.append(f"📁 Loaded {len(self.audio_files)} audio files for review")
        self.file_progress_label.setText(f"0 / {len(self.audio_files)} files")

        # Enable start session button
        self.start_session_btn.setEnabled(True)

    def start_review_session(self):
        """Start the review session."""
        if not self.audio_files:
            QMessageBox.warning(self, "No Files", "Please load audio files first.")
            return

        self.session_active = True
        self.current_file_index = 0

        # Clear any existing workers and pending moves from previous session
        self.clear_pending_moves()
        self.clear_workers()

        # Update UI
        self.start_session_btn.setEnabled(False)
        self.accept_btn.setEnabled(False)
        self.reject_btn.setEnabled(False)
        self.skip_btn.setEnabled(False)
        self.retry_btn.setEnabled(False)

        self.progress_bar.setValue(0)
        self.progress_label.setText("Starting review session...")

        # Start with first file
        self.process_next_file()

    def process_next_file(self):
        """Process the next file in the queue."""
        if not self.session_active or self.current_file_index >= len(self.audio_files):
            self.finish_session()
            return

        current_file = self.audio_files[self.current_file_index]

        # Update progress
        progress = int((self.current_file_index / len(self.audio_files)) * 100)
        self.progress_bar.setValue(progress)
        self.file_progress_label.setText(f"{self.current_file_index + 1} / {len(self.audio_files)} files")

        # Update current file display
        self.current_file_label.setText(f"Current: {current_file.name}")
        self.auto_transcription_text.clear()
        self.manual_transcription_text.clear()

        # Reset scrubber for new file
        if getattr(self, "_media_player", None):
            self._media_player.stop()
            self.audio_scrubber.setRange(0, 0)
            self.audio_scrubber.setValue(0)
            self.audio_scrubber.setEnabled(False)
            self.scrubber_position_label.setText("0:00")
            self.scrubber_duration_label.setText("0:00")

        # Clear previous transcription
        self.progress_label.setText(f"Transcribing: {current_file.name}")

        # Start transcription worker
        self.start_transcription(current_file)

    def start_transcription(self, audio_file):
        """Start transcription. Reuses worker+model across files; creates once per session."""
        try:
            model_id = self.model_combo.currentData() or self.model_combo.currentText()
            audio_path = str(audio_file)

            if self.dataset_worker is None:
                # First file: create worker and thread, keep alive for session
                self.dataset_worker = DatasetCreationWorker(model_id, self.model_manager)
                self.dataset_thread = QThread()
                self.dataset_worker.moveToThread(self.dataset_thread)

                self.dataset_worker.transcription_finished.connect(self._on_transcription_finished_main_thread, Qt.QueuedConnection)
                self.dataset_worker.model_loaded.connect(self.on_model_loaded, Qt.QueuedConnection)
                self.dataset_worker.error_occurred.connect(self.on_transcription_error, Qt.QueuedConnection)
                self.dataset_worker.progress_update.connect(self.on_progress_update, Qt.QueuedConnection)

                self.dataset_thread.start()
                # Defer first transcribe_file to next event loop so worker thread is ready
                QTimer.singleShot(0, lambda: QMetaObject.invokeMethod(
                    self.dataset_worker, "transcribe_file", Qt.QueuedConnection, Q_ARG(str, audio_path)
                ))
            else:
                # Subsequent file: invoke transcribe_file on existing worker
                QMetaObject.invokeMethod(
                    self.dataset_worker, "transcribe_file", Qt.QueuedConnection, Q_ARG(str, audio_path)
                )

        except Exception as e:
            self.status_text.append(f"❌ Error starting transcription: {e}")
            self.on_transcription_error(f"Failed to start transcription: {str(e)}")

    def on_model_loaded(self, model_name: str):
        """Handle model loading completion."""
        # Use QTimer to defer GUI operations to ensure they run in main thread
        from PySide6.QtCore import QTimer
        QTimer.singleShot(0, lambda: self._update_ui_after_model_loaded(model_name))

    def _update_ui_after_model_loaded(self, model_name: str):
        """Update UI after model loading (runs in main thread)."""
        try:
            self.progress_label.setText(f"Model loaded: {model_name}")

            # Show CUDA status in the UI
            if TORCH_AVAILABLE and torch.cuda.is_available():
                cuda_status = "🎮 GPU"
                cuda_info = f" ({torch.cuda.get_device_name(0)})"
            else:
                cuda_status = "🖥️ CPU"
                cuda_info = ""
            self.status_text.append(f"✅ Model loaded successfully: {model_name}")
            self.status_text.append(f"🔧 Using device: {cuda_status}{cuda_info}")
        except Exception as e:
            print(f"Error updating UI after model loaded: {e}")

    def _on_transcription_finished_main_thread(self, transcription: str, file_path: str, duration: float):
        """Handle transcription completion in main thread. Worker stays alive for next file."""
        from PySide6.QtCore import QTimer
        QTimer.singleShot(0, lambda: self._update_ui_after_transcription(transcription, file_path, duration))

    def _update_ui_after_transcription(self, transcription: str, file_path: str, duration: float):
        """Update UI after transcription completion (runs in main thread)."""
        try:
            # Update displays
            self.auto_transcription_text.setPlainText(transcription)
            self.manual_transcription_text.setPlainText(transcription)

            # Update file info
            self.audio_duration_label.setText(f"Duration: {format_duration(duration)}")

            # Enable controls
            self.play_audio_btn.setEnabled(True)
            self.accept_btn.setEnabled(True)
            self.reject_btn.setEnabled(True)
            self.skip_btn.setEnabled(True)
            self.retry_btn.setEnabled(True)

            self.progress_label.setText("Ready for manual review")

            # Load audio for scrubber playback and auto-play
            if getattr(self, "_media_player", None):
                self._load_audio_for_playback(file_path)
            self.play_current_audio()

            # Update status - use QTimer to ensure this runs after other operations
            from PySide6.QtCore import QTimer
            QTimer.singleShot(0, lambda: self.status_text.append(f"✅ Transcription complete: {len(transcription)} characters"))

        except Exception as e:
            print(f"Error updating UI after transcription: {e}")
            # Fallback error handling
            QTimer.singleShot(0, lambda: self.status_text.append(f"❌ Error updating UI: {e}"))

    def on_transcription_error(self, error: str):
        """Handle transcription error. Worker stays alive for retry or next file."""
        from PySide6.QtCore import QTimer
        QTimer.singleShot(0, lambda: self._update_ui_after_error(error))

    def _update_ui_after_error(self, error: str):
        """Update UI after transcription error (runs in main thread)."""
        try:
            self.status_text.append(f"❌ {error}")
            self.progress_label.setText("Transcription failed")

            # Enable retry button
            self.retry_btn.setEnabled(True)

            QMessageBox.critical(self, "Transcription Error", error)
        except Exception as e:
            print(f"Error updating UI after transcription error: {e}")

    def on_progress_update(self, percentage: int, message: str):
        """Handle progress updates."""
        # Use QTimer to defer GUI operations to ensure they run in main thread
        from PySide6.QtCore import QTimer
        QTimer.singleShot(0, lambda: self._update_ui_progress(percentage, message))

    def _update_ui_progress(self, percentage: int, message: str):
        """Update UI progress (runs in main thread)."""
        try:
            self.progress_bar.setValue(percentage)
            self.progress_label.setText(message)
        except Exception as e:
            print(f"Error updating UI progress: {e}")

    def play_current_audio(self):
        """Play or pause the current audio file (toggle)."""
        if self.current_file_index >= len(self.audio_files):
            return

        current_file = self.audio_files[self.current_file_index]

        if self._media_player:
            if self._media_player.source().isEmpty():
                self._load_audio_for_playback(str(current_file))
            PlayingState = getattr(QMediaPlayer.PlaybackState, "PlayingState", 1)
            if self._media_player.playbackState() == PlayingState:
                self._media_player.pause()
            else:
                self._media_player.play()
            return

        # Fallback: ffplay worker when QtMultimedia unavailable
        if self.playback_thread and self.playback_thread.isRunning():
            self.playback_thread.quit()
            if not self.playback_thread.wait(1000):
                self.playback_thread.terminate()

        self._set_review_buttons_enabled(False)
        self.playback_worker = AudioPlaybackWorker(str(current_file))
        self.playback_thread = QThread()
        self.playback_worker.moveToThread(self.playback_thread)

        self.playback_thread.started.connect(self.playback_worker.run, Qt.QueuedConnection)
        self.playback_worker.finished.connect(self.on_playback_finished, Qt.QueuedConnection)
        self.playback_worker.error.connect(self.on_playback_error, Qt.QueuedConnection)
        self.playback_worker.finished.connect(self.playback_thread.quit, Qt.QueuedConnection)
        self.playback_worker.error.connect(self.playback_thread.quit, Qt.QueuedConnection)
        self.playback_thread.finished.connect(self.playback_thread.deleteLater, Qt.QueuedConnection)

        self.playback_thread.start()

    def _load_audio_for_playback(self, file_path: str):
        """Load audio file into media player and reset scrubber."""
        if not self._media_player:
            return
        self._media_player.stop()
        self._media_player.setSource(QUrl.fromLocalFile(file_path))
        self.audio_scrubber.setRange(0, 0)
        self.audio_scrubber.setValue(0)
        self.audio_scrubber.setEnabled(True)
        self.scrubber_position_label.setText("0:00")
        self.scrubber_duration_label.setText("0:00")

    def on_playback_finished(self):
        """Handle playback completion (ffplay fallback only; media player handles via _on_media_status_changed)."""
        if self.playback_worker:
            self._set_review_buttons_enabled(True)
            from PySide6.QtCore import QTimer
            QTimer.singleShot(0, self._cleanup_playback_worker)

    def on_playback_error(self, error: str):
        """Handle playback error."""
        # Use QTimer to defer GUI operations to ensure they run in main thread
        from PySide6.QtCore import QTimer
        QTimer.singleShot(0, lambda: self._update_ui_after_playback_error(error))

    def _update_ui_after_playback_error(self, error: str):
        """Update UI after playback error (runs in main thread)."""
        try:
            self.status_text.append(f"⚠️ Playback error: {error}")
        except Exception as e:
            print(f"Error updating UI after playback error: {e}")
        # Schedule worker cleanup for next event loop iteration to avoid race conditions
        if self.playback_worker:
            from PySide6.QtCore import QTimer
            QTimer.singleShot(0, self._cleanup_playback_worker)

    def _cleanup_playback_worker(self):
        """Clean up the playback worker and thread."""
        if self.playback_worker:
            self.playback_worker.deleteLater()
            self.playback_worker = None
        if self.playback_thread:
            self.playback_thread.deleteLater()
            self.playback_thread = None
        import gc
        gc.collect()

    def _cleanup_dataset_worker(self):
        """Clean up the dataset worker and thread. Releases model."""
        if self.dataset_worker:
            self.dataset_worker.release_model()
            if self.dataset_thread and self.dataset_thread.isRunning():
                self.dataset_thread.quit()
                self.dataset_thread.wait(3000)
            self.dataset_worker.deleteLater()
            self.dataset_worker = None
        if self.dataset_thread:
            self.dataset_thread.deleteLater()
            self.dataset_thread = None
        import gc
        gc.collect()

    def clear_workers(self):
        """Override: release model before clearing workers."""
        self._cleanup_dataset_worker()
        super().clear_workers()

    def accept_correction(self):
        """Accept the current manual correction and save to training data."""
        if self.current_file_index >= len(self.audio_files):
            return

        current_file = self.audio_files[self.current_file_index]
        manual_transcription = self.manual_transcription_text.toPlainText().strip()

        if not manual_transcription:
            QMessageBox.warning(self, "Empty Transcription", "Please enter a transcription or reject the file.")
            return

        try:
            duration = self._get_audio_duration(current_file)

            # Release file handles before move (QMediaPlayer holds the file on Windows)
            self._release_current_audio_file()

            # Move directly to training_audio (single copy, no duplicate in processed_audio)
            audio_output_path, success, message = self._move_audio_to_training(current_file)
            if not success:
                self.status_text.append(f"⚠️ Move failed: {message}")
                QMessageBox.warning(self, "Move Failed", f"Could not save audio: {message}")
                return

            training_example = {
                "file_path": str(audio_output_path),
                "original_file": str(current_file),
                "transcription": manual_transcription,
                "duration": duration,
                "timestamp": datetime.now().isoformat(),
                "status": "accepted"
            }

            # Append to CSV immediately
            self._append_example_to_csv(training_example)

            # Keep in memory for UI display
            self.training_data.append(training_example)
            self._update_training_summary()

            self.status_text.append(f"💾 Added to dataset: {current_file.name} -> training_audio")

            # Move to next file
            self.current_file_index += 1
            self.process_next_file()

        except Exception as e:
            self.status_text.append(f"❌ Error accepting correction: {e}")
            QMessageBox.critical(self, "Error", f"Failed to save training data: {str(e)}")

    def reject_file(self):
        """Reject the current file (no speech). File is moved to deleted folder; no CSV entry."""
        if self.current_file_index >= len(self.audio_files):
            return

        current_file = self.audio_files[self.current_file_index]

        try:
            self._release_current_audio_file()
            success, message, _ = move_audio_file(str(current_file), str(self.deleted_dir))
            if not success:
                self.status_text.append(f"⚠️ Move failed: {message}")
                QMessageBox.warning(self, "Move Failed", f"Could not move file: {message}")
                return

            self.status_text.append(f"🗑️ Deleted (no speech) + moved: {current_file.name} -> deleted_audio_files")

            self.current_file_index += 1
            self.process_next_file()

        except Exception as e:
            self.status_text.append(f"❌ Error rejecting file: {e}")

    def skip_file(self):
        """Skip the current file."""
        if self.current_file_index >= len(self.audio_files):
            return

        current_file = self.audio_files[self.current_file_index]

        self._release_current_audio_file()
        success, message, _ = move_audio_file(str(current_file), str(self.skipped_dir))
        if success:
            self.status_text.append(f"⏭️ Skipped + moved: {current_file.name} -> skipped_for_later")
        else:
            self.status_text.append(f"⚠️ Skip move failed: {message}")

        # Move to next file
        self.current_file_index += 1
        self.process_next_file()

    def retry_transcription(self):
        """Retry transcription for the current file."""
        if not self.session_active or self.current_file_index >= len(self.audio_files):
            return

        current_file = self.audio_files[self.current_file_index]

        # Disable controls during retry
        self.accept_btn.setEnabled(False)
        self.reject_btn.setEnabled(False)
        self.skip_btn.setEnabled(False)
        self.retry_btn.setEnabled(False)

        self.progress_label.setText(f"Retrying transcription: {current_file.name}")
        self.auto_transcription_text.clear()

        # Start transcription again (without auto-playback)
        self.start_transcription_only(current_file)

    def start_transcription_only(self, audio_file):
        """Start transcription without auto-playback (e.g. retry). Reuses session worker."""
        self.start_transcription(audio_file)

    def finish_session(self):
        """Finish the review session."""
        self.session_active = False

        # Release model and cleanup worker (frees memory)
        self._cleanup_dataset_worker()

        # Update UI
        self.start_session_btn.setEnabled(True)
        self.progress_bar.setValue(100)
        self.progress_label.setText("Session completed!")
        self.file_progress_label.setText(f"{len(self.audio_files)} / {len(self.audio_files)} files")

        self.status_text.append(f"🎉 Review session completed! Processed {len(self.audio_files)} files.")
        self.status_text.append(f"📊 Training data collected: {len(self.training_data)} examples")

        # Execute all pending file moves
        self._execute_pending_moves()

        # Save configuration
        self.save_configuration()

    def _append_example_to_csv(self, example: dict):
        """Append a single training example to the CSV file immediately."""
        csv_path = self.csv_file_edit.text().strip()
        if not csv_path:
            raise ValueError("No CSV file specified")

        csv_path = Path(csv_path)
        if not csv_path.suffix:
            csv_path = csv_path.with_suffix('.csv')

        csv_path.parent.mkdir(parents=True, exist_ok=True)

        fieldnames = ['file_name', 'transcription']
        if self.include_timestamps_cb.isChecked():
            fieldnames.extend(['duration', 'timestamp', 'status'])

        file_exists = csv_path.exists()
        is_empty = not file_exists or csv_path.stat().st_size == 0

        with open(csv_path, 'a', newline='', encoding='utf-8') as csvfile:
            writer = csv.DictWriter(csvfile, fieldnames=fieldnames)

            if is_empty:
                writer.writeheader()

            file_path = Path(example['file_path'])
            formatted_filename = f"{file_path.parent.name}/{file_path.name}"

            row = {
                'file_name': formatted_filename,
                'transcription': example['transcription']
            }
            if self.include_timestamps_cb.isChecked():
                row.update({
                    'duration': f"{example['duration']:.2f}",
                    'timestamp': example['timestamp'],
                    'status': example['status']
                })
            writer.writerow(row)

        print(f"[CSV] Appended 1 entry to {csv_path}")

    def _execute_pending_moves(self):
        """Execute any remaining pending file moves (e.g. from interrupted session)."""
        if not self.pending_moves:
            return

        print(f"[FileMoves] Executing {len(self.pending_moves)} pending file moves...")

        for source_path, target_dir, move_type in self.pending_moves:
            try:
                success, message, _ = move_audio_file(source_path, target_dir)
                if success:
                    print(f"[FileMoves] ✅ {move_type}: {Path(source_path).name} -> {Path(target_dir).name}")
                else:
                    print(f"[FileMoves] ⚠️ {move_type} failed: {message}")
            except Exception as e:
                print(f"[FileMoves] ❌ Error moving {source_path}: {e}")

        self.pending_moves.clear()
        print(f"[FileMoves] Pending moves completed")

    def _move_audio_to_training(self, audio_file: Path) -> tuple[Path, bool, str]:
        """Move audio file to training output directory. Returns (output_path, success, message)."""
        output_dir = Path(self.output_dir_edit.text().strip() or str(self.audio_output_dir))
        output_dir.mkdir(parents=True, exist_ok=True)

        success, message, target_path = move_audio_file(str(audio_file), str(output_dir))
        if success and target_path:
            return Path(target_path), True, message
        return Path(output_dir / audio_file.name), False, message


    def _get_audio_duration(self, audio_file: Path) -> float:
        """Get the duration of an audio file in seconds."""
        try:
            audio = AudioSegment.from_file(str(audio_file))
            dur = audio.duration_seconds
            del audio  # Release file handle before any move
            return dur
        except Exception:
            return 0.0

    def _update_training_summary(self):
        """Update the training data summary display."""
        if not self.training_data:
            self.training_summary_label.setText("No training data collected yet")
            self.training_table.setRowCount(0)
            return

        # Update summary label
        accepted = sum(1 for item in self.training_data if item["status"] == "accepted")
        deleted = sum(1 for item in self.training_data if item["status"] == "deleted")
        total_duration = sum(item["duration"] for item in self.training_data)

        self.training_summary_label.setText(
            f"Training Data: {len(self.training_data)} examples "
            f"({accepted} accepted, {deleted} deleted) - "
            f"Total duration: {format_duration(total_duration)}"
        )

        # Update table
        self.training_table.setRowCount(len(self.training_data))

        for i, example in enumerate(self.training_data):
            # File name
            file_name = Path(example["file_path"]).name
            self.training_table.setItem(i, 0, QTableWidgetItem(file_name))

            # Duration
            duration = format_duration(example["duration"])
            self.training_table.setItem(i, 1, QTableWidgetItem(duration))

            # Status
            status = example["status"].title()
            status_item = QTableWidgetItem(status)
            if example["status"] == "accepted":
                status_item.setBackground(Qt.green)
            elif example["status"] == "deleted":
                status_item.setBackground(Qt.red)
            else:
                status_item.setBackground(Qt.yellow)  # For any other status
            self.training_table.setItem(i, 2, status_item)

            # Actions (placeholder for now)
            self.training_table.setItem(i, 3, QTableWidgetItem("View/Edit"))


    def export_training_data(self):
        """Show CSV status - data is now saved automatically on each accept/reject."""
        try:
            csv_path = self.csv_file_edit.text().strip()
            if not csv_path:
                raise ValueError("No CSV file specified")

            csv_path_obj = Path(csv_path)
            if not csv_path_obj.suffix:
                csv_path_obj = csv_path_obj.with_suffix('.csv')

            total_count = 0
            if csv_path_obj.exists() and csv_path_obj.stat().st_size > 0:
                try:
                    with open(csv_path_obj, 'r', newline='', encoding='utf-8') as csvfile:
                        reader = csv.reader(csvfile)
                        total_count = sum(1 for row in reader) - 1  # Subtract header
                        total_count = max(0, total_count)
                except Exception:
                    pass

            QMessageBox.information(
                self,
                "Training Data CSV",
                f"Training data is saved automatically when you accept or reject each file.\n\n"
                f"File: {csv_path_obj}\n"
                f"Total entries: {total_count}"
            )

        except Exception as e:
            QMessageBox.critical(self, "Export Error", str(e))

    def clear_training_data(self):
        """Clear all collected training data."""
        reply = QMessageBox.question(
            self,
            "Clear Training Data",
            "Are you sure you want to clear all collected training data? This cannot be undone.",
            QMessageBox.StandardButton.Yes | QMessageBox.StandardButton.No,
            QMessageBox.StandardButton.No,
        )

        if reply == QMessageBox.StandardButton.Yes:
            self.training_data.clear()
            self.clear_pending_moves()  # Also clear any pending file moves
            self.clear_workers()  # Clear any running workers
            self._update_training_summary()
            self.status_text.append("🗑️ Cleared all training data")

    def _browse_input_directory(self):
        """Browse for input directory."""
        directory = browse_directory(self, "Select Input Directory", self.input_dir_edit.text())
        if directory:
            self.input_dir_edit.setText(directory)

    def _browse_output_directory(self):
        """Browse for output directory."""
        directory = browse_directory(self, "Select Training Audio Directory", self.output_dir_edit.text())
        if directory:
            self.output_dir_edit.setText(directory)

    def _browse_csv_file(self):
        """Browse for CSV file."""
        file_path = browse_save_file(self, "Select Training CSV File", self.csv_file_edit.text(), "CSV Files (*.csv)")
        if file_path:
            self.csv_file_edit.setText(file_path)

    def closeEvent(self, event):
        """Handle window close event."""
        if self.session_active:
            reply = QMessageBox.question(
                self,
                "Active Session",
                "A review session is active. Do you want to finish it first?",
                QMessageBox.StandardButton.Yes | QMessageBox.StandardButton.No,
                QMessageBox.StandardButton.No,
            )

            if reply == QMessageBox.StandardButton.Yes:
                self.finish_session()

        # Execute any pending file moves before closing
        self._execute_pending_moves()

        # Save configuration
        self.save_configuration()

        # Schedule final cleanup to ensure all threads are properly stopped
        from PySide6.QtCore import QTimer
        QTimer.singleShot(100, self._final_cleanup)

        event.accept()

    def _final_cleanup(self):
        """Final cleanup of any remaining threads and workers."""
        print("[FinalCleanup] Performing final cleanup...")

        if getattr(self, "_media_player", None):
            self._media_player.stop()

        self._cleanup_dataset_worker()

        if hasattr(self, 'playback_worker') and self.playback_worker:
            print("[FinalCleanup] Cleaning up playback worker...")
            self.playback_worker.deleteLater()
            self.playback_worker = None

        if hasattr(self, 'playback_thread') and self.playback_thread:
            print("[FinalCleanup] Cleaning up playback thread...")
            if self.playback_thread.isRunning():
                self.playback_thread.quit()
                if not self.playback_thread.wait(500):
                    self.playback_thread.terminate()
            self.playback_thread.deleteLater()
            self.playback_thread = None

        print("[FinalCleanup] Final cleanup completed")


# Main application entry point
if __name__ == "__main__":
    import sys
    from PySide6.QtWidgets import QApplication

    app = QApplication(sys.argv)
    app.setStyle("Fusion")

    # Apply dark theme through the main window
    window = DatasetReviewTool()
    window.show()

    sys.exit(app.exec())
