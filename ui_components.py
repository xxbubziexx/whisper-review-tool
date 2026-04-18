"""
UI components and styling for the Dataset Review Tool.
Contains tab creation methods and styling utilities.
"""

import os
from pathlib import Path

from PySide6.QtWidgets import (
    QWidget, QVBoxLayout, QHBoxLayout, QLabel, QPushButton,
    QTextEdit, QComboBox, QLineEdit, QMessageBox, QProgressBar,
    QGroupBox, QFormLayout, QSplitter, QScrollArea, QCheckBox,
    QSpinBox, QFileDialog, QTabWidget, QTableWidget, QTableWidgetItem,
    QHeaderView, QAbstractItemView, QSlider,
)
from PySide6.QtCore import Qt, Signal, QThread, QObject, QTimer
from PySide6.QtGui import QFont, QIcon, QPixmap, QPalette, QTextOption
from PySide6.QtWidgets import QStyle, QStyleOptionSlider

from constants import (
    APP_NAME, WINDOW_SIZE, WINDOW_POSITION,
    COLOR_PRIMARY, COLOR_SUCCESS, COLOR_ERROR, COLOR_WARNING,
    DEFAULT_FONT_SIZE, DEFAULT_FONT_SIZE_LARGE, DEFAULT_FONT_SIZE_XLARGE,
    DEFAULT_FONT_FAMILY
)


class ClickableSlider(QSlider):
    """Slider that jumps to click position on the track."""

    def mousePressEvent(self, event):
        if event.button() == Qt.MouseButton.LeftButton and self.maximum() > 0:
            opt = QStyleOptionSlider()
            self.initStyleOption(opt)
            gr = self.style().subControlRect(
                QStyle.ComplexControl.CC_Slider,
                opt,
                QStyle.SubControl.SC_SliderGroove,
                self,
            )
            if gr.contains(event.position().toPoint()):
                val = self.style().sliderValueFromPosition(
                    self.minimum(),
                    self.maximum(),
                    event.position().toPoint().x() - gr.x(),
                    gr.width(),
                    opt.upsideDown,
                )
                self.setValue(val)
                event.accept()
                return
        super().mousePressEvent(event)


class UIDatasetReviewTool(QWidget):
    """Enhanced Review Tool for Dataset Creation."""

    # Signals for main application integration
    status_update = Signal(str)
    progress_update = Signal(int, str)
    session_finished = Signal()

    def __init__(self, config_manager, model_manager, parent=None):
        super().__init__(parent)

        # Initialize managers
        self.config_manager = config_manager
        self.model_manager = model_manager

        # Session state
        self.session_active = False
        self.current_file_index = 0
        self.audio_files = []
        self.training_data = []  # Store training examples
        self.pending_moves = []  # Track file moves to execute at session end

        # Workers and threads
        self.dataset_worker = None
        self.playback_worker = None
        self.dataset_thread = None
        self.playback_thread = None

        # Directories (now under Review_Tool)
        self.base_dir = Path("dataset_review")
        self.audio_to_process_dir = self.base_dir / "audio_to_process"
        self.audio_output_dir = self.base_dir / "training_audio"
        self.processed_dir = self.base_dir / "processed_audio"
        self.deleted_dir = self.base_dir / "deleted_audio_files"
        self.skipped_dir = self.base_dir / "skipped_for_later"

        # Create directories
        self._create_directories()


        self.setup_ui()
        self.load_configuration()
        self.refresh_models()

    def clear_pending_moves(self):
        """Clear any pending file moves."""
        self.pending_moves.clear()

    def clear_workers(self):
        """Clear any existing worker threads."""
        if hasattr(self, 'dataset_worker') and self.dataset_worker:
            self.dataset_worker.deleteLater()
            self.dataset_worker = None
        if hasattr(self, 'dataset_thread') and self.dataset_thread:
            self.dataset_thread.deleteLater()
            self.dataset_thread = None
        if hasattr(self, 'playback_worker') and self.playback_worker:
            self.playback_worker.deleteLater()
            self.playback_worker = None
        if hasattr(self, 'playback_thread') and self.playback_thread:
            self.playback_thread.deleteLater()
            self.playback_thread = None

    def _create_directories(self):
        """Create necessary directories for dataset creation."""
        directories = [
            self.audio_to_process_dir,
            self.audio_output_dir,
            self.processed_dir,
            self.deleted_dir,
            self.skipped_dir,
        ]

        for directory in directories:
            directory.mkdir(parents=True, exist_ok=True)

    def _apply_dark_theme(self):
        """Apply consistent dark theme styling to the application."""
        self.setStyleSheet(f"""
            QWidget {{
                background-color: #2d2d2d;
                color: #ffffff;
                font-family: {DEFAULT_FONT_FAMILY};
                font-size: {DEFAULT_FONT_SIZE}pt;
            }}

            QGroupBox {{
                font-weight: bold;
                font-size: {DEFAULT_FONT_SIZE_LARGE}pt;
                border: 2px solid #555;
                border-radius: 8px;
                margin-top: 15px;
                padding-top: 15px;
                background-color: #363636;
            }}

            QGroupBox::title {{
                subcontrol-origin: margin;
                left: 15px;
                padding: 5px 10px;
                color: #ffffff;
                background-color: #2d2d2d;
                border-radius: 4px;
            }}

            QPushButton {{
                padding: 10px 20px;
                border-radius: 6px;
                font-size: {DEFAULT_FONT_SIZE_LARGE}pt;
                font-weight: 500;
                min-width: 90px;
                background-color: {COLOR_PRIMARY};
                color: #ffffff;
                border: none;
            }}

            QPushButton:hover {{
                background-color: #357abd;
            }}

            QPushButton:pressed {{
                background-color: #2e5f8f;
            }}

            QPushButton:disabled {{
                background-color: #444;
                color: #888;
            }}

            QTextEdit, QLineEdit, QComboBox {{
                background-color: #3d3d3d;
                border: 2px solid #555;
                border-radius: 6px;
                padding: 8px;
                color: #ffffff;
                font-size: {DEFAULT_FONT_SIZE_LARGE}pt;
                selection-background-color: {COLOR_PRIMARY};
            }}

            QTextEdit:focus, QLineEdit:focus, QComboBox:focus {{
                border-color: {COLOR_PRIMARY};
            }}

            QProgressBar {{
                border: 2px solid #555;
                border-radius: 8px;
                text-align: center;
                color: #ffffff;
                font-weight: bold;
                background-color: #363636;
            }}

            QProgressBar::chunk {{
                background-color: {COLOR_SUCCESS};
                border-radius: 6px;
            }}

            QTabWidget::pane {{
                border: 2px solid #555;
                border-radius: 8px;
                background-color: #363636;
            }}

            QTabBar::tab {{
                background-color: #444;
                color: #ffffff;
                padding: 10px 15px;
                margin-right: 2px;
                border-top-left-radius: 6px;
                border-top-right-radius: 6px;
            }}

            QTabBar::tab:selected {{
                background-color: {COLOR_PRIMARY};
                color: #ffffff;
            }}

            QTabBar::tab:hover {{
                background-color: #555;
            }}

            QLabel {{
                color: #ffffff;
                font-size: {DEFAULT_FONT_SIZE}pt;
            }}

            QCheckBox {{
                spacing: 8px;
                color: #ffffff;
            }}

            QCheckBox::indicator {{
                width: 18px;
                height: 18px;
            }}

            QTableWidget {{
                background-color: #3d3d3d;
                alternate-background-color: #363636;
                border: 2px solid #555;
                border-radius: 6px;
                gridline-color: #555;
            }}

            QTableWidget::item {{
                padding: 8px;
                border-bottom: 1px solid #444;
            }}

            QTableWidget::item:selected {{
                background-color: {COLOR_PRIMARY};
            }}

            QHeaderView::section {{
                background-color: #444;
                color: #ffffff;
                padding: 10px;
                border: none;
                font-weight: bold;
            }}

            QScrollArea {{
                border: 2px solid #555;
                border-radius: 6px;
                background-color: #363636;
            }}

            QScrollBar:vertical {{
                background: #2d2d2d;
                width: 14px;
                margin: 2px;
                border-radius: 7px;
            }}

            QScrollBar::handle:vertical {{
                background: #555;
                min-height: 20px;
                border-radius: 7px;
            }}

            QScrollBar::handle:vertical:hover {{
                background: #666;
            }}

            QScrollBar::add-line:vertical, QScrollBar::sub-line:vertical {{
                height: 0px;
            }}

            QSlider::groove:horizontal {{
                border: 1px solid #555;
                height: 8px;
                background: #363636;
                border-radius: 4px;
            }}

            QSlider::handle:horizontal {{
                background: {COLOR_PRIMARY};
                border: 1px solid #555;
                width: 14px;
                margin: -4px 0;
                border-radius: 7px;
            }}

            QSlider::handle:horizontal:hover {{
                background: #357abd;
            }}

            QSlider::sub-page:horizontal {{
                background: {COLOR_PRIMARY};
                border-radius: 4px;
            }}
        """)

    def setup_ui(self):
        """Setup the enhanced UI for dataset creation."""
        self.setWindowTitle(APP_NAME)
        self.setGeometry(*WINDOW_POSITION, *WINDOW_SIZE)
        self._apply_dark_theme()

        layout = QVBoxLayout(self)
        layout.setSpacing(10)
        layout.setContentsMargins(15, 15, 15, 15)

        # Header
        header = QLabel(f"🎯 {APP_NAME}")
        header.setAlignment(Qt.AlignCenter)
        header.setStyleSheet(f"""
            QLabel {{
                font-size: 18pt;
                font-weight: bold;
                color: {COLOR_PRIMARY};
                margin: 15px;
            }}
        """)
        layout.addWidget(header)

        # Create tab widget for organized sections
        self.tab_widget = QTabWidget()

        # Configuration Tab
        self._create_config_tab()

        # Review Tab
        self._create_review_tab()

        # Training Data Tab
        self._create_training_data_tab()

        layout.addWidget(self.tab_widget)
        self.setLayout(layout)

    def _create_config_tab(self):
        """Create the configuration tab."""
        config_tab = QWidget()
        config_layout = QVBoxLayout(config_tab)

        # Model Configuration
        model_group = QGroupBox("🤖 Model Configuration")
        model_layout = QFormLayout(model_group)

        self.model_combo = QComboBox()
        self.model_combo.setEditable(True)
        self.model_combo.setMinimumHeight(30)
        model_layout.addRow("Transcription Model:", self.model_combo)

        self.refresh_models_btn = QPushButton("🔄 Refresh Models")
        self.refresh_models_btn.clicked.connect(self.refresh_models)
        model_layout.addRow("", self.refresh_models_btn)

        config_layout.addWidget(model_group)

        # Directory Configuration
        dir_group = QGroupBox("📁 Directory Configuration")
        dir_layout = QFormLayout(dir_group)

        # Input directory
        input_dir_layout = QHBoxLayout()
        self.input_dir_edit = QLineEdit(str(self.audio_to_process_dir))
        self.browse_input_btn = QPushButton("Browse...")
        self.browse_input_btn.clicked.connect(self._browse_input_directory)
        input_dir_layout.addWidget(self.input_dir_edit)
        input_dir_layout.addWidget(self.browse_input_btn)
        dir_layout.addRow("Input Directory:", input_dir_layout)

        # Output directories
        output_dir_layout = QHBoxLayout()
        self.output_dir_edit = QLineEdit(str(self.audio_output_dir))
        self.browse_output_btn = QPushButton("Browse...")
        self.browse_output_btn.clicked.connect(self._browse_output_directory)
        output_dir_layout.addWidget(self.output_dir_edit)
        output_dir_layout.addWidget(self.browse_output_btn)
        dir_layout.addRow("Training Audio Output:", output_dir_layout)

        config_layout.addWidget(dir_group)

        # Training Data Configuration
        training_group = QGroupBox("📊 Training Data Settings")
        training_layout = QFormLayout(training_group)

        self.csv_file_edit = QLineEdit("training_dataset.csv")
        self.browse_csv_btn = QPushButton("Browse...")
        self.browse_csv_btn.clicked.connect(self._browse_csv_file)

        csv_layout = QHBoxLayout()
        csv_layout.addWidget(self.csv_file_edit)
        csv_layout.addWidget(self.browse_csv_btn)
        training_layout.addRow("Training CSV File:", csv_layout)

        self.include_timestamps_cb = QCheckBox("Include timestamps in output")
        self.include_timestamps_cb.setChecked(False)
        training_layout.addRow("", self.include_timestamps_cb)

        config_layout.addWidget(training_group)

        # Control buttons
        control_layout = QHBoxLayout()

        self.load_files_btn = QPushButton("📂 Load Audio Files")
        self.load_files_btn.clicked.connect(self.load_audio_files)
        control_layout.addWidget(self.load_files_btn)

        self.start_session_btn = QPushButton("🚀 Start Review Session")
        self.start_session_btn.clicked.connect(self.start_review_session)
        self.start_session_btn.setStyleSheet(f"QPushButton {{ background-color: {COLOR_SUCCESS}; font-weight: bold; }}")
        control_layout.addWidget(self.start_session_btn)

        config_layout.addLayout(control_layout)

        self.tab_widget.addTab(config_tab, "⚙️ Configuration")

    def _create_review_tab(self):
        """Create the main review tab."""
        review_tab = QWidget()
        review_layout = QVBoxLayout(review_tab)

        # Progress section
        progress_group = QGroupBox("📈 Session Progress")
        progress_layout = QVBoxLayout(progress_group)

        self.progress_bar = QProgressBar()
        self.progress_bar.setRange(0, 100)
        progress_layout.addWidget(self.progress_bar)

        self.progress_label = QLabel("Ready to start session")
        self.progress_label.setStyleSheet("font-weight: bold; margin: 5px;")
        progress_layout.addWidget(self.progress_label)

        self.file_progress_label = QLabel("0 / 0 files")
        progress_layout.addWidget(self.file_progress_label)

        review_layout.addWidget(progress_group)

        # Current file section
        current_group = QGroupBox("🎵 Current File Review")
        current_layout = QVBoxLayout(current_group)

        # File info
        file_info_layout = QHBoxLayout()
        self.current_file_label = QLabel("No file loaded")
        self.current_file_label.setStyleSheet("font-weight: bold; color: #4CAF50;")
        file_info_layout.addWidget(self.current_file_label)

        self.audio_duration_label = QLabel("Duration: --:--")
        file_info_layout.addWidget(self.audio_duration_label)

        self.play_audio_btn = QPushButton("🔊 Play")
        self.play_audio_btn.setToolTip("Play / Pause (Space)")
        self.play_audio_btn.clicked.connect(self.play_current_audio)
        self.play_audio_btn.setEnabled(False)
        file_info_layout.addWidget(self.play_audio_btn)

        current_layout.addLayout(file_info_layout)

        # Audio scrubber
        scrubber_layout = QHBoxLayout()
        self.scrubber_position_label = QLabel("0:00")
        self.scrubber_position_label.setMinimumWidth(45)
        self.scrubber_position_label.setStyleSheet("color: #aaa;")
        scrubber_layout.addWidget(self.scrubber_position_label)

        self.audio_scrubber = ClickableSlider(Qt.Orientation.Horizontal)
        self.audio_scrubber.setRange(0, 0)
        self.audio_scrubber.setValue(0)
        self.audio_scrubber.setEnabled(False)
        self.audio_scrubber.setToolTip("Click or drag to seek")
        scrubber_layout.addWidget(self.audio_scrubber, 1)

        self.scrubber_duration_label = QLabel("0:00")
        self.scrubber_duration_label.setMinimumWidth(45)
        self.scrubber_duration_label.setStyleSheet("color: #aaa;")
        scrubber_layout.addWidget(self.scrubber_duration_label)

        current_layout.addLayout(scrubber_layout)

        # Transcription display and editing
        transcription_layout = QVBoxLayout()

        self.auto_transcription_text = QTextEdit()
        self.auto_transcription_text.setPlaceholderText("Automatic transcription will appear here...")
        self.auto_transcription_text.setMaximumHeight(100)
        self.auto_transcription_text.setReadOnly(True)
        self.auto_transcription_text.setWordWrapMode(QTextOption.WrapMode.WordWrap)
        # Increase font size for better readability
        auto_font = self.auto_transcription_text.font()
        auto_font.setPointSize(DEFAULT_FONT_SIZE_LARGE)
        self.auto_transcription_text.setFont(auto_font)
        transcription_layout.addWidget(QLabel("🤖 Automatic Transcription:"))
        transcription_layout.addWidget(self.auto_transcription_text)

        self.manual_transcription_text = QTextEdit()
        self.manual_transcription_text.setPlaceholderText("Correct the transcription here for training data...")
        self.manual_transcription_text.setMinimumHeight(150)
        self.manual_transcription_text.setWordWrapMode(QTextOption.WrapMode.WordWrap)
        self.manual_transcription_text.setAcceptRichText(False)
        # Increase font size for better readability
        manual_font = self.manual_transcription_text.font()
        manual_font.setPointSize(DEFAULT_FONT_SIZE_XLARGE)
        self.manual_transcription_text.setFont(manual_font)
        transcription_layout.addWidget(QLabel("✏️ Manual Correction:"))
        transcription_layout.addWidget(self.manual_transcription_text)

        current_layout.addLayout(transcription_layout)
        review_layout.addWidget(current_group)

        # Action buttons
        action_layout = QHBoxLayout()

        self.accept_btn = QPushButton("✅ Accept & Save")
        self.accept_btn.setToolTip("Accept correction and save (Enter)")
        self.accept_btn.clicked.connect(self.accept_correction)
        self.accept_btn.setEnabled(False)
        self.accept_btn.setStyleSheet(f"QPushButton {{ background-color: {COLOR_SUCCESS}; font-weight: bold; }}")
        action_layout.addWidget(self.accept_btn)

        self.reject_btn = QPushButton("🗑️ Delete (No Speech)")
        self.reject_btn.clicked.connect(self.reject_file)
        self.reject_btn.setEnabled(False)
        self.reject_btn.setStyleSheet(f"QPushButton {{ background-color: {COLOR_ERROR}; font-weight: bold; }}")
        action_layout.addWidget(self.reject_btn)

        self.skip_btn = QPushButton("⏭️ Skip File")
        self.skip_btn.setToolTip("Skip file (Esc)")
        self.skip_btn.clicked.connect(self.skip_file)
        self.skip_btn.setEnabled(False)
        action_layout.addWidget(self.skip_btn)

        self.retry_btn = QPushButton("🔄 Retry Transcription")
        self.retry_btn.clicked.connect(self.retry_transcription)
        self.retry_btn.setEnabled(False)
        action_layout.addWidget(self.retry_btn)

        review_layout.addLayout(action_layout)

        # Status display
        self.status_text = QTextEdit()
        self.status_text.setMaximumHeight(150)
        self.status_text.document().setMaximumBlockCount(500)  # Limit lines to prevent memory growth
        self.status_text.setPlaceholderText(
            "Status messages will appear here...\n"
            "Shortcuts: Enter=Accept, Space=Play, Esc=Skip"
        )
        review_layout.addWidget(QLabel("📋 Status:"))
        review_layout.addWidget(self.status_text)

        self.tab_widget.addTab(review_tab, "🎵 Review Session")

    def _create_training_data_tab(self):
        """Create the training data management tab."""
        training_tab = QWidget()
        training_layout = QVBoxLayout(training_tab)

        # Training data summary
        summary_group = QGroupBox("📊 Training Data Summary")
        summary_layout = QVBoxLayout(summary_group)

        self.training_summary_label = QLabel("No training data collected yet")
        self.training_summary_label.setStyleSheet("font-size: 12px; color: #ccc;")
        summary_layout.addWidget(self.training_summary_label)

        self.training_table = QTableWidget(0, 4)
        self.training_table.setHorizontalHeaderLabels(["File", "Duration", "Status", "Actions"])
        self.training_table.horizontalHeader().setSectionResizeMode(QHeaderView.Stretch)
        self.training_table.setSelectionBehavior(QAbstractItemView.SelectRows)
        self.training_table.setAlternatingRowColors(True)
        summary_layout.addWidget(self.training_table)

        training_layout.addWidget(summary_group)

        # Export controls
        export_group = QGroupBox("💾 Export Training Data")
        export_layout = QHBoxLayout(export_group)

        self.export_btn = QPushButton("📤 Export Dataset")
        self.export_btn.clicked.connect(self.export_training_data)
        export_layout.addWidget(self.export_btn)

        self.clear_data_btn = QPushButton("🗑️ Clear All Data")
        self.clear_data_btn.clicked.connect(self.clear_training_data)
        self.clear_data_btn.setStyleSheet(f"QPushButton {{ background-color: {COLOR_ERROR}; font-weight: bold; }}")
        export_layout.addWidget(self.clear_data_btn)

        training_layout.addWidget(export_group)

        self.tab_widget.addTab(training_tab, "📚 Training Data")
