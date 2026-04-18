# 🎯 Standalone Dataset Review Tool for Whisper AI Fine-tuning

A standalone PySide6 application for creating training datasets by manually correcting automatic transcriptions. This tool is designed to help improve Whisper AI models by collecting high-quality training data from audio files that need manual review and correction.

## ✨ Features

- **🤖 Automatic Transcription**: Uses the latest trained Whisper models for initial transcription
- **✏️ Manual Correction Interface**: Easy-to-use interface for correcting transcriptions
- **💾 Training Data Export**: Appends data to CSV file in Whisper fine-tuning format (accumulates across sessions)
- **🎵 Training audio**: Accepted files are copied as-is to your training output folder (no format conversion)
- **📊 Progress Tracking**: Real-time progress monitoring and session management
- **🔄 Model Management**: Supports both local and HuggingFace Whisper models
- **🎨 Modern Dark UI**: Clean, professional interface with enhanced styling, larger text, and improved usability

## 🚀 Quick Start

### Clone & environment (GitHub)

This repo **does not** include a virtual environment, bundled `ffmpeg`, downloaded models, or your `dataset_review/` workspace—those stay on your machine (see `.gitignore`).

```bash
git clone https://github.com/YOUR_ORG/Review_tool.git
cd Review_tool

# Recommended: use a fresh venv (not the old Lib/ folder if you had one)
python -m venv .venv
.venv\Scripts\activate          # Windows
# source .venv/bin/activate     # macOS / Linux

pip install -r requirements.txt
```

Install **ffmpeg** (for playback): [ffmpeg.org](https://ffmpeg.org/download.html) and ensure `ffplay` is on your `PATH`, or place binaries under `Include/ffmpeg/bin/` if you use that layout locally.

### 1. Installation

```bash
# Navigate to the tool directory
cd /path/to/Review_tool

# Install dependencies
pip install -r requirements.txt

# For audio playback on Windows, ensure ffplay is available
# You can install ffmpeg from: https://ffmpeg.org/download.html

# OPTIONAL: For GPU acceleration (much faster transcription)
# pip uninstall torch torchvision torchaudio
# pip install torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cu121

# NOTE: Without PyTorch, the tool will still work but transcription will be slower
```

### 2. First Launch

```bash
# Main entry point (recommended)
python dataset_review_tool.py

# Alternative entry point
python main.py
```

The tool will create a `dataset_review` directory with the following structure:
```
dataset_review/
├── audio_to_process/    # Place audio files here for review
├── training_audio/      # Accepted audio files for training (referenced in CSV)
├── processed_audio/     # Completed files
├── deleted_audio_files/ # Files marked as no speech
└── skipped_for_later/   # Files skipped during review
```

### 3. Basic Workflow

1. **Load Audio Files**: Place your audio files in the `audio_to_process` directory or use the "Load Audio Files" button
2. **Start Review Session**: Click "Start Review Session" to begin processing
3. **Review Process**:
   - Audio automatically transcribes using your selected model
   - Audio plays automatically for review (with scrubber for seeking)
   - Correct the transcription in the manual correction field
   - Choose one of:
     - ✅ **Accept & Save**: Save corrected transcription and audio for training
     - 🗑️ **Delete**: Mark as no speech (useful for silence/invalid audio)
     - ⏭️ **Skip**: Move to next file without saving
     - 🔄 **Retry**: Retry transcription only (no auto-playback)

4. **Export Training Data**: Use the "Export Dataset" button to append your current session's data to the CSV file (accumulates across sessions)

## 🔧 Configuration

### Model Selection

The tool supports multiple Whisper models:

- **Local Models**: Fine-tuned models stored in a `models/` directory
- **HuggingFace Models**: Pre-trained models like `openai/whisper-small`, `openai/whisper-base`, etc.

**To use a local fine-tuned model:**
1. Place your model files in a `models/` directory
2. The tool will automatically detect and display local models with 🤖 icon
3. Select your fine-tuned model from the dropdown

### Directory Setup

Configure directories in the **Configuration** tab:

- **Input Directory**: Where to load audio files from (`audio_to_process/` by default)
- **Training Audio Output**: Where processed audio files are saved (`training_audio/` by default)
- **Processed Directory**: Where completed files are moved (`processed_audio/` by default)
- **Deleted Directory**: Where files marked as no speech are moved (`deleted_audio_files/` by default)
- **Skipped Directory**: Where skipped files are moved (`skipped_for_later/` by default)
- **Training CSV File**: Where training data CSV is exported (`training_dataset.csv` by default)

### Training Data Settings

- **Audio Format Conversion**: Converts all audio to 16kHz, mono, 16-bit WAV format (required for Whisper training)
- **Include Timestamps**: Add duration, timestamp, and status columns to CSV export

## 📊 Training Data Format

### CSV Format

The CSV file accumulates training data across multiple export sessions:

```csv
file_name,transcription
processed_audio_MASTER/original_filename.wav,"Corrected transcription text here"
processed_audio_MASTER/another_audio_file.wav,"<|nospeech|>"
processed_audio_MASTER/yet_another_file.wav,"Another corrected transcription"
```

### Audio Format

Training audio files are automatically converted to:
- **Format**: WAV (16-bit)
- **Sample Rate**: 16kHz
- **Channels**: Mono
- **Normalization**: Consistent audio levels for better training

## 🎮 Advanced Usage

### Model Management

- **Refresh Models**: Click "🔄 Refresh Models" to scan for new local models
- **Model Priority**: Local models are shown first, then HuggingFace models
- **Model Display**: Local models show 🤖, HuggingFace models show 🌐

### Session Management

- **Progress Tracking**: Real-time progress bar and file counter
- **Session Recovery**: Configuration is saved and restored between sessions

### Audio Scrubber

- **Seek**: Drag the scrubber slider to jump to any position in the audio
- **Play/Pause**: Toggle playback with the Play button or Space
- **Time display**: Current position and total duration shown beside the scrubber

### Keyboard Shortcuts

- **Enter**: Accept & Save (when not typing in correction field)
- **Space**: Play / Pause audio (when not typing in correction field)
- **Esc**: Skip file

## 🛠️ Troubleshooting

### Common Issues

**1. "No audio files found"**
- Ensure audio files are in supported formats: MP3, WAV, FLAC, M4A, OGG, AAC
- Check that files are not corrupted

**2. "Model loading failed"**
- For HuggingFace models: Check internet connection
- For local models: Ensure model files are complete and in correct format
- Try switching to a different model size

**3. "Audio playback failed"**
- Ensure ffplay/ffmpeg is installed and in PATH
- On Windows: Install ffmpeg from https://ffmpeg.org/download.html
- On Linux/Mac: Install ffmpeg using package manager

**4. "CUDA not available"**
- The tool will automatically fall back to CPU if CUDA is not available
- CPU transcription is slower but still functional
- **To enable GPU acceleration:**
  ```bash
  pip uninstall torch torchvision torchaudio
  pip install torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cu121
  ```
- Requires NVIDIA GPU with CUDA 12.1+ installed

### Performance Tips

- **Use smaller models** for faster transcription (base vs large)
- **Enable Flash Attention 2** if using compatible hardware
- **Batch process** files when possible
- **Use SSD storage** for better I/O performance

## 📈 Best Practices for Training Data

1. **Quality over Quantity**: Focus on accurate corrections rather than processing many files
2. **Consistent Transcription Style**: Use consistent formatting and punctuation
3. **Handle Edge Cases**: Mark silence, noise, or unclear audio appropriately
4. **Regular Exports**: Export training data regularly to avoid data loss (CSV accumulates across sessions)
5. **Audio Quality**: Use clear, well-recorded audio when possible
6. **Session Management**: Each review session adds to your training dataset

## 🔧 Development

### Project Structure

```
review_tool/
├── dataset_review_tool.py    # Main application (modular)
├── main.py                   # Alternative entry point
├── workers.py                # Worker thread classes
├── ui_components.py          # UI creation and styling
├── constants.py              # Constants and configuration
├── config_manager.py         # Configuration management
├── model_manager.py          # Model management
├── utils.py                  # Utility functions
├── requirements.txt          # Dependencies
├── README.md                # This file
└── dataset_review/          # Runtime directories
    ├── audio_to_process/
    ├── training_audio/
    ├── processed_audio/
    ├── deleted_audio_files/
    └── skipped_for_later/
```

### Adding New Features

The codebase is fully modular and extensible:

**Core Modules:**
- **`constants.py`**: Application constants and configuration values
- **`workers.py`**: Background worker threads for transcription and playback
- **`ui_components.py`**: UI creation, styling, and layout components
- **`config_manager.py`**: Configuration management and persistence
- **`model_manager.py`**: Model loading and management utilities
- **`utils.py`**: File operations and utility functions

**Adding Features:**
- **New Models**: Add model support in `model_manager.py`
- **New Export Formats**: Extend CSV export in `dataset_review_tool.py`
- **New UI Components**: Add to `ui_components.py` tab creation methods
- **New Workers**: Add background tasks in `workers.py`
- **New Constants**: Add to `constants.py` for reusability

## 📝 License

This tool is designed for research and educational purposes. Please ensure you have appropriate permissions for any audio data you process.

## 🤝 Contributing

Contributions are welcome! Areas for improvement:

- **Batch processing** for multiple files
- **Keyboard shortcuts** for faster workflow
- **Audio visualization** (waveform display)
- **Export format options** (JSON, JSONL, etc.)
- **Integration with MLflow** or other experiment tracking

**Testing:**
- **Test audio processing**: `python test_audio.py`

---

**Made with ❤️ for the AI/ML community**

*For questions or issues, please check the troubleshooting section or create an issue in the project repository.*
