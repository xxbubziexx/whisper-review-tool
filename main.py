"""
Main entry point for the Dataset Review Tool.
Delegates to the primary implementation in dataset_review_tool.
"""

import sys
import os

# Configure ffmpeg path for audio playback
ffmpeg_path = os.path.join(os.path.dirname(__file__), "Include", "ffmpeg", "bin")
if os.path.exists(ffmpeg_path):
    os.environ["PATH"] = ffmpeg_path + os.pathsep + os.environ["PATH"]

from PySide6.QtWidgets import QApplication

# Import and run the main application
from dataset_review_tool import DatasetReviewTool

if __name__ == "__main__":
    app = QApplication(sys.argv)
    app.setStyle("Fusion")
    window = DatasetReviewTool()
    window.show()
    sys.exit(app.exec())
