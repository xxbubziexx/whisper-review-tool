#!/usr/bin/env python3
"""
Test script to verify audio file processing and identify issues.
"""

import os
import sys
from pathlib import Path

# Add current directory to path for imports
sys.path.insert(0, os.path.dirname(__file__))

def test_audio_file(audio_path):
    """Test if an audio file can be loaded and processed correctly."""
    print(f"\n🧪 Testing audio file: {audio_path}")

    try:
        from pydub import AudioSegment
        import numpy as np

        # Test 1: Load with pydub
        print("  📥 Testing pydub loading...")
        audio = AudioSegment.from_file(str(audio_path))
        print(f"    ✅ Pydub loaded: {audio.duration_seconds:.2f}s, {audio.channels}ch, {audio.frame_rate}Hz")

        # Test 2: Convert to training format
        print("  🔄 Testing format conversion...")
        converted_audio = audio.set_channels(1).set_frame_rate(16000).set_sample_width(2)
        print(f"    ✅ Converted: {converted_audio.channels}ch, {converted_audio.frame_rate}Hz, {converted_audio.sample_width*8}bit")

        # Test 3: Export test file
        test_output = Path("test_output.wav")
        converted_audio.export(str(test_output), format="wav")
        file_size = test_output.stat().st_size
        print(f"    💾 Test export: {file_size} bytes")

        # Test 4: Verify file is readable
        test_audio = AudioSegment.from_file(str(test_output))
        print(f"    ✅ Test file readable: {test_audio.duration_seconds:.2f}s")

        # Cleanup
        test_output.unlink()
        print("    🗑️ Test file cleaned up")

        return True

    except Exception as e:
        print(f"    ❌ Error: {str(e)}")
        return False

def main():
    """Main test function."""
    print("🎵 Audio Processing Test Suite")
    print("=" * 50)

    # Test files in audio_to_process directory
    audio_dir = Path("dataset_review/audio_to_process")
    if not audio_dir.exists():
        print(f"❌ Audio directory not found: {audio_dir}")
        return

    audio_files = list(audio_dir.glob("*.*"))
    if not audio_files:
        print(f"❌ No audio files found in: {audio_dir}")
        return

    print(f"📁 Found {len(audio_files)} files in {audio_dir}")

    success_count = 0
    for audio_file in audio_files[:3]:  # Test first 3 files
        if test_audio_file(audio_file):
            success_count += 1

    print(f"\n📊 Test Results: {success_count}/{min(3, len(audio_files))} files processed successfully")

    if success_count > 0:
        print("✅ Audio processing appears to be working correctly!")
        print("🎯 Try running: python dataset_review_tool.py")
    else:
        print("❌ Audio processing has issues - check the error messages above")

if __name__ == "__main__":
    main()
