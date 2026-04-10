"""
alert_system.py - Screenshot capture and alarm sound for SafeStep.

Phase 4 (Final Phase) of SafeStep — Real-World Emergency Support.

This module provides two key functions:
    1. capture_screenshot() — saves the current frame as a timestamped image
    2. play_alarm()         — plays a Windows-compatible alarm sound

Both functions are designed to be called ONCE per alert event,
not every frame.  The calling code (detect.py) is responsible for
ensuring one-time triggering via state flags.

Usage:
    from modules.alert_system import capture_screenshot, play_alarm

    # When alert is triggered (once):
    capture_screenshot(frame, save_dir="screenshots")
    play_alarm()
"""

import os
import cv2
from datetime import datetime


def capture_screenshot(frame, save_dir="screenshots"):
    """
    Save the current video frame as a PNG image with a timestamp filename.

    Args:
        frame:    The video frame (numpy array from OpenCV).
        save_dir: Folder where screenshots will be stored.
                  Created automatically if it doesn't exist.

    Returns:
        filepath: The full path to the saved screenshot,
                  or None if saving failed.
    """
    try:
        # Create the screenshots folder if it doesn't exist
        os.makedirs(save_dir, exist_ok=True)

        # Generate a timestamp-based filename
        # Example: alert_2026-04-07_19-45-30.png
        timestamp = datetime.now().strftime("%Y-%m-%d_%H-%M-%S")
        filename = f"alert_{timestamp}.png"
        filepath = os.path.join(save_dir, filename)

        # Save the frame as a PNG image
        success = cv2.imwrite(filepath, frame)

        if success:
            print(f"[ALERT] Screenshot saved: {filepath}")
            return filepath
        else:
            print(f"[ERROR] Failed to save screenshot: {filepath}")
            return None

    except Exception as e:
        print(f"[ERROR] Screenshot capture error: {e}")
        return None


def play_alarm():
    """
    Play an alarm sound using Windows winsound module.

    This uses the built-in Windows Beep function — no external
    audio files are needed.

    The alarm plays a sequence of short beeps to grab attention.
    It runs synchronously (blocks briefly), which is acceptable
    since it's only called once per alert event.

    On non-Windows systems, it prints a fallback message instead
    of crashing.
    """
    try:
        import winsound

        # Play 3 short beeps as an alarm pattern
        # winsound.Beep(frequency_hz, duration_ms)
        print("[ALERT] 🔊 Playing alarm sound...")
        winsound.Beep(1000, 300)   # 1000 Hz for 300ms
        winsound.Beep(1500, 300)   # 1500 Hz for 300ms
        winsound.Beep(2000, 500)   # 2000 Hz for 500ms

    except ImportError:
        # Not on Windows — print a fallback message
        print("[ALERT] ⚠ ALARM TRIGGERED (winsound not available on this OS)")

    except Exception as e:
        print(f"[ERROR] Alarm playback error: {e}")
