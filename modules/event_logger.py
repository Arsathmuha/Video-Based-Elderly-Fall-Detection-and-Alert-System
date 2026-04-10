"""
event_logger.py - CSV event logging for SafeStep.

Phase 4 (Final Phase) of SafeStep — Real-World Emergency Support.

Logs important system events to a daily CSV file so that
caregivers or reviewers can see what happened and when.

Events logged:
    - fall_confirmed   — YOLO + posture confirmed a fall
    - alert_triggered  — inactivity timer expired, emergency alert fired
    - recovered        — person recovered from a fall/alert state

Each log entry includes:
    - timestamp       — when the event occurred
    - event_type      — what happened
    - yolo_confidence — YOLO's confidence score (if available)
    - posture         — MediaPipe posture at the time of the event

Log files are stored in:
    logs/events_YYYY-MM-DD.csv

A new file is created each day so old logs are never overwritten.

Usage:
    from modules.event_logger import EventLogger

    logger = EventLogger(log_dir="logs")

    # When an event happens (once):
    logger.log_event("fall_confirmed", confidence=0.87, posture="lying")
    logger.log_event("alert_triggered", confidence=0.91, posture="lying")
    logger.log_event("recovered", confidence=None, posture="standing")
"""

import os
import csv
from datetime import datetime


class EventLogger:
    """
    Logs fall-detection events to daily CSV files.

    Each day gets its own CSV file (e.g. events_2026-04-07.csv).
    The CSV header is written automatically if the file is new.
    Old log files are never overwritten or deleted.
    """

    # CSV column headers
    HEADERS = ["timestamp", "event_type", "yolo_confidence", "posture"]

    def __init__(self, log_dir="logs"):
        """
        Initialize the event logger.

        Args:
            log_dir: Directory where CSV log files will be stored.
                     Created automatically if it doesn't exist.
        """
        self.log_dir = log_dir
        os.makedirs(self.log_dir, exist_ok=True)
        print(f"[INFO] Event logger initialized. Logs dir: {self.log_dir}")

    def _get_log_filepath(self):
        """
        Get the path to today's CSV log file.

        Returns:
            filepath: Full path like 'logs/events_2026-04-07.csv'
        """
        today = datetime.now().strftime("%Y-%m-%d")
        filename = f"events_{today}.csv"
        return os.path.join(self.log_dir, filename)

    def log_event(self, event_type, confidence=None, posture="unknown"):
        """
        Write a single event entry to today's CSV log file.

        Args:
            event_type:  str — the event name
                         (e.g. "fall_confirmed", "alert_triggered", "recovered")
            confidence:  float or None — YOLO confidence score
            posture:     str — current posture classification

        This method is safe to call at any time.  It handles
        file creation, header writing, and error handling internally.
        """
        filepath = self._get_log_filepath()

        try:
            # Check if the file already exists (to decide about writing headers)
            file_exists = os.path.exists(filepath)

            # Open in append mode — never overwrites existing content
            with open(filepath, mode="a", newline="", encoding="utf-8") as csvfile:
                writer = csv.writer(csvfile)

                # Write header row if this is a brand-new file
                if not file_exists:
                    writer.writerow(self.HEADERS)

                # Format the data
                timestamp = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
                conf_str = f"{confidence:.2f}" if confidence is not None else "N/A"

                # Write the event row
                writer.writerow([timestamp, event_type, conf_str, posture])

            print(f"[LOG] Event logged: {event_type} | conf={conf_str} | posture={posture}")

        except Exception as e:
            print(f"[ERROR] Failed to log event: {e}")
