"""
detect.py - Real-time fall + posture detection with smart alerts.

Phase 1: YOLOv8 fall / notfall detection (bounding boxes)
Phase 2: MediaPipe Pose posture classification (standing / sitting / lying)
Phase 3: Fall confirmation, inactivity monitoring, and emergency alert
Phase 4: Screenshot capture, CSV event logging, and alarm sound

Usage:
    python detect.py

Controls:
    q - Quit the application

This script will:
    1. Load the trained YOLOv8 model (best.pt)
    2. Initialize the MediaPipe Pose estimator
    3. Initialize the fall state manager (Phase 3)
    4. Initialize the event logger and alert system (Phase 4)
    5. Open your webcam / video
    6. Run YOLO + Pose + Fall Logic in real-time
    7. Draw bounding boxes, pose skeleton, posture label, and system status
    8. Capture screenshots, log events, and play alarm on emergency
"""

import cv2
import os
from ultralytics import YOLO
from config import (
    BEST_MODEL_PATH,
    CONFIDENCE_THRESHOLD,
    WEBCAM_INDEX,
    CLASS_COLORS,
    SCREENSHOTS_DIR,
    LOGS_DIR,
)
from modules.pose_estimator import PoseEstimator
from modules.fall_logic import FallStateManager
from modules.alert_system import capture_screenshot, play_alarm
from modules.event_logger import EventLogger


def load_model(model_path):
    """Load the trained YOLO model from the given path."""

    if not os.path.exists(model_path):
        print(f"\n[ERROR] Trained model not found at:\n  {model_path}")
        print("\n  Please train the model first by running:")
        print("  → python train_yolo.py\n")
        return None

    print(f"[INFO] Loading model from: {model_path}")
    model = YOLO(model_path)
    return model


def draw_detections(frame, results):
    """
    Draw bounding boxes, labels, and confidence scores on the frame.

    Args:
        frame: The video frame (numpy array)
        results: YOLOv8 detection results
    
    Returns:
        frame: The annotated frame
        fall_detected: True if a 'fall' was detected in this frame
    """
    fall_detected = False

    for result in results:
        boxes = result.boxes  # Get all detected bounding boxes

        for box in boxes:
            # Extract bounding box coordinates
            x1, y1, x2, y2 = map(int, box.xyxy[0])

            # Get confidence score and class
            confidence = float(box.conf[0])
            class_id = int(box.cls[0])
            class_name = result.names[class_id]

            # Skip low-confidence detections
            if confidence < CONFIDENCE_THRESHOLD:
                continue

            # Check if this is a fall detection
            if class_name == "fall":
                fall_detected = True

            # Choose color based on class
            color = CLASS_COLORS.get(class_name, (255, 255, 255))

            # Draw bounding box
            cv2.rectangle(frame, (x1, y1), (x2, y2), color, 2)

            # Create label text: "fall 0.87" or "notfall 0.92"
            label = f"{class_name} {confidence:.2f}"

            # Draw label background
            (text_w, text_h), baseline = cv2.getTextSize(
                label, cv2.FONT_HERSHEY_SIMPLEX, 0.7, 2
            )
            cv2.rectangle(
                frame,
                (x1, y1 - text_h - 10),
                (x1 + text_w, y1),
                color,
                -1,  # filled rectangle
            )

            # Draw label text (white on colored background)
            cv2.putText(
                frame,
                label,
                (x1, y1 - 5),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.7,
                (255, 255, 255),
                2,
            )

    # Return the frame and whether YOLO detected a fall
    # (The old "!! FALL DETECTED !!" banner is replaced by Phase 3 smart status)
    return frame, fall_detected


def draw_posture_label(frame, posture):
    """
    Draw the current posture label on the bottom-left of the frame.

    Args:
        frame:   The video frame
        posture: One of "standing", "sitting", "lying", "unknown"

    Returns:
        frame: The annotated frame
    """
    # Choose a color for each posture
    posture_colors = {
        "standing": (0, 200, 0),      # Green
        "sitting":  (0, 200, 255),    # Orange
        "lying":    (0, 0, 255),      # Red
        "unknown":  (180, 180, 180),  # Gray
    }
    color = posture_colors.get(posture, (255, 255, 255))
    label = f"Posture: {posture}"

    h, w, _ = frame.shape

    # Background rectangle for readability
    (text_w, text_h), baseline = cv2.getTextSize(
        label, cv2.FONT_HERSHEY_SIMPLEX, 0.9, 2
    )
    cv2.rectangle(
        frame,
        (10, h - text_h - 20),
        (10 + text_w + 10, h - 5),
        (0, 0, 0),
        -1,  # filled
    )

    # Draw the posture text
    cv2.putText(
        frame,
        label,
        (15, h - 12),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.9,
        color,
        2,
    )

    return frame


def draw_system_status(frame, state_info):
    """
    Draw the Phase 3 system status banner on the top of the frame.

    Shows:
        SAFE             — green banner
        FALL CONFIRMED   — orange banner with countdown
        EMERGENCY ALERT  — large red flashing-style banner

    Args:
        frame:      The video frame
        state_info: dict returned by FallStateManager.update()

    Returns:
        frame: The annotated frame
    """
    state = state_info["state"]
    message = state_info["message"]

    # Choose banner color based on state
    banner_colors = {
        "safe":   (0, 160, 0),       # Dark green
        "fallen": (0, 140, 255),     # Orange
        "alert":  (0, 0, 220),       # Red
    }
    text_colors = {
        "safe":   (200, 255, 200),   # Light green text
        "fallen": (255, 255, 255),   # White text
        "alert":  (255, 255, 255),   # White text
    }

    bg_color = banner_colors.get(state, (100, 100, 100))
    fg_color = text_colors.get(state, (255, 255, 255))

    # Font settings
    font = cv2.FONT_HERSHEY_SIMPLEX
    font_scale = 1.0 if state != "alert" else 1.3
    thickness = 2 if state != "alert" else 3

    # Measure text size
    (text_w, text_h), baseline = cv2.getTextSize(
        message, font, font_scale, thickness
    )

    # Draw banner background (full width, at the top)
    h, w, _ = frame.shape
    banner_height = text_h + 24
    cv2.rectangle(frame, (0, 0), (w, banner_height), bg_color, -1)

    # Center the text horizontally
    text_x = (w - text_w) // 2
    text_y = text_h + 12

    cv2.putText(
        frame, message, (text_x, text_y),
        font, font_scale, fg_color, thickness
    )

    return frame


def run_detection():
    """Main detection loop — runs YOLO + MediaPipe Pose + Fall Logic on each frame."""

    print("=" * 60)
    print("  SafeStep - Real-Time Fall + Posture + Alert Detection")
    print("  Phase 4: Screenshots, Logging & Alarm")
    print("=" * 60)

    # ── Step 1: Load YOLO model ──
    model = load_model(BEST_MODEL_PATH)
    if model is None:
        return

    # ── Step 2: Initialize MediaPipe Pose estimator ──
    print("[INFO] Initializing MediaPipe Pose estimator...")
    pose_estimator = PoseEstimator()
    print("[INFO] Pose estimator ready.")

    # ── Step 3: Initialize Fall State Manager (Phase 3) ──
    print("[INFO] Initializing fall state manager (10s alert delay)...")
    fall_manager = FallStateManager(alert_delay=10)
    print("[INFO] Fall state manager ready.")

    # ── Step 4: Initialize Event Logger & Alert System (Phase 4) ──
    event_logger = EventLogger(log_dir=LOGS_DIR)
    print("[INFO] Event logger ready.")

    # ── Phase 4 one-time event flags ──
    # These flags ensure screenshot/alarm/logging only happen ONCE per event.
    # They are reset when the person recovers (state goes back to "safe").
    _fall_logged = False       # True after "fall_confirmed" is logged
    _alert_handled = False     # True after screenshot + alarm + alert log
    _recovery_logged = False   # True after "recovered" is logged
    _previous_state = "safe"   # Track state changes between frames

    # ── Step 5: Open webcam / video ──
    VIDEO_PATH = "dataset/twofaa.mp4"   # change this to your video file path

    print(f"[INFO] Opening video file: {VIDEO_PATH}")
    cap = cv2.VideoCapture(VIDEO_PATH)

    if not cap.isOpened():
        print("[ERROR] Could not open webcam!")
        print("  Try changing WEBCAM_INDEX in config.py")
        pose_estimator.release()
        return

    print("[INFO] Video opened successfully.")
    print("[INFO] Press 'q' to quit.\n")

    # ── Step 6: Detection loop ──
    while True:
        ret, frame = cap.read()

        if not ret:
            print("[INFO] End of video or failed to read frame.")
            break

        # --- YOLO: detect fall / notfall ---
        results = model(frame, verbose=False)
        annotated_frame, fall_detected = draw_detections(frame, results)

        # --- MediaPipe: detect posture ---
        posture, landmarks = pose_estimator.estimate(annotated_frame)

        # Draw the pose skeleton on the frame
        annotated_frame = pose_estimator.draw_landmarks(annotated_frame, landmarks)

        # Draw the posture label on the frame
        annotated_frame = draw_posture_label(annotated_frame, posture)

        # --- Phase 3: Smart Fall Logic ---
        # Determine the YOLO class for this frame
        yolo_class = "fall" if fall_detected else "notfall"

        # Get YOLO confidence for logging (highest fall confidence this frame)
        yolo_confidence = None
        for result in results:
            for box in result.boxes:
                conf = float(box.conf[0])
                cls_id = int(box.cls[0])
                cls_name = result.names[cls_id]
                if cls_name == "fall" and conf >= CONFIDENCE_THRESHOLD:
                    if yolo_confidence is None or conf > yolo_confidence:
                        yolo_confidence = conf

        # Update the fall state manager
        state_info = fall_manager.update(yolo_class=yolo_class, posture=posture)
        current_state = state_info["state"]

        # --- Phase 4: One-Time Event Handling ---
        # Log "fall_confirmed" ONCE when state transitions to "fallen"
        if current_state == "fallen" and not _fall_logged:
            event_logger.log_event("fall_confirmed", confidence=yolo_confidence, posture=posture)
            _fall_logged = True
            _recovery_logged = False  # allow recovery logging after next recovery

        # Handle alert ONCE when state transitions to "alert"
        if current_state == "alert" and not _alert_handled:
            # 1) Save screenshot
            capture_screenshot(annotated_frame, save_dir=SCREENSHOTS_DIR)
            # 2) Log the alert event
            event_logger.log_event("alert_triggered", confidence=yolo_confidence, posture=posture)
            # 3) Play alarm sound (blocks briefly — only once)
            play_alarm()
            _alert_handled = True
            _recovery_logged = False  # allow recovery logging

        # Log "recovered" ONCE when state returns to "safe" after a fall/alert
        if current_state == "safe" and _previous_state in ("fallen", "alert") and not _recovery_logged:
            event_logger.log_event("recovered", confidence=yolo_confidence, posture=posture)
            _recovery_logged = True
            # Reset flags so next fall cycle triggers fresh events
            _fall_logged = False
            _alert_handled = False

        _previous_state = current_state

        # Draw the system status banner on the frame
        annotated_frame = draw_system_status(annotated_frame, state_info)

        # Show the frame
        resized_frame = cv2.resize(annotated_frame, (900, 600))
        cv2.imshow("SafeStep - Fall + Posture + Alert Detection", resized_frame)

        # Press 'q' to quit
        if cv2.waitKey(1) & 0xFF == ord("q"):
            print("[INFO] Quitting...")
            break

    # ── Cleanup ──
    cap.release()
    pose_estimator.release()   # Release MediaPipe resources
    cv2.destroyAllWindows()
    print("[INFO] Detection stopped. Goodbye!")


if __name__ == "__main__":
    run_detection()
