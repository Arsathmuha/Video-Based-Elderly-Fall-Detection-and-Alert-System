"""
app.py - SafeStep Dashboard (Streamlit Frontend)

This is a clean, simple, video-based frontend for the SafeStep system.
It integrates existing YOLOv8, MediaPipe Pose, and custom Fall Logic
modules without reimplementing the backend.
"""

import streamlit as st
import cv2
import os
import glob
import time
import tempfile
import pandas as pd
from datetime import datetime

# --- Import backend modules ---
from config import (
    BEST_MODEL_PATH,
    CONFIDENCE_THRESHOLD,
    CLASS_COLORS,
    SCREENSHOTS_DIR,
    LOGS_DIR
)
from ultralytics import YOLO
from modules.pose_estimator import PoseEstimator
from modules.fall_logic import FallStateManager
from modules.alert_system import capture_screenshot, play_alarm
from modules.event_logger import EventLogger

# ─── 1. Helper Functions ───

@st.cache_resource
def load_yolo_model():
    """Load the YOLO model once and cache it across reruns."""
    if not os.path.exists(BEST_MODEL_PATH):
        return None
    return YOLO(BEST_MODEL_PATH)

def draw_detections(frame, results):
    """Draw YOLO bounding boxes and return fall status & confidence."""
    fall_detected = False
    max_fall_conf = None

    for result in results:
        for box in result.boxes:
            x1, y1, x2, y2 = map(int, box.xyxy[0])
            confidence = float(box.conf[0])
            class_id = int(box.cls[0])
            class_name = result.names[class_id]

            if confidence < CONFIDENCE_THRESHOLD:
                continue

            if class_name == "fall":
                fall_detected = True
                if max_fall_conf is None or confidence > max_fall_conf:
                    max_fall_conf = confidence

            color = CLASS_COLORS.get(class_name, (255, 255, 255))
            cv2.rectangle(frame, (x1, y1), (x2, y2), color, 2)

            label = f"{class_name} {confidence:.2f}"
            (tw, th), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.7, 2)
            cv2.rectangle(frame, (x1, y1 - th - 10), (x1 + tw, y1), color, -1)
            cv2.putText(frame, label, (x1, y1 - 5), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)

    return frame, fall_detected, max_fall_conf

def draw_info_overlay(frame, posture, state, message):
    """Draw Posture and System Status directly on the frame."""
    h, w, _ = frame.shape
    font = cv2.FONT_HERSHEY_SIMPLEX

    # Status Banner (Top)
    colors = {"safe": (0, 160, 0), "fallen": (0, 140, 255), "alert": (0, 0, 220)}
    bg_color = colors.get(state, (100, 100, 100))
    scale, thick = (1.3, 3) if state == "alert" else (1.0, 2)
    
    (tw, th), _ = cv2.getTextSize(message, font, scale, thick)
    cv2.rectangle(frame, (0, 0), (w, th + 24), bg_color, -1)
    cv2.putText(frame, message, ((w - tw) // 2, th + 12), font, scale, (255, 255, 255), thick)

    # Posture Label (Bottom Left)
    p_colors = {"standing": (0, 200, 0), "sitting": (0, 200, 255), "lying": (0, 0, 255), "unknown": (180, 180, 180)}
    p_color = p_colors.get(posture, (255, 255, 255))
    p_label = f"Posture: {posture}"
    
    (ptw, pth), _ = cv2.getTextSize(p_label, font, 0.9, 2)
    cv2.rectangle(frame, (10, h - pth - 20), (10 + ptw + 10, h - 5), (0, 0, 0), -1)
    cv2.putText(frame, p_label, (15, h - 12), font, 0.9, p_color, 2)

    return frame

def load_logs():
    """Load latest CSV log file to display."""
    log_files = sorted(glob.glob(os.path.join(LOGS_DIR, "events_*.csv")), reverse=True)
    if log_files:
        try:
            return pd.read_csv(log_files[0])
        except:
            return pd.DataFrame()
    return pd.DataFrame()

def get_latest_screenshot():
    """Get the most recent screenshot in the screenshots directory."""
    screenshots = sorted(glob.glob(os.path.join(SCREENSHOTS_DIR, "*.png")), key=os.path.getmtime, reverse=True)
    return screenshots[0] if screenshots else None

# ─── 2. UI Layout ───

st.set_page_config(page_title="SafeStep Dashboard", layout="wide", initial_sidebar_state="expanded")

# --- Custom CSS for Premium Dashboard ---
st.markdown("""
<style>
    @import url('https://fonts.googleapis.com/css2?family=Inter:wght@300;400;600;700&display=swap');

    html, body, [class*="css"] {
        font-family: 'Inter', sans-serif;
    }

    /* Main Title */
    .dashboard-title {
        font-size: 3.2rem !important;
        font-weight: 700;
        color: #ffffff;
        margin-bottom: 0px;
        text-shadow: 0px 4px 10px rgba(0, 0, 0, 0.5);
    }
    
    .dashboard-subtitle {
        font-size: 1.3rem;
        color: #a0aec0;
        margin-bottom: 25px;
    }

    /* Cards */
    .status-card-safe {
        background: linear-gradient(135deg, #0d3b1e, #1a7431);
        padding: 24px;
        border-radius: 16px;
        border: 1px solid #2f855a;
        box-shadow: 0 4px 20px rgba(26, 116, 49, 0.4);
        color: white;
        text-align: center;
        font-size: 2rem;
        font-weight: 700;
        margin-bottom: 20px;
    }
    .status-card-warning {
        background: linear-gradient(135deg, #744210, #b7791f);
        padding: 24px;
        border-radius: 16px;
        border: 1px solid #d69e2e;
        box-shadow: 0 4px 20px rgba(183, 121, 31, 0.4);
        color: white;
        text-align: center;
        font-size: 2rem;
        font-weight: 700;
        margin-bottom: 20px;
        animation: pulse-warning 2s infinite;
    }
    .status-card-alert {
        background: linear-gradient(135deg, #63171b, #c53030);
        padding: 24px;
        border-radius: 16px;
        border: 1px solid #e53e3e;
        box-shadow: 0 4px 25px rgba(197, 48, 48, 0.6);
        color: white;
        text-align: center;
        font-size: 2rem;
        font-weight: 700;
        margin-bottom: 20px;
        animation: pulse-alert 1s infinite;
    }

    /* Posture Card */
    .posture-card {
        background: #1a202c;
        padding: 18px;
        border-radius: 16px;
        border: 1px solid #2d3748;
        color: #e2e8f0;
        text-align: center;
        font-size: 1.5rem;
        font-weight: 600;
        box-shadow: 0 4px 10px rgba(0,0,0,0.3);
    }
    
    /* Animations */
    @keyframes pulse-warning {
        0% { box-shadow: 0 0 0 0 rgba(214, 158, 46, 0.7); }
        70% { box-shadow: 0 0 0 15px rgba(214, 158, 46, 0); }
        100% { box-shadow: 0 0 0 0 rgba(214, 158, 46, 0); }
    }
    @keyframes pulse-alert {
        0% { box-shadow: 0 0 0 0 rgba(229, 62, 62, 0.8); }
        70% { box-shadow: 0 0 0 20px rgba(229, 62, 62, 0); }
        100% { box-shadow: 0 0 0 0 rgba(229, 62, 62, 0); }
    }

    /* Headers */
    .section-header {
        font-size: 1.6rem;
        font-weight: 600;
        color: #edf2f7;
        border-bottom: 2px solid #2d3748;
        padding-bottom: 12px;
        margin-bottom: 20px;
        margin-top: 10px;
    }
    
    /* Adjust sidebar inputs */
    .stSelectbox label, .stSlider label {
        font-size: 1.1rem !important;
        font-weight: 500 !important;
    }
</style>
""", unsafe_allow_html=True)

st.markdown('<div class="dashboard-title">🛡️ SafeStep Command Center</div>', unsafe_allow_html=True)
st.markdown('<div class="dashboard-subtitle">Real-time AI Fall Detection & Posture Monitoring Dashboard</div>', unsafe_allow_html=True)

# Sidebar: Video Input
st.sidebar.markdown('<div style="font-size: 1.5rem; font-weight: 700; color: #fff; margin-bottom: 20px;">⚙️ Controls</div>', unsafe_allow_html=True)
input_option = st.sidebar.radio("Input Source:", ["Select from Local Dataset", "Upload Video"])

video_path = None
if input_option == "Upload Video":
    uploaded_file = st.sidebar.file_uploader("Upload video file (MP4, AVI)", type=["mp4", "avi", "mov"])
    if uploaded_file is not None:
        tfile = tempfile.NamedTemporaryFile(delete=False, suffix=".mp4")
        tfile.write(uploaded_file.read())
        video_path = tfile.name
else:
    dataset_videos = sorted(glob.glob("dataset/*.mp4") + glob.glob("dataset/*.avi"))
    if dataset_videos:
        selected_vid = st.sidebar.selectbox("Select local video:", [os.path.basename(v) for v in dataset_videos])
        video_path = [v for v in dataset_videos if os.path.basename(v) == selected_vid][0]
    else:
        st.sidebar.warning("No videos found in 'dataset/'.")

st.sidebar.markdown("---")
alert_delay = st.sidebar.slider("Alert Delay (sec):", 3, 30, 10)

st.sidebar.markdown("<br>", unsafe_allow_html=True)
start_btn = st.sidebar.button("▶ START SYSTEM", type="primary", use_container_width=True)

# Main Area
col1, col2 = st.columns([2.5, 1])

with col1:
    st.markdown('<div class="section-header">📹 Live Detection Feed</div>', unsafe_allow_html=True)
    video_placeholder = st.empty()

with col2:
    st.markdown('<div class="section-header">📊 System Status</div>', unsafe_allow_html=True)
    status_box = st.empty()
    posture_box = st.empty()
    
    st.markdown('<div class="section-header">⚡ Action Highlights</div>', unsafe_allow_html=True)
    highlight_box = st.empty()

# ─── 3. Detection Loop ───

if start_btn and video_path:
    model = load_yolo_model()
    if model is None:
        st.error("Model not found! Run training first.")
        st.stop()

    pose_estimator = PoseEstimator()
    fall_manager = FallStateManager(alert_delay=alert_delay)
    event_logger = EventLogger(log_dir=LOGS_DIR)

    cap = cv2.VideoCapture(video_path)
    
    _fall_logged = False
    _alert_handled = False
    _recovery_logged = False
    _previous_state = "safe"

    with col1:
        st.markdown("<br>", unsafe_allow_html=True)
        stop_btn = st.button("⏹ STOP SYSTEM", use_container_width=True)
    
    while cap.isOpened() and not stop_btn:
        ret, frame = cap.read()
        if not ret:
            break

        # 1. YOLO Fall Detection
        results = model(frame, verbose=False)
        annotated_frame, fall_detected, yolo_conf = draw_detections(frame, results)

        # 2. MediaPipe Pose Estimation
        posture, landmarks = pose_estimator.estimate(annotated_frame)
        annotated_frame = pose_estimator.draw_landmarks(annotated_frame, landmarks)

        # 3. Fall Logic State Update
        yolo_class = "fall" if fall_detected else "notfall"
        state_info = fall_manager.update(yolo_class, posture)
        current_state = state_info["state"]
        message = state_info["message"]

        # 4. Integrate Phase 4: Event Triggers
        if current_state == "fallen" and not _fall_logged:
            event_logger.log_event("fall_confirmed", yolo_conf, posture)
            highlight_box.warning(f"⚠️ Fall Confirmed at {datetime.now().strftime('%H:%M:%S')}")
            _fall_logged = True
            _recovery_logged = False

        if current_state == "alert" and not _alert_handled:
            capture_screenshot(annotated_frame, save_dir=SCREENSHOTS_DIR)
            event_logger.log_event("alert_triggered", yolo_conf, posture)
            play_alarm()
            highlight_box.error(f"🚨 ALERT TRIGGERED at {datetime.now().strftime('%H:%M:%S')}!")
            _alert_handled = True
            _recovery_logged = False

        if current_state == "safe" and _previous_state in ("fallen", "alert") and not _recovery_logged:
            event_logger.log_event("recovered", yolo_conf, posture)
            highlight_box.success(f"✅ Recovered at {datetime.now().strftime('%H:%M:%S')}")
            _recovery_logged = True
            _fall_logged = False
            _alert_handled = False

        _previous_state = current_state

        # Draw generic UI on frame
        annotated_frame = draw_info_overlay(annotated_frame, posture, current_state, message)

        # Display Frame
        rgb_frame = cv2.cvtColor(annotated_frame, cv2.COLOR_BGR2RGB)
        video_placeholder.image(rgb_frame, channels="RGB", use_container_width=True)

        # Update Live Sidebar Status
        if current_state == "safe":
            status_box.markdown(
                '<div class="status-card-safe">✔️ SAFE</div>', 
                unsafe_allow_html=True
            )
        elif current_state == "fallen":
            status_box.markdown(
                f'<div class="status-card-warning">⚠️ {message.upper()}</div>', 
                unsafe_allow_html=True
            )
        else:
            status_box.markdown(
                '<div class="status-card-alert">🚨 EMERGENCY ALERT</div>', 
                unsafe_allow_html=True
            )
            
        posture_box.markdown(
            f'<div class="posture-card">👤 Posture: {posture.capitalize()}</div>', 
            unsafe_allow_html=True
        )

    cap.release()
    pose_estimator.release()
    col1.success("Detection Completed.")

# ─── 4. Event Logs & Screenshots ───
st.markdown("<br><br>", unsafe_allow_html=True)
log_col, img_col = st.columns(2)

with log_col:
    st.markdown('<div class="section-header">📝 Recent Event Logs</div>', unsafe_allow_html=True)
    df_logs = load_logs()
    if not df_logs.empty:
        # Increase visibility of dataframe styling utilizing Streamlit configs implicitly via custom CSS and setting use_container_width
        st.dataframe(df_logs.tail(10).iloc[::-1], use_container_width=True, hide_index=True, height=300)
    else:
        st.info("No logs found. Run detection to generate events.")

with img_col:
    st.markdown('<div class="section-header">📸 Latest Alert Screenshot</div>', unsafe_allow_html=True)
    latest_shot = get_latest_screenshot()
    if latest_shot:
        st.image(latest_shot, caption=f"Captured: {os.path.basename(latest_shot)}", use_container_width=True)
    else:
        st.info("No alert screenshots captured yet.")
