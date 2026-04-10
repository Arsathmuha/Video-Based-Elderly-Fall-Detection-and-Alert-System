"""
config.py - Central configuration for SafeStep project.

All paths, model settings, and hyperparameters are defined here.
Change values here instead of editing individual scripts.
"""

import os

# ──────────────────────────────────────────────
# PATHS
# ──────────────────────────────────────────────

# Root directory of the project (where this file lives)
PROJECT_ROOT = os.path.dirname(os.path.abspath(__file__))

# Dataset paths
DATASET_DIR = os.path.join(PROJECT_ROOT, "dataset", "fall_dataset")
DATA_YAML = os.path.join(DATASET_DIR, "data.yaml")

# Output paths
RUNS_DIR = os.path.join(PROJECT_ROOT, "runs")          # YOLOv8 training outputs
LOGS_DIR = os.path.join(PROJECT_ROOT, "logs")           # CSV event logs
SCREENSHOTS_DIR = os.path.join(PROJECT_ROOT, "screenshots")  # Captured screenshots

# Trained model path (updated after training)
BEST_MODEL_PATH = os.path.join(RUNS_DIR, "safestep_yolo12", "weights", "best.pt")

# ──────────────────────────────────────────────
# TRAINING SETTINGS
# ──────────────────────────────────────────────

# Pre-trained YOLOv8 model to start from
BASE_MODEL = "yolo12n.pt"           # nano model — fast, good for beginners

# Training hyperparameters
EPOCHS = 50                         # Number of training epochs
IMAGE_SIZE = 640                    # Input image size (pixels)
BATCH_SIZE = 16                     # Batch size (-1 for auto)
TRAINING_NAME = "safestep_yolo12"    # Name for the training run

# ──────────────────────────────────────────────
# DETECTION SETTINGS
# ──────────────────────────────────────────────

CONFIDENCE_THRESHOLD = 0.5          # Minimum confidence to show a detection
WEBCAM_INDEX = 0                    # 0 = default webcam

# ──────────────────────────────────────────────
# CLASS NAMES
# ──────────────────────────────────────────────

CLASS_NAMES = ["fall", "notfall"]

# Colors for bounding boxes (BGR format for OpenCV)
# Red for fall, Green for notfall
CLASS_COLORS = {
    "fall": (0, 0, 255),       # Red
    "notfall": (0, 255, 0),    # Green
}
