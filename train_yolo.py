"""
train_yolo.py - Train YOLOv8 on the SafeStep fall detection dataset.

Usage:
    python train_yolo.py

This script will:
    1. Load the pre-trained YOLOv8 nano model (yolov8n.pt)
    2. Train it on your fall detection dataset
    3. Save the best model weights to runs/detect/safestep_train/weights/best.pt
"""

from ultralytics import YOLO
from config import (
    BASE_MODEL,
    DATA_YAML,
    EPOCHS,
    IMAGE_SIZE,
    BATCH_SIZE,
    TRAINING_NAME,
    RUNS_DIR,
)


def train():
    """Train YOLOv8 on the fall detection dataset."""

    print("=" * 60)
    print("  SafeStep - YOLOv12 Training")
    print("=" * 60)

    # ── Step 1: Load pre-trained YOLOv8 model ──
    print(f"\n[1/3] Loading base model: {BASE_MODEL}")
    model = YOLO(BASE_MODEL)

    # ── Step 2: Start training ──
    print(f"[2/3] Starting training for {EPOCHS} epochs...")
    print(f"       Dataset config : {DATA_YAML}")
    print(f"       Image size     : {IMAGE_SIZE}")
    print(f"       Batch size     : {BATCH_SIZE}")
    print()

    results = model.train(
        data=DATA_YAML,          # Path to data.yaml
        epochs=EPOCHS,           # Number of training epochs
        imgsz=IMAGE_SIZE,        # Image size
        batch=BATCH_SIZE,        # Batch size
        name=TRAINING_NAME,      # Run name (folder inside runs/detect/)
        project=RUNS_DIR,        # Save runs here
        exist_ok=True,           # Overwrite if run name already exists
        verbose=True,            # Show detailed output
    )

    # ── Step 3: Training complete ──
    print("\n" + "=" * 60)
    print("  Training Complete!")
    print("=" * 60)
    print(f"\n  Best weights saved to:")
    print(f"  → {RUNS_DIR}/detect/{TRAINING_NAME}/weights/best.pt")
    print(f"\n  You can now run detection with:")
    print(f"  → python detect.py")
    print()

    return results


if __name__ == "__main__":
    train()
