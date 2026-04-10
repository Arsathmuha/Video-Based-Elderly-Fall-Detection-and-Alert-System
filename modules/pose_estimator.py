"""
pose_estimator.py - Posture detection using MediaPipe Pose.

This module uses MediaPipe's Pose solution to:
    1. Detect 33 body landmarks in a video frame
    2. Calculate key body angles (torso tilt, knee bend)
    3. Classify posture as: standing, sitting, lying, or unknown

How posture classification works:
─────────────────────────────────
We look at TWO main body angles:

  • Torso angle:  The angle between the shoulder → hip line and the
                  vertical axis.  A small angle means the torso is
                  upright; a large angle means it's tilted or horizontal.

  • Knee angle:   The angle at the knee joint (hip → knee → ankle).
                  A straight leg ≈ 170-180°; a bent knee < 130°.

Decision rules:
  ┌─────────────────────────────────────────────────┐
  │  torso_angle > 60°           →  LYING           │
  │  torso_angle < 35° AND                          │
  │      knee_angle > 140°       →  STANDING        │
  │  torso_angle < 50° AND                          │
  │      knee_angle < 130°       →  SITTING         │
  │  everything else             →  UNKNOWN          │
  └─────────────────────────────────────────────────┘

Usage:
    from modules.pose_estimator import PoseEstimator

    estimator = PoseEstimator()
    posture, landmarks = estimator.estimate(frame)
    estimator.release()
"""

import math
import cv2
import mediapipe as mp


# ─────────────────────────────────────────────
# Helper functions for angle math
# ─────────────────────────────────────────────

def calculate_angle(point_a, point_b, point_c):
    """
    Calculate the angle (in degrees) at point_b formed by
    the line segments point_a→point_b and point_b→point_c.

    Each point is a tuple (x, y).

    Example:
        If A is the hip, B is the knee, C is the ankle,
        this returns the knee-bend angle.
    """
    # Vectors from B to A and from B to C
    ba_x = point_a[0] - point_b[0]
    ba_y = point_a[1] - point_b[1]
    bc_x = point_c[0] - point_b[0]
    bc_y = point_c[1] - point_b[1]

    # Dot product and magnitudes
    dot = ba_x * bc_x + ba_y * bc_y
    mag_ba = math.sqrt(ba_x ** 2 + ba_y ** 2)
    mag_bc = math.sqrt(bc_x ** 2 + bc_y ** 2)

    # Avoid division by zero
    if mag_ba * mag_bc == 0:
        return 0.0

    # Clamp to [-1, 1] to handle floating-point errors
    cos_angle = max(-1.0, min(1.0, dot / (mag_ba * mag_bc)))
    angle_deg = math.degrees(math.acos(cos_angle))

    return angle_deg


def calculate_torso_angle(shoulder, hip):
    """
    Calculate how much the torso is tilted from vertical.

    We measure the angle between the shoulder→hip line and a
    perfectly vertical line going straight down from the shoulder.

    Returns:
        angle in degrees (0 = perfectly upright, 90 = horizontal)
    """
    # Vector from shoulder to hip
    dx = hip[0] - shoulder[0]
    dy = hip[1] - shoulder[1]

    # Vertical reference vector (pointing straight down)
    # In image coordinates, "down" is +y
    ref_x = 0
    ref_y = 1  # straight down

    # Dot product with vertical reference
    dot = dx * ref_x + dy * ref_y  # simplifies to just dy
    mag = math.sqrt(dx ** 2 + dy ** 2)

    if mag == 0:
        return 0.0

    cos_angle = max(-1.0, min(1.0, dot / mag))
    angle_deg = math.degrees(math.acos(cos_angle))

    return angle_deg


# ─────────────────────────────────────────────
# Main PoseEstimator class
# ─────────────────────────────────────────────

class PoseEstimator:
    """
    Wraps MediaPipe Pose to detect body landmarks and classify posture.

    Usage:
        estimator = PoseEstimator()
        posture, landmarks = estimator.estimate(frame)
        estimator.release()   # call when done
    """

    def __init__(self, min_detection_confidence=0.5, min_tracking_confidence=0.5):
        """
        Initialize the MediaPipe Pose model.

        Args:
            min_detection_confidence: Minimum confidence for initial detection (0-1)
            min_tracking_confidence:  Minimum confidence for landmark tracking (0-1)
        """
        self.mp_pose = mp.solutions.pose
        self.mp_drawing = mp.solutions.drawing_utils

        # Create the Pose object (this loads the model)
        self.pose = self.mp_pose.Pose(
            static_image_mode=False,       # False = video mode (faster tracking)
            model_complexity=1,            # 0=lite, 1=full, 2=heavy
            min_detection_confidence=min_detection_confidence,
            min_tracking_confidence=min_tracking_confidence,
        )

        # Thresholds for posture classification (in degrees)
        self.TORSO_LYING_THRESHOLD = 60     # torso tilt > 60° → lying
        self.TORSO_UPRIGHT_THRESHOLD = 35   # torso tilt < 35° → upright
        self.TORSO_SITTING_THRESHOLD = 50   # torso tilt < 50° → could be sitting
        self.KNEE_STRAIGHT_THRESHOLD = 140  # knee angle > 140° → legs straight
        self.KNEE_BENT_THRESHOLD = 130      # knee angle < 130° → legs bent

    def estimate(self, frame):
        """
        Detect pose landmarks and classify posture for a single frame.

        Args:
            frame: BGR image (numpy array from OpenCV)

        Returns:
            posture:   str — one of "standing", "sitting", "lying", "unknown"
            landmarks: MediaPipe landmark object (or None if no person found)
        """
        # MediaPipe expects RGB images
        rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)

        # Run pose detection
        results = self.pose.process(rgb_frame)

        # If no person detected, return unknown
        if results.pose_landmarks is None:
            return "unknown", None

        landmarks = results.pose_landmarks

        # Get image dimensions (needed to convert normalized coords to pixels)
        h, w, _ = frame.shape

        # ── Extract key landmark positions ──
        # MediaPipe landmark indices:
        #   11 = left shoulder,  12 = right shoulder
        #   23 = left hip,       24 = right hip
        #   25 = left knee,      26 = right knee
        #   27 = left ankle,     28 = right ankle

        lm = landmarks.landmark

        # Use the midpoint of left+right for more stable readings
        shoulder = self._midpoint(lm[11], lm[12], w, h)
        hip      = self._midpoint(lm[23], lm[24], w, h)
        knee     = self._midpoint(lm[25], lm[26], w, h)
        ankle    = self._midpoint(lm[27], lm[28], w, h)

        # ── Calculate angles ──
        torso_angle = calculate_torso_angle(shoulder, hip)
        knee_angle  = calculate_angle(hip, knee, ankle)

        # ── Classify posture ──
        posture = self._classify(torso_angle, knee_angle)

        return posture, landmarks

    def draw_landmarks(self, frame, landmarks):
        """
        Draw the pose skeleton on the frame.

        Args:
            frame:     BGR image to draw on
            landmarks: MediaPipe pose landmarks

        Returns:
            frame: The annotated frame
        """
        if landmarks is None:
            return frame

        self.mp_drawing.draw_landmarks(
            frame,
            landmarks,
            self.mp_pose.POSE_CONNECTIONS,
            # Landmark dot style
            self.mp_drawing.DrawingSpec(
                color=(0, 255, 255),  # Cyan dots
                thickness=2,
                circle_radius=3,
            ),
            # Connection line style
            self.mp_drawing.DrawingSpec(
                color=(255, 200, 0),  # Light blue lines
                thickness=2,
            ),
        )
        return frame

    def release(self):
        """Release MediaPipe resources. Call this when you're done."""
        self.pose.close()

    # ─────────────────────────────────────────
    # Private helper methods
    # ─────────────────────────────────────────

    def _midpoint(self, lm1, lm2, img_w, img_h):
        """
        Calculate the pixel midpoint of two landmarks.

        MediaPipe landmarks have normalized coordinates (0-1),
        so we multiply by image width/height to get pixels.

        Returns:
            (x, y) tuple in pixel coordinates
        """
        x = int((lm1.x + lm2.x) / 2 * img_w)
        y = int((lm1.y + lm2.y) / 2 * img_h)
        return (x, y)

    def _classify(self, torso_angle, knee_angle):
        """
        Classify posture based on torso tilt and knee bend angles.

        Args:
            torso_angle: Angle of torso from vertical (degrees)
            knee_angle:  Angle at the knee joint (degrees)

        Returns:
            str: "standing", "sitting", "lying", or "unknown"
        """
        # ── Rule 1: Lying down ──
        # If the torso is very tilted (close to horizontal), person is lying
        if torso_angle > self.TORSO_LYING_THRESHOLD:
            return "lying"

        # ── Rule 2: Standing ──
        # Torso is fairly upright AND legs are straight
        if torso_angle < self.TORSO_UPRIGHT_THRESHOLD and knee_angle > self.KNEE_STRAIGHT_THRESHOLD:
            return "standing"

        # ── Rule 3: Sitting ──
        # Torso is somewhat upright BUT knees are bent
        if torso_angle < self.TORSO_SITTING_THRESHOLD and knee_angle < self.KNEE_BENT_THRESHOLD:
            return "sitting"

        # ── Default: Unknown ──
        # Transitional pose or ambiguous position
        return "unknown"
