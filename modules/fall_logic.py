"""
fall_logic.py - Smart fall confirmation and inactivity monitoring.

Phase 3 of SafeStep: Makes the system intelligent by adding:
    1. Fall confirmation  — YOLO says "fall" AND posture is "lying"
    2. Inactivity timer   — if fallen state persists for N seconds
    3. Emergency alert    — triggered when timer expires

State diagram:
─────────────────────────────────────────────────────
    ┌──────┐   fall confirmed   ┌────────┐   timer expired   ┌───────┐
    │ SAFE │ ─────────────────► │ FALLEN │ ─────────────────► │ ALERT │
    └──────┘                    └────────┘                    └───────┘
        ▲          recovered         │                            │
        └────────────────────────────┘                            │
        ▲                       recovered                         │
        └─────────────────────────────────────────────────────────┘
─────────────────────────────────────────────────────

Usage:
    from modules.fall_logic import FallStateManager

    fsm = FallStateManager(alert_delay=10)

    # Inside your detection loop (called every frame):
    state_info = fsm.update(yolo_class="fall", posture="lying")
    print(state_info["state"])       # "safe", "fallen", or "alert"
    print(state_info["countdown"])   # seconds remaining, or None
"""

import time


class FallStateManager:
    """
    Manages the fall-detection state machine.

    States:
        "safe"   — No confirmed fall. Person is fine.
        "fallen" — Fall confirmed (YOLO=fall AND posture=lying).
                   Inactivity timer is running.
        "alert"  — Person stayed fallen longer than `alert_delay` seconds.
                   Emergency alert is active.

    The manager is updated once per frame with the latest YOLO class
    and MediaPipe posture.  It returns a dictionary with:
        state     — current state string
        countdown — seconds left before alert (None if not in "fallen" state)
        message   — human-readable status message for on-screen display
    """

    def __init__(self, alert_delay=10):
        """
        Initialize the fall state manager.

        Args:
            alert_delay: How many seconds of continuous fallen state
                         before triggering the emergency alert.
                         Default is 10 seconds.
        """
        # Configuration
        self.alert_delay = alert_delay

        # Internal state
        self._state = "safe"           # current state: "safe", "fallen", "alert"
        self._fall_start_time = None   # when the confirmed fall started

    # ─────────────────────────────────────────────
    # Public API
    # ─────────────────────────────────────────────

    def update(self, yolo_class, posture):
        """
        Update the state machine with the latest detection results.

        Call this ONCE per frame.

        Args:
            yolo_class: str — the YOLO detection label for this frame.
                        Expected values: "fall", "notfall", or None
                        (None means YOLO didn't detect anyone).
            posture:    str — the MediaPipe posture classification.
                        Expected values: "standing", "sitting", "lying", "unknown"

        Returns:
            dict with keys:
                "state"     — "safe", "fallen", or "alert"
                "countdown" — seconds remaining before alert (int), or None
                "message"   — display-ready status message (str)
        """
        # ── Step 1: Determine if this frame shows a confirmed fall ──
        is_fall_confirmed = (yolo_class == "fall") and (posture == "lying")

        # ── Step 2: State transitions ──
        if is_fall_confirmed:
            self._handle_fall_confirmed()
        else:
            self._handle_recovery()

        # ── Step 3: Build the result ──
        return self._build_result()

    def reset(self):
        """Manually reset the state machine back to 'safe'."""
        self._state = "safe"
        self._fall_start_time = None

    @property
    def state(self):
        """Return the current state as a string."""
        return self._state

    # ─────────────────────────────────────────────
    # Private helpers
    # ─────────────────────────────────────────────

    def _handle_fall_confirmed(self):
        """Handle a frame where fall IS confirmed (YOLO=fall + posture=lying)."""

        if self._state == "safe":
            # Transition: safe → fallen (start the timer)
            self._state = "fallen"
            self._fall_start_time = time.time()

        elif self._state == "fallen":
            # Already fallen — check if timer expired
            elapsed = time.time() - self._fall_start_time
            if elapsed >= self.alert_delay:
                # Transition: fallen → alert
                self._state = "alert"

        elif self._state == "alert":
            # Already alerted — stay in alert state
            pass

    def _handle_recovery(self):
        """Handle a frame where the person is NOT in confirmed fallen state."""

        if self._state in ("fallen", "alert"):
            # Transition: fallen/alert → safe (person recovered!)
            self._state = "safe"
            self._fall_start_time = None

        # If already "safe", nothing to do

    def _build_result(self):
        """Build the result dictionary for the current state."""

        if self._state == "safe":
            return {
                "state": "safe",
                "countdown": None,
                "message": "SAFE",
            }

        elif self._state == "fallen":
            elapsed = time.time() - self._fall_start_time
            remaining = max(0, int(self.alert_delay - elapsed))
            return {
                "state": "fallen",
                "countdown": remaining,
                "message": f"FALL CONFIRMED  |  Alert in {remaining}s",
            }

        elif self._state == "alert":
            return {
                "state": "alert",
                "countdown": 0,
                "message": "!! EMERGENCY ALERT !!",
            }

        # Fallback (should never happen)
        return {
            "state": "safe",
            "countdown": None,
            "message": "SAFE",
        }
