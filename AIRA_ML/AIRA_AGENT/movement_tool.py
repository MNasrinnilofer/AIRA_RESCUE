import cv2
import numpy as np
import math
from collections import deque

from ultralytics import YOLO


class MovementTool:

    def __init__(self):

        print("[MOVEMENT TOOL] Loading YOLO pose model...")

        self.model = YOLO("yolo11n-pose.pt")

        # Ignore tiny keypoint changes caused by
        # camera/model noise.
        self.NOISE_THRESHOLD = 4.0

        # Keep a short history of movement scores.
        self.HISTORY_SIZE = 15

        self.movement_history = deque(
            maxlen=self.HISTORY_SIZE
        )

        self.previous_keypoints = None

        # Number of consecutive frames in which
        # the person can be missed before movement
        # tracking is reset.
        self.MAX_MISSED_FRAMES = 5

        self.missed_frames = 0

        # Store the last valid movement result.
        self.last_valid_result = {
            "success": True,
            "movement": "UNKNOWN",
            "confidence": 0.0,
            "score": 0.0
        }

        print("[MOVEMENT TOOL] YOLO pose model loaded.")
        print("[MOVEMENT TOOL] Ready.")

    # ---------------------------------------------------------
    # CALCULATE MOVEMENT
    # ---------------------------------------------------------

    def calculate_movement(
        self,
        current,
        previous
    ):

        distances = []

        for i in range(17):

            x1, y1 = current[i]
            x2, y2 = previous[i]

            distance = math.sqrt(
                (x1 - x2) ** 2
                +
                (y1 - y2) ** 2
            )

            # Remove very small movements
            # caused by detection noise.
            if distance < self.NOISE_THRESHOLD:
                distance = 0

            distances.append(distance)

        return float(
            np.mean(distances)
        )

    # ---------------------------------------------------------
    # CLASSIFY MOVEMENT
    # ---------------------------------------------------------

    def classify_movement(
        self,
        score
    ):

        if score < 1.5:
            return "VERY LOW"

        elif score < 4:
            return "LOW"

        elif score < 8:
            return "MEDIUM"

        else:
            return "HIGH"

    # ---------------------------------------------------------
    # ANALYZE FRAME
    # ---------------------------------------------------------

    def analyze(
        self,
        frame
    ):

        if frame is None:

            return {
                "success": False,
                "movement": "UNKNOWN",
                "confidence": 0.0,
                "score": 0.0,
                "error": "Camera frame required."
            }

        # YOLO pose detection
        results = self.model(
            frame,
            verbose=False
        )

        # -----------------------------------------------------
        # NO PERSON DETECTED
        # -----------------------------------------------------

        if (
            results[0].keypoints is None
            or len(results[0].keypoints) == 0
        ):

            self.missed_frames += 1

            # Do NOT immediately destroy movement history.
            # A temporary missed detection should not make
            # the final movement result UNKNOWN.
            if (
                self.previous_keypoints is not None
                and self.missed_frames
                <= self.MAX_MISSED_FRAMES
            ):

                return {
                    "success": True,
                    "movement":
                        self.last_valid_result[
                            "movement"
                        ],
                    "confidence":
                        self.last_valid_result[
                            "confidence"
                        ],
                    "score":
                        self.last_valid_result[
                            "score"
                        ],
                    "message":
                        "Temporary person detection loss."
                }

            # If the person has genuinely disappeared
            # for several consecutive frames, reset.
            self.previous_keypoints = None
            self.movement_history.clear()

            return {
                "success": True,
                "movement": "UNKNOWN",
                "confidence": 0.0,
                "score": 0.0,
                "message": "No person detected."
            }

        keypoints_data = (
            results[0]
            .keypoints
            .xy
            .cpu()
            .numpy()
        )

        if len(keypoints_data) == 0:

            self.missed_frames += 1

            if (
                self.previous_keypoints is not None
                and self.missed_frames
                <= self.MAX_MISSED_FRAMES
            ):

                return {
                    "success": True,
                    "movement":
                        self.last_valid_result[
                            "movement"
                        ],
                    "confidence":
                        self.last_valid_result[
                            "confidence"
                        ],
                    "score":
                        self.last_valid_result[
                            "score"
                        ],
                    "message":
                        "Temporary person detection loss."
                }

            self.previous_keypoints = None
            self.movement_history.clear()

            return {
                "success": True,
                "movement": "UNKNOWN",
                "confidence": 0.0,
                "score": 0.0
            }

        # -----------------------------------------------------
        # PERSON DETECTED
        # -----------------------------------------------------

        current_keypoints = keypoints_data[0]

        if current_keypoints.shape != (17, 2):

            return {
                "success": False,
                "movement": "UNKNOWN",
                "confidence": 0.0,
                "score": 0.0,
                "error":
                    "Invalid keypoint shape."
            }

        # Person has been detected again.
        self.missed_frames = 0

        # -----------------------------------------------------
        # FIRST VALID FRAME
        # -----------------------------------------------------

        if self.previous_keypoints is None:

            self.previous_keypoints = (
                current_keypoints.copy()
            )

            result = {
                "success": True,
                "movement": "VERY LOW",
                "confidence": 0.0,
                "score": 0.0,
                "message":
                    "Movement history initialized."
            }

            self.last_valid_result = result

            return result

        # -----------------------------------------------------
        # MOVEMENT CALCULATION
        # -----------------------------------------------------

        movement_score = (
            self.calculate_movement(
                current_keypoints,
                self.previous_keypoints
            )
        )

        self.movement_history.append(
            movement_score
        )

        # Average the recent movement values.
        average_movement = float(
            np.mean(
                self.movement_history
            )
        )

        movement_level = (
            self.classify_movement(
                average_movement
            )
        )

        # Update previous keypoints.
        self.previous_keypoints = (
            current_keypoints.copy()
        )

        # Convert movement score into
        # a normalized confidence value.
        confidence = min(
            average_movement / 8.0,
            1.0
        )

        result = {
            "success": True,
            "movement": movement_level,
            "confidence": confidence,
            "score": average_movement
        }

        # Save last valid result.
        self.last_valid_result = result

        return result

    # ---------------------------------------------------------
    # RESET
    # ---------------------------------------------------------

    def reset(self):

        self.previous_keypoints = None

        self.movement_history.clear()

        self.missed_frames = 0

        self.last_valid_result = {
            "success": True,
            "movement": "UNKNOWN",
            "confidence": 0.0,
            "score": 0.0
        }

        print(
            "[MOVEMENT TOOL] "
            "Movement history reset."
        )