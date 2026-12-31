# ==========================================================
# AIRA MASTER LIVE RESCUE SYSTEM
# ==========================================================

import sys
import time
import threading
from pathlib import Path
from collections import deque

import cv2
import numpy as np


# ==========================================================
# PROJECT PATH
# ==========================================================

ROOT_DIR = Path(__file__).resolve().parent.parent

if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))


# ==========================================================
# AIRA MODULES
# ==========================================================

from posture_tool import PostureTool
from movement_tool import MovementTool
from decision_engine import DecisionEngine
from sensor_state import SensorState

from aira_voice_interaction import listen, speak
from camera_input import connect_drone_camera


# ==========================================================
# CONFIGURATION
# ==========================================================

WINDOW_NAME = "AIRA LIVE RESCUE VISION"



VOICE_DELAY = 3.0


# ==========================================================
# COCO 17-POINT SKELETON
# ==========================================================

SKELETON = [
    (0, 1),
    (0, 2),
    (1, 3),
    (2, 4),

    (5, 6),

    (5, 7),
    (7, 9),

    (6, 8),
    (8, 10),

    (5, 11),
    (6, 12),

    (11, 12),

    (11, 13),
    (13, 15),

    (12, 14),
    (14, 16)
]


# ==========================================================
# GLOBAL VOICE STATE
# ==========================================================

voice = "unknown"
voice_response = "Waiting for response"

voice_running = False
voice_triggered = False

voice_lock = threading.Lock()


# ==========================================================
# SAFE VALUE HELPERS
# ==========================================================

def safe_float(value, default=0.0):
    try:
        return float(value)
    except (TypeError, ValueError):
        return default


def safe_text(value, default="UNKNOWN"):
    if value is None:
        return default

    text = str(value).strip()

    if not text:
        return default

    return text


# ==========================================================
# DRAW POSE
# ==========================================================

def draw_pose(frame, keypoints):

    if keypoints is None:
        return

    try:

        keypoints = np.asarray(keypoints)

        if len(keypoints) < 17:
            return

        # --------------------------------------------------
        # Draw bones
        # --------------------------------------------------

        for p1, p2 in SKELETON:

            x1, y1 = keypoints[p1][:2]
            x2, y2 = keypoints[p2][:2]

            if x1 <= 0 or y1 <= 0:
                continue

            if x2 <= 0 or y2 <= 0:
                continue

            cv2.line(
                frame,
                (int(x1), int(y1)),
                (int(x2), int(y2)),
                (0, 255, 0),
                3
            )

        # --------------------------------------------------
        # Draw joints
        # --------------------------------------------------

        for point in keypoints:

            x, y = point[:2]

            if x <= 0 or y <= 0:
                continue

            cv2.circle(
                frame,
                (int(x), int(y)),
                5,
                (0, 0, 255),
                -1
            )

    except Exception:
        pass


# ==========================================================
# VOICE CLASSIFICATION
# ==========================================================

def classify_voice(response):

    if not response:
        return "no_response"

    response = str(response).lower().strip()

    help_words = [
        "help",
        "hurt",
        "injured",
        "pain",
        "please help",
        "need help",
        "cannot",
        "can't",
        "no"
    ]

    positive_words = [
        "yes",
        "yeah",
        "yep",
        "okay",
        "ok",
        "fine",
        "good",
        "i can",
        "i am okay",
        "i'm okay",
        "respond",
        "responsive"
    ]

    # Check assistance first.
    # Example: "yes, I need help" should become assistance.
    if any(word in response for word in help_words):
        return "needs_assistance"

    if any(word in response for word in positive_words):
        return "responsive"

    return "unknown"


# ==========================================================
# VOICE ASSESSMENT THREAD
# ==========================================================

def perform_voice_assessment():

    global voice
    global voice_response
    global voice_running
    global voice_triggered

    with voice_lock:

        if voice_running:
            return

        voice_running = True
        voice_triggered = True

    try:

        print()
        print("[AIRA] Survivor detected.")
        print("[AIRA] Starting voice assessment.")

        voice = "listening"
        voice_response = "Listening..."

        speak(
            "Hello. I am AIRA. "
            "I am here to assist you. "
            "Are you able to respond?"
        )

        response = listen()

        # --------------------------------------------------
        # Classify response
        # --------------------------------------------------

        classification = classify_voice(response)

        voice = classification

        if response:

            voice_response = str(response)

        else:

            voice_response = "No response detected"

        print(
            f"[AIRA] Voice result: {voice}"
        )

        # --------------------------------------------------
        # AIRA response
        # --------------------------------------------------

        if voice == "responsive":

            speak(
                "Thank you. Please remain calm."
            )

        elif voice == "needs_assistance":

            speak(
                "I understand. "
                "Please remain calm. "
                "Help is being coordinated."
            )

        elif voice == "no_response":

            speak(
                "No response detected. "
                "Please remain calm."
            )

        else:

            speak(
                "I could not clearly understand your response."
            )

    except Exception as error:

        print(
            "[VOICE ERROR]",
            error
        )

        voice = "error"
        voice_response = "Voice assessment unavailable"

    finally:

        voice_running = False


# ==========================================================
# START VOICE ASSESSMENT
# ==========================================================

def start_voice_assessment():

    global voice_triggered

    with voice_lock:

        if voice_triggered or voice_running:
            return

        voice_triggered = True

    thread = threading.Thread(
        target=perform_voice_assessment,
        daemon=True
    )

    thread.start()


# ==========================================================
# DRAW DASHBOARD
# ==========================================================

def draw_dashboard(
    frame,
    posture,
    posture_confidence,
    movement,
    movement_score,
    severity,
    action,
    decision_confidence,
    human_review,
    voice_status
):

    height, width = frame.shape[:2]

    panel_width = 390

    # ------------------------------------------------------
    # Dashboard background
    # ------------------------------------------------------

    overlay = frame.copy()

    cv2.rectangle(
        overlay,
        (width - panel_width, 0),
        (width, height),
        (20, 20, 20),
        -1
    )

    frame[:] = cv2.addWeighted(
        overlay,
        0.90,
        frame,
        0.10,
        0
    )

    x = width - panel_width + 25

    # ------------------------------------------------------
    # Title
    # ------------------------------------------------------

    cv2.putText(
        frame,
        "AIRA RESCUE SYSTEM",
        (x, 45),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.80,
        (255, 255, 255),
        2
    )

    cv2.putText(
        frame,
        "AI SURVIVOR INTELLIGENCE",
        (x, 75),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.46,
        (180, 180, 180),
        1
    )

    # ------------------------------------------------------
    # Posture
    # ------------------------------------------------------

    cv2.putText(
        frame,
        "POSTURE",
        (x, 120),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.52,
        (170, 170, 170),
        1
    )

    cv2.putText(
        frame,
        safe_text(posture),
        (x, 153),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.76,
        (0, 255, 0),
        2
    )

    cv2.putText(
        frame,
        f"Confidence : {safe_float(posture_confidence):.2f}",
        (x, 180),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.46,
        (220, 220, 220),
        1
    )

    # ------------------------------------------------------
    # Movement
    # ------------------------------------------------------

    cv2.putText(
        frame,
        "MOVEMENT",
        (x, 225),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.52,
        (170, 170, 170),
        1
    )

    cv2.putText(
        frame,
        safe_text(movement),
        (x, 258),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.76,
        (0, 255, 255),
        2
    )

    cv2.putText(
        frame,
        f"Score : {safe_float(movement_score):.2f}",
        (x, 285),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.46,
        (220, 220, 220),
        1
    )

    # ------------------------------------------------------
    # Severity
    # ------------------------------------------------------

    cv2.putText(
        frame,
        "SEVERITY",
        (x, 335),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.52,
        (170, 170, 170),
        1
    )

    cv2.putText(
        frame,
        safe_text(severity),
        (x, 370),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.86,
        (0, 165, 255),
        2
    )

    # ------------------------------------------------------
    # Action
    # ------------------------------------------------------

    cv2.putText(
        frame,
        "RECOMMENDED ACTION",
        (x, 415),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.52,
        (170, 170, 170),
        1
    )

    cv2.putText(
        frame,
        safe_text(action),
        (x, 448),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.70,
        (255, 255, 255),
        2
    )

    # ------------------------------------------------------
    # AI Confidence
    # ------------------------------------------------------

    cv2.putText(
        frame,
        "AI CONFIDENCE",
        (x, 493),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.52,
        (170, 170, 170),
        1
    )

    cv2.putText(
        frame,
        f"{safe_float(decision_confidence):.2f}",
        (x, 525),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.70,
        (255, 255, 255),
        2
    )

    # ------------------------------------------------------
    # Human Review
    # ------------------------------------------------------

    cv2.putText(
        frame,
        "HUMAN REVIEW",
        (x, 570),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.52,
        (170, 170, 170),
        1
    )

    if human_review:

        review_text = "REQUIRED"
        review_color = (0, 0, 255)

    else:

        review_text = "NOT REQUIRED"
        review_color = (0, 255, 0)

    cv2.putText(
        frame,
        review_text,
        (x, 602),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.64,
        review_color,
        2
    )

    # ------------------------------------------------------
    # Voice
    # ------------------------------------------------------

    cv2.putText(
        frame,
        "VOICE",
        (x, 645),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.52,
        (170, 170, 170),
        1
    )

    voice_display = safe_text(
        voice_status,
        "UNKNOWN"
    ).upper()

    cv2.putText(
        frame,
        voice_display,
        (x, 675),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.54,
        (255, 255, 255),
        2
    )

    # ------------------------------------------------------
    # Camera status
    # ------------------------------------------------------

    cv2.putText(
        frame,
        "CAMERA LIVE",
        (25, height - 25),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.58,
        (0, 255, 0),
        2
    )


# ==========================================================
# MAIN AIRA SYSTEM
# ==========================================================

def main():

    global voice
    global voice_response
    global voice_triggered

    print()
    print("=" * 65)
    print("                 AIRA MASTER AI SYSTEM")
    print("=" * 65)

    # ======================================================
    # LOAD POSTURE AI
    # ======================================================

    print()
    print("[AIRA] Loading posture intelligence...")

    try:

        posture_tool = PostureTool()

    except Exception as error:

        print()
        print("[ERROR] Posture AI could not be loaded.")
        print(error)
        return

    print("[POSTURE] Ready.")

    # ======================================================
    # LOAD MOVEMENT AI
    # ======================================================

    print()
    print("[AIRA] Loading movement intelligence...")

    try:

        movement_tool = MovementTool()

    except Exception as error:

        print()
        print("[ERROR] Movement AI could not be loaded.")
        print(error)
        return

    print("[MOVEMENT] Ready.")

    # ======================================================
    # LOAD DECISION ENGINE
    # ======================================================

    print()
    print("[AIRA] Loading decision engine...")

    try:

        decision_engine = DecisionEngine()

    except Exception as error:

        print()
        print("[ERROR] Decision engine could not be loaded.")
        print(error)
        return

    print("[DECISION ENGINE] Ready.")

    # ======================================================
    # DRONE VIDEO RECEIVER
    # ======================================================

    print()
    print("[AIRA] Initializing drone video input...")

    try:
        camera = connect_drone_camera()
    except Exception as error:
        print("[AIRA VIDEO ERROR]", error)
        return

    print("[AIRA] Drone video input ready.")

    # ======================================================
    # FULLSCREEN WINDOW
    # ======================================================

    cv2.namedWindow(
        WINDOW_NAME,
        cv2.WINDOW_NORMAL
    )

    cv2.setWindowProperty(
        WINDOW_NAME,
        cv2.WND_PROP_FULLSCREEN,
        cv2.WINDOW_FULLSCREEN
    )

    print()
    print("[AIRA] LIVE RESCUE VISION ACTIVE")
    print("[AIRA] Press Q to exit.")
    print()

    # ======================================================
    # MOVEMENT MEMORY
    # ======================================================

    previous_keypoints = None

    history_size = getattr(
        movement_tool,
        "HISTORY_SIZE",
        15
    )

    try:
        history_size = int(history_size)
    except (TypeError, ValueError):
        history_size = 15

    if history_size <= 0:
        history_size = 15

    movement_history = deque(
        maxlen=history_size
    )

    # ======================================================
    # MAIN LOOP
    # ======================================================

    while True:

        success, frame = camera.read()

        if not success:

            print("[ERROR] Camera frame unavailable.")
            break

        

        # ==================================================
        # DEFAULT VALUES
        # ==================================================

        posture = "NO PERSON"
        posture_confidence = 0.0

        movement = "UNKNOWN"
        movement_score = 0.0

        severity = "CLEAR"
        action = "RESUME_SEARCH"

        decision_confidence = 0.0
        human_review = False

        # ==================================================
        # POSTURE / PERSON DETECTION
        # ==================================================

        try:

            keypoints = posture_tool.extract_keypoints(
                frame
            )

        except Exception as error:

            print(
                "[POSTURE ERROR]",
                error
            )

            keypoints = None

        # ==================================================
        # PERSON DETECTED
        # ==================================================

        if keypoints is not None:

            try:

                keypoints = np.asarray(
                    keypoints
                )

                # ------------------------------------------------
                # Draw skeleton
                # ------------------------------------------------

                draw_pose(
                    frame,
                    keypoints
                )

                # ------------------------------------------------
                # POSTURE AI
                # ------------------------------------------------

                posture_result = posture_tool.predict_posture(
                    keypoints
                )

                if isinstance(
                    posture_result,
                    dict
                ):

                    posture = safe_text(
                        posture_result.get(
                            "posture",
                            "UNKNOWN"
                        )
                    )

                    posture_confidence = safe_float(
                        posture_result.get(
                            "confidence",
                            0.0
                        )
                    )

                else:

                    posture = safe_text(
                        posture_result
                    )

            except Exception as error:

                print(
                    "[POSTURE PREDICTION ERROR]",
                    error
                )

                posture = "UNKNOWN"
                posture_confidence = 0.0

            # ==================================================
            # MOVEMENT AI
            # ==================================================

            if previous_keypoints is None:

                previous_keypoints = (
                    keypoints.copy()
                )

                movement = "VERY LOW"
                movement_score = 0.0

            else:

                try:

                    movement_value = (
                        movement_tool.calculate_movement(
                            keypoints,
                            previous_keypoints
                        )
                    )

                    movement_value = safe_float(
                        movement_value
                    )

                    movement_history.append(
                        movement_value
                    )

                    if movement_history:

                        movement_score = float(
                            np.mean(
                                movement_history
                            )
                        )

                    movement = safe_text(
                        movement_tool.classify_movement(
                            movement_score
                        )
                    )

                    previous_keypoints = (
                        keypoints.copy()
                    )

                except Exception as error:

                    print(
                        "[MOVEMENT ERROR]",
                        error
                    )

                    movement = "UNKNOWN"
                    movement_score = 0.0

        else:

            # ==================================================
            # NO PERSON
            # ==================================================

            previous_keypoints = None

            movement_history.clear()

            posture = "NO PERSON"
            movement = "UNKNOWN"

            posture_confidence = 0.0
            movement_score = 0.0

            # Allow another voice assessment
            voice = "unknown"
            voice_response = "Waiting for survivor"

            with voice_lock:
                voice_triggered = False

        # ==================================================
        # SENSOR STATE
        # ==================================================

        sensor_state = SensorState(

            visual_confidence=posture_confidence,

            # Simulated until physical sensors are connected
            thermal_confidence=0.50,

            audio_confidence=0.76,

            radar_confidence=0.30,

            movement_level=movement,

            posture=posture,

            voice=voice
        )

        # ==================================================
        # DECISION ENGINE
        # ==================================================

        try:

            decision = decision_engine.evaluate(
                sensor_state
            )

            severity = safe_text(
                decision.get(
                    "severity",
                    "LOW"
                )
            )

            action = safe_text(
                decision.get(
                    "action",
                    "HOVER"
                )
            )

            decision_confidence = safe_float(
                decision.get(
                    "overall_confidence",
                    0.0
                )
            )

            human_review = bool(
                decision.get(
                    "human_review",
                    False
                )
            )

        except Exception as error:

            print(
                "[DECISION ENGINE ERROR]",
                error
            )

            # Safe presentation fallback
            severity = "LOW"
            action = "HOVER"
            decision_confidence = 0.0
            human_review = False

        # ==================================================
        # VOICE ASSESSMENT
        # ==================================================

        if (
            keypoints is not None
            and not voice_triggered
            and not voice_running
        ):

            start_voice_assessment()

        # ==================================================
        # DASHBOARD
        # ==================================================

        draw_dashboard(

            frame,

            posture,
            posture_confidence,

            movement,
            movement_score,

            severity,
            action,

            decision_confidence,

            human_review,

            voice
        )

        # ==================================================
        # SURVIVOR RESPONSE
        # ==================================================

        height, width = frame.shape[:2]

        response_text = safe_text(
            voice_response,
            ""
        )

        if len(response_text) > 55:

            response_text = (
                response_text[:52]
                + "..."
            )

        cv2.putText(
            frame,
            "SURVIVOR RESPONSE: "
            + response_text,
            (25, 40),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.52,
            (255, 255, 255),
            1,
            cv2.LINE_AA
        )

        # ==================================================
        # DISPLAY
        # ==================================================

        cv2.imshow(
            WINDOW_NAME,
            frame
        )

        # ==================================================
        # KEYBOARD
        # ==================================================

        key = cv2.waitKey(1) & 0xFF

        if key == ord("q"):

            break

        # Small delay prevents unnecessary CPU pressure
        time.sleep(0.005)

    # ======================================================
    # CLEANUP
    # ======================================================

    camera.release()

    cv2.destroyAllWindows()

    print()
    print("=" * 65)
    print("              AIRA SYSTEM STOPPED")
    print("=" * 65)


# ==========================================================
# START
# ==========================================================

if __name__ == "__main__":
    main()