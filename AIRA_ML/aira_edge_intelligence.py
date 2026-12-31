# ============================================================
# AIRA EDGE INTELLIGENCE
# Sensor Fusion Layer
# ============================================================

import cv2
import numpy as np
import joblib
import tensorflow as tf
import math
import os
from collections import deque


# ============================================================
# CONFIGURATION
# ============================================================

POSE_MODEL_FILE = "yolo11n-pose.pt"
POSTURE_MODEL_FILE = "posture_model_v2.pkl"

# Use the V2 model you just evaluated
AUDIO_MODEL_FILE = "aira_audio_model_v2.keras"

# Audio feature file used during training
AUDIO_FEATURE_FILE = "X_audio.npy"

NOISE_THRESHOLD = 4.0
MOVEMENT_HISTORY_SIZE = 15


# ============================================================
# LOAD MODELS
# ============================================================

print()
print("==============================================")
print("        AIRA EDGE INTELLIGENCE")
print("==============================================")
print()

print("[1/3] Loading YOLO Pose model...")

from ultralytics import YOLO

pose_model = YOLO(POSE_MODEL_FILE)

print("[OK] Pose model loaded.")


print("[2/3] Loading posture model...")

posture_model = joblib.load(
    POSTURE_MODEL_FILE
)

print("[OK] Posture model loaded.")


print("[3/3] Loading audio model...")

audio_model = tf.keras.models.load_model(
    AUDIO_MODEL_FILE
)

print("[OK] Audio model loaded.")


# ============================================================
# POSTURE CLASSES
# ============================================================

POSTURE_CLASSES = [
    "STANDING",
    "SITTING",
    "LYING"
]


# ============================================================
# MOVEMENT HISTORY
# ============================================================

movement_history = deque(
    maxlen=MOVEMENT_HISTORY_SIZE
)

previous_keypoints = None


# ============================================================
# MOVEMENT CALCULATION
# ============================================================

def calculate_movement(
    current,
    previous
):

    distances = []

    for i in range(17):

        x1, y1 = current[i]
        x2, y2 = previous[i]

        distance = math.sqrt(
            (x1 - x2) ** 2 +
            (y1 - y2) ** 2
        )

        if distance < NOISE_THRESHOLD:
            distance = 0

        distances.append(distance)

    return np.mean(distances)


# ============================================================
# MOVEMENT CLASSIFICATION
# ============================================================

def classify_movement(score):

    if score < 1.5:
        return "VERY LOW"

    elif score < 4:
        return "LOW"

    elif score < 8:
        return "MEDIUM"

    else:
        return "HIGH"


# ============================================================
# POSTURE PREDICTION
# ============================================================

def predict_posture(keypoints):

    left_hip = keypoints[11]
    right_hip = keypoints[12]

    hip_center = (
        left_hip +
        right_hip
    ) / 2

    normalized = (
        keypoints -
        hip_center
    )

    left_shoulder = keypoints[5]
    right_shoulder = keypoints[6]

    shoulder_center = (
        left_shoulder +
        right_shoulder
    ) / 2

    scale = np.linalg.norm(
        shoulder_center -
        hip_center
    )

    if scale > 0:

        normalized = (
            normalized /
            scale
        )

    features = (
        normalized
        .flatten()
        .reshape(1, -1)
    )

    prediction = posture_model.predict(
        features
    )[0]

    probabilities = posture_model.predict_proba(
        features
    )[0]

    confidence = (
        probabilities[prediction]
        * 100
    )

    posture = POSTURE_CLASSES[
        prediction
    ]

    return posture, confidence


# ============================================================
# SEVERITY ENGINE
# ============================================================

def calculate_severity(
    posture,
    movement,
    audio_status,
    audio_confidence
):

    score = 0

    # --------------------------
    # POSTURE
    # --------------------------

    if posture == "LYING":
        score += 3

    elif posture == "SITTING":
        score += 1


    # --------------------------
    # MOVEMENT
    # --------------------------

    if movement == "VERY LOW":
        score += 3

    elif movement == "LOW":
        score += 2

    elif movement == "MEDIUM":
        score += 1


    # --------------------------
    # AUDIO
    # --------------------------

    if audio_status == "DISTRESS":

        if audio_confidence >= 80:
            score += 4

        elif audio_confidence >= 60:
            score += 3

        else:
            score += 2


    # --------------------------
    # FINAL SEVERITY
    # --------------------------

    if score >= 7:
        severity = "CRITICAL"

    elif score >= 5:
        severity = "HIGH"

    elif score >= 3:
        severity = "MEDIUM"

    else:
        severity = "LOW"


    return severity, score


# ============================================================
# PRIORITY ENGINE
# ============================================================

def determine_priority(severity):

    if severity == "CRITICAL":
        return "P1"

    elif severity == "HIGH":
        return "P2"

    elif severity == "MEDIUM":
        return "P3"

    else:
        return "P4"


# ============================================================
# AUDIO PREPROCESSING
# ============================================================

def prepare_audio_features(audio_data):

    """
    Convert incoming audio into the same feature
    format used during AIRA Audio AI V2 training.

    IMPORTANT:
    The exact preprocessing must match the training
    pipeline before deployment on the drone.
    """

    audio_data = np.asarray(
        audio_data,
        dtype=np.float32
    )

    audio_data = np.expand_dims(
        audio_data,
        axis=0
    )

    return audio_data


# ============================================================
# AUDIO PREDICTION
# ============================================================

def predict_audio(audio_features):

    try:

        features = prepare_audio_features(
            audio_features
        )

        prediction = audio_model.predict(
            features,
            verbose=0
        )

        probability = float(
            np.asarray(prediction).flatten()[0]
        )

        # Assuming model output:
        # 0 = Non-Distress
        # 1 = Distress

        if probability >= 0.5:

            status = "DISTRESS"

            confidence = probability * 100

        else:

            status = "NON-DISTRESS"

            confidence = (
                1 - probability
            ) * 100


        return status, confidence


    except Exception as error:

        print(
            f"[AUDIO ERROR] {error}"
        )

        return "NO AUDIO", 0.0


# ============================================================
# CAMERA
# ============================================================

cap = cv2.VideoCapture(0)

if not cap.isOpened():

    print("[ERROR] Camera could not be opened.")

    exit()


print()
print("==============================================")
print(" AIRA EDGE SENSOR FUSION STARTED")
print("==============================================")
print()
print("Vision + Posture + Movement + Audio")
print("Press Q to quit.")
print()


# ============================================================
# MAIN LOOP
# ============================================================

while True:

    ret, frame = cap.read()

    if not ret:

        print(
            "[ERROR] Could not read camera frame."
        )

        break


    # ========================================================
    # YOLO POSE DETECTION
    # ========================================================

    results = pose_model(
        frame,
        verbose=False
    )


    annotated_frame = results[0].plot()


    # Default values

    posture = "UNKNOWN"

    posture_confidence = 0.0

    movement_level = "VERY LOW"

    movement_score = 0.0

    audio_status = "NO AUDIO"

    audio_confidence = 0.0


    # ========================================================
    # PROCESS PERSON
    # ========================================================

    if results[0].keypoints is not None:

        keypoints_data = (
            results[0]
            .keypoints
            .xy
            .cpu()
            .numpy()
        )


        if len(keypoints_data) > 0:

            current_keypoints = (
                keypoints_data[0]
            )


            # =================================================
            # POSTURE
            # =================================================

            if current_keypoints.shape == (17, 2):

                posture, posture_confidence = (
                    predict_posture(
                        current_keypoints
                    )
                )


                # =============================================
                # MOVEMENT
                # =============================================

                if previous_keypoints is not None:

                    movement_score = (
                        calculate_movement(
                            current_keypoints,
                            previous_keypoints
                        )
                    )

                    movement_history.append(
                        movement_score
                    )


                else:

                    movement_history.append(
                        0
                    )


                previous_keypoints = (
                    current_keypoints.copy()
                )


                if len(movement_history) > 0:

                    average_movement = np.mean(
                        movement_history
                    )

                    movement_level = (
                        classify_movement(
                            average_movement
                        )
                    )


    # ========================================================
    # SEVERITY
    # ========================================================

    severity, severity_score = (
        calculate_severity(
            posture,
            movement_level,
            audio_status,
            audio_confidence
        )
    )


    # ========================================================
    # PRIORITY
    # ========================================================

    priority = determine_priority(
        severity
    )


    # ========================================================
    # DISPLAY INFORMATION
    # ========================================================

    cv2.putText(
        annotated_frame,
        f"POSTURE: {posture}",
        (20, 35),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.65,
        (0, 255, 0),
        2
    )


    cv2.putText(
        annotated_frame,
        f"POSTURE CONF: "
        f"{posture_confidence:.1f}%",
        (20, 65),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.55,
        (0, 255, 0),
        2
    )


    cv2.putText(
        annotated_frame,
        f"MOVEMENT: {movement_level}",
        (20, 95),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.65,
        (0, 255, 0),
        2
    )


    cv2.putText(
        annotated_frame,
        f"MOVEMENT SCORE: "
        f"{movement_score:.2f}",
        (20, 125),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.55,
        (0, 255, 0),
        2
    )


    cv2.putText(
        annotated_frame,
        f"AUDIO: {audio_status}",
        (20, 155),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.65,
        (0, 255, 255),
        2
    )


    cv2.putText(
        annotated_frame,
        f"AUDIO CONF: {audio_confidence:.1f}%",
        (20, 185),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.55,
        (0, 255, 255),
        2
    )


    cv2.putText(
        annotated_frame,
        f"SEVERITY: {severity}",
        (20, 220),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.7,
        (0, 255, 255),
        2
    )


    cv2.putText(
        annotated_frame,
        f"SEVERITY SCORE: {severity_score}",
        (20, 255),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.6,
        (0, 255, 255),
        2
    )


    cv2.putText(
        annotated_frame,
        f"RESCUE PRIORITY: {priority}",
        (20, 290),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.7,
        (0, 255, 255),
        2
    )


    # ========================================================
    # SHOW CAMERA
    # ========================================================

    cv2.imshow(
        "AIRA - Edge Intelligence",
        annotated_frame
    )


    # ========================================================
    # QUIT
    # ========================================================

    if cv2.waitKey(1) & 0xFF == ord("q"):
        break


# ============================================================
# CLEANUP
# ============================================================

cap.release()

cv2.destroyAllWindows()


print()
print("==============================================")
print(" AIRA EDGE INTELLIGENCE STOPPED")
print("==============================================")