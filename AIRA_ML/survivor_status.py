from ultralytics import YOLO
import cv2
import numpy as np
import joblib
import math
import time
from collections import defaultdict, deque


# ==========================================
# LOAD MODELS
# ==========================================

pose_model = YOLO("yolo11n-pose.pt")

posture_model = joblib.load(
    "posture_model.pkl"
)


CLASSES = [
    "STANDING",
    "SITTING",
    "LYING"
]


# ==========================================
# CAMERA
# ==========================================

cap = cv2.VideoCapture(0)

if not cap.isOpened():

    print("Camera could not be opened.")
    exit()


# ==========================================
# SETTINGS
# ==========================================

NOISE_THRESHOLD = 4.0

MOVEMENT_HISTORY_SIZE = 20

OBSERVATION_TIME = 5


movement_history = defaultdict(
    lambda: deque(
        maxlen=MOVEMENT_HISTORY_SIZE
    )
)


previous_keypoints = {}

start_time = time.time()


# ==========================================
# MOVEMENT CALCULATION
# ==========================================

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


# ==========================================
# MOVEMENT CLASSIFIER
# ==========================================

def classify_movement(score):

    if score < 1.5:

        return "VERY LOW"

    elif score < 4:

        return "LOW"

    elif score < 8:

        return "MEDIUM"

    else:

        return "HIGH"


# ==========================================
# POSTURE PREDICTION
# ==========================================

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


    prediction = (
        posture_model
        .predict(features)[0]
    )


    probabilities = (
        posture_model
        .predict_proba(features)[0]
    )


    confidence = (
        probabilities[prediction]
        * 100
    )


    posture = CLASSES[
        prediction
    ]


    return posture, confidence


# ==========================================
# SURVIVOR STATUS
# ==========================================

def determine_status(
    posture,
    movement
):

    if posture == "STANDING":

        if movement in [
            "HIGH",
            "MEDIUM"
        ]:

            return "ACTIVE"

        else:

            return "STANDING / LOW ACTIVITY"


    if posture == "SITTING":

        if movement in [
            "HIGH",
            "MEDIUM"
        ]:

            return "ACTIVE / RESPONSIVE"

        else:

            return "POSSIBLY INACTIVE"


    if posture == "LYING":

        if movement == "HIGH":

            return "MOVING SURVIVOR"

        elif movement == "MEDIUM":

            return "MOVING SURVIVOR"

        elif movement == "LOW":

            return "LOW ACTIVITY"

        else:

            return "POSSIBLY INACTIVE"


    return "UNKNOWN"


# ==========================================
# MAIN LOOP
# ==========================================

print()
print("====================================")
print("AIRA SURVIVOR STATUS SYSTEM")
print("====================================")
print()
print(
    f"Observation period: "
    f"{OBSERVATION_TIME} seconds"
)
print("Press Q to quit.")
print()


while True:

    ret, frame = cap.read()

    if not ret:

        break


    results = pose_model(
        frame,
        verbose=False
    )


    annotated_frame = (
        results[0].plot()
    )


    if results[0].keypoints is not None:

        keypoints_data = (
            results[0]
            .keypoints
            .xy
            .cpu()
            .numpy()
        )


        for person_id, keypoints in enumerate(
            keypoints_data
        ):

            if keypoints.shape != (17, 2):

                continue


            # ==================================
            # POSTURE
            # ==================================

            posture, confidence = (
                predict_posture(
                    keypoints
                )
            )


            # ==================================
            # MOVEMENT
            # ==================================

            if person_id in previous_keypoints:

                movement = (
                    calculate_movement(
                        keypoints,
                        previous_keypoints[
                            person_id
                        ]
                    )
                )


                movement_history[
                    person_id
                ].append(
                    movement
                )


            else:

                movement_history[
                    person_id
                ].append(0)


            previous_keypoints[
                person_id
            ] = keypoints.copy()


            # Average movement

            average_movement = np.mean(
                movement_history[
                    person_id
                ]
            )


            movement_level = (
                classify_movement(
                    average_movement
                )
            )


            # ==================================
            # STATUS
            # ==================================

            status = determine_status(
                posture,
                movement_level
            )


            # ==================================
            # DISPLAY
            # ==================================

            x = int(
                keypoints[0][0]
            )

            y = int(
                keypoints[0][1]
            )


            cv2.putText(

                annotated_frame,

                f"PERSON {person_id + 1}",

                (x, y - 90),

                cv2.FONT_HERSHEY_SIMPLEX,

                0.7,

                (0, 255, 0),

                2
            )


            cv2.putText(

                annotated_frame,

                f"Posture: {posture}",

                (x, y - 65),

                cv2.FONT_HERSHEY_SIMPLEX,

                0.6,

                (0, 255, 0),

                2
            )


            cv2.putText(

                annotated_frame,

                f"Movement: {movement_level}",

                (x, y - 40),

                cv2.FONT_HERSHEY_SIMPLEX,

                0.6,

                (0, 255, 0),

                2
            )


            cv2.putText(

                annotated_frame,

                f"Status: {status}",

                (x, y - 15),

                cv2.FONT_HERSHEY_SIMPLEX,

                0.55,

                (0, 255, 0),

                2
            )


            cv2.putText(

                annotated_frame,

                f"Confidence: "
                f"{confidence:.1f}%",

                (x, y + 10),

                cv2.FONT_HERSHEY_SIMPLEX,

                0.5,

                (0, 255, 0),

                2
            )


    # ==========================================
    # OBSERVATION TIMER
    # ==========================================

    elapsed = (
        time.time() -
        start_time
    )


    cv2.putText(

        annotated_frame,

        f"Observation: "
        f"{elapsed:.1f}s",

        (20, 40),

        cv2.FONT_HERSHEY_SIMPLEX,

        0.7,

        (0, 255, 0),

        2
    )


    cv2.imshow(

        "AIRA - Survivor Status",

        annotated_frame
    )


    if cv2.waitKey(1) & 0xFF == ord("q"):

        break


cap.release()

cv2.destroyAllWindows()