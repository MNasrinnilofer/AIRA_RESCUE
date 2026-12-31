from ultralytics import YOLO
import cv2
import numpy as np
import math
import time
from collections import deque


# ==============================
# LOAD YOLO POSE MODEL
# ==============================

model = YOLO("yolo11n-pose.pt")


# ==============================
# CAMERA
# ==============================

cap = cv2.VideoCapture(0)

if not cap.isOpened():
    print("Camera could not be opened.")
    exit()


print()
print("AIRA stable movement detection started.")
print("Press Q to quit.")
print()


# ==============================
# SETTINGS
# ==============================

# Ignore tiny keypoint movements
NOISE_THRESHOLD = 4.0

# Number of movement measurements to remember
HISTORY_SIZE = 15

# Store recent movement values
movement_history = deque(
    maxlen=HISTORY_SIZE
)


previous_keypoints = None


# ==============================
# MOVEMENT CALCULATION
# ==============================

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

        # Ignore tiny detection noise
        if distance < NOISE_THRESHOLD:
            distance = 0

        distances.append(distance)

    return np.mean(distances)


# ==============================
# MOVEMENT CLASSIFICATION
# ==============================

def classify_movement(score):

    if score < 1.5:

        return "VERY LOW"

    elif score < 4:

        return "LOW"

    elif score < 8:

        return "MEDIUM"

    else:

        return "HIGH"


# ==============================
# MAIN LOOP
# ==============================

while True:

    ret, frame = cap.read()

    if not ret:
        print("Could not read camera frame.")
        break


    results = model(
        frame,
        verbose=False
    )


    annotated_frame = results[0].plot()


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


            # ==============================
            # CALCULATE MOVEMENT
            # ==============================

            if previous_keypoints is not None:

                movement = calculate_movement(
                    current_keypoints,
                    previous_keypoints
                )


                movement_history.append(
                    movement
                )


                # Average recent movement
                average_movement = np.mean(
                    movement_history
                )


                movement_level = (
                    classify_movement(
                        average_movement
                    )
                )


                # ==============================
                # DISPLAY
                # ==============================

                cv2.putText(

                    annotated_frame,

                    f"Movement: {movement_level}",

                    (20, 40),

                    cv2.FONT_HERSHEY_SIMPLEX,

                    0.8,

                    (0, 255, 0),

                    2
                )


                cv2.putText(

                    annotated_frame,

                    f"Movement Score: "
                    f"{average_movement:.2f}",

                    (20, 75),

                    cv2.FONT_HERSHEY_SIMPLEX,

                    0.7,

                    (0, 255, 0),

                    2
                )


            previous_keypoints = (
                current_keypoints.copy()
            )


    # ==============================
    # SHOW
    # ==============================

    cv2.imshow(

        "AIRA_ML - Stable Movement",

        annotated_frame
    )


    # ==============================
    # QUIT
    # ==============================

    if cv2.waitKey(1) & 0xFF == ord("q"):

        break


cap.release()
cv2.destroyAllWindows()