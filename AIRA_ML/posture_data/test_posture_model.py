from ultralytics import YOLO
import cv2
import numpy as np
import joblib


# ==============================
# LOAD MODELS
# ==============================

pose_model = YOLO("yolo11n-pose.pt")

posture_model = joblib.load(
    "posture_model.pkl"
)


CLASSES = [
    "STANDING",
    "SITTING",
    "LYING"
]


# ==============================
# CAMERA
# ==============================

cap = cv2.VideoCapture(0)

if not cap.isOpened():

    print("Camera could not be opened.")
    exit()


print()
print("AIRA live posture model started.")
print("Press Q to quit.")
print()


# ==============================
# MAIN LOOP
# ==============================

while True:

    ret, frame = cap.read()

    if not ret:

        print("Could not read camera frame.")
        break


    # Get pose
    results = pose_model(
        frame,
        verbose=False
    )


    annotated_frame = results[0].plot()


    # Check keypoints
    if results[0].keypoints is not None:

        keypoints_data = (
            results[0]
            .keypoints
            .xy
            .cpu()
            .numpy()
        )


        for i, keypoints in enumerate(
            keypoints_data
        ):

            # Make sure all 17 keypoints exist
            if keypoints.shape != (17, 2):
                continue


            # ==============================
            # NORMALIZE KEYPOINTS
            # ==============================

            left_hip = keypoints[11]
            right_hip = keypoints[12]

            hip_center = (
                left_hip + right_hip
            ) / 2


            normalized = (
                keypoints - hip_center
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
                    normalized / scale
                )


            # Flatten
            features = (
                normalized.flatten()
                .reshape(1, -1)
            )


            # ==============================
            # PREDICT POSTURE
            # ==============================

            prediction = (
                posture_model.predict(
                    features
                )[0]
            )


            posture = CLASSES[
                prediction
            ]


            # Confidence
            probabilities = (
                posture_model.predict_proba(
                    features
                )[0]
            )


            confidence = (
                probabilities[prediction]
                * 100
            )


            # ==============================
            # DISPLAY
            # ==============================

            x = int(keypoints[0][0])
            y = int(keypoints[0][1])


            cv2.putText(

                annotated_frame,

                f"PERSON {i + 1}",

                (x, y - 45),

                cv2.FONT_HERSHEY_SIMPLEX,

                0.7,

                (0, 255, 0),

                2
            )


            cv2.putText(

                annotated_frame,

                f"Posture: {posture}",

                (x, y - 20),

                cv2.FONT_HERSHEY_SIMPLEX,

                0.7,

                (0, 255, 0),

                2
            )


            cv2.putText(

                annotated_frame,

                f"Confidence: {confidence:.1f}%",

                (x, y + 5),

                cv2.FONT_HERSHEY_SIMPLEX,

                0.6,

                (0, 255, 0),

                2
            )


    # ==============================
    # SHOW CAMERA
    # ==============================

    cv2.imshow(

        "AIRA_ML - Trained Posture",

        annotated_frame
    )


    # Quit
    if cv2.waitKey(1) & 0xFF == ord("q"):

        break


cap.release()

cv2.destroyAllWindows()