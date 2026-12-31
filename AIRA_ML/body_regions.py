from ultralytics import YOLO
import cv2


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
print("AIRA body-region detection started.")
print("Press Q to quit.")
print()


# ==============================
# YOLO KEYPOINT INDEXES
# ==============================

NOSE = 0

LEFT_SHOULDER = 5
RIGHT_SHOULDER = 6

LEFT_ELBOW = 7
RIGHT_ELBOW = 8

LEFT_WRIST = 9
RIGHT_WRIST = 10

LEFT_HIP = 11
RIGHT_HIP = 12

LEFT_KNEE = 13
RIGHT_KNEE = 14

LEFT_ANKLE = 15
RIGHT_ANKLE = 16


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


        for person_id, keypoints in enumerate(
            keypoints_data
        ):

            if keypoints.shape != (17, 2):
                continue


            # ==============================
            # GET BODY POINTS
            # ==============================

            nose = keypoints[NOSE]

            left_shoulder = keypoints[
                LEFT_SHOULDER
            ]

            right_shoulder = keypoints[
                RIGHT_SHOULDER
            ]

            left_elbow = keypoints[
                LEFT_ELBOW
            ]

            right_elbow = keypoints[
                RIGHT_ELBOW
            ]

            left_wrist = keypoints[
                LEFT_WRIST
            ]

            right_wrist = keypoints[
                RIGHT_WRIST
            ]

            left_hip = keypoints[
                LEFT_HIP
            ]

            right_hip = keypoints[
                RIGHT_HIP
            ]

            left_knee = keypoints[
                LEFT_KNEE
            ]

            right_knee = keypoints[
                RIGHT_KNEE
            ]

            left_ankle = keypoints[
                LEFT_ANKLE
            ]

            right_ankle = keypoints[
                RIGHT_ANKLE
            ]


            # ==============================
            # REGION CENTERS
            # ==============================

            # Chest / torso

            chest_x = int(
                (
                    left_shoulder[0]
                    + right_shoulder[0]
                    + left_hip[0]
                    + right_hip[0]
                ) / 4
            )

            chest_y = int(
                (
                    left_shoulder[1]
                    + right_shoulder[1]
                    + left_hip[1]
                    + right_hip[1]
                ) / 4
            )


            # Left arm

            left_arm_x = int(
                (
                    left_shoulder[0]
                    + left_elbow[0]
                    + left_wrist[0]
                ) / 3
            )

            left_arm_y = int(
                (
                    left_shoulder[1]
                    + left_elbow[1]
                    + left_wrist[1]
                ) / 3
            )


            # Right arm

            right_arm_x = int(
                (
                    right_shoulder[0]
                    + right_elbow[0]
                    + right_wrist[0]
                ) / 3
            )

            right_arm_y = int(
                (
                    right_shoulder[1]
                    + right_elbow[1]
                    + right_wrist[1]
                ) / 3
            )


            # Left leg

            left_leg_x = int(
                (
                    left_hip[0]
                    + left_knee[0]
                    + left_ankle[0]
                ) / 3
            )

            left_leg_y = int(
                (
                    left_hip[1]
                    + left_knee[1]
                    + left_ankle[1]
                ) / 3
            )


            # Right leg

            right_leg_x = int(
                (
                    right_hip[0]
                    + right_knee[0]
                    + right_ankle[0]
                ) / 3
            )

            right_leg_y = int(
                (
                    right_hip[1]
                    + right_knee[1]
                    + right_ankle[1]
                ) / 3
            )


            # ==============================
            # DISPLAY REGION LABELS
            # ==============================

            cv2.putText(
                annotated_frame,
                "HEAD",
                (
                    int(nose[0]),
                    int(nose[1]) - 15
                ),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.5,
                (0, 255, 0),
                2
            )


            cv2.putText(
                annotated_frame,
                "TORSO",
                (
                    chest_x,
                    chest_y
                ),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.5,
                (0, 255, 0),
                2
            )


            cv2.putText(
                annotated_frame,
                "L ARM",
                (
                    left_arm_x,
                    left_arm_y
                ),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.5,
                (0, 255, 0),
                2
            )


            cv2.putText(
                annotated_frame,
                "R ARM",
                (
                    right_arm_x,
                    right_arm_y
                ),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.5,
                (0, 255, 0),
                2
            )


            cv2.putText(
                annotated_frame,
                "L LEG",
                (
                    left_leg_x,
                    left_leg_y
                ),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.5,
                (0, 255, 0),
                2
            )


            cv2.putText(
                annotated_frame,
                "R LEG",
                (
                    right_leg_x,
                    right_leg_y
                ),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.5,
                (0, 255, 0),
                2
            )


            # ==============================
            # PERSON LABEL
            # ==============================

            cv2.putText(
                annotated_frame,
                f"PERSON {person_id + 1}",
                (20, 40),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.7,
                (0, 255, 0),
                2
            )


    # ==============================
    # SHOW
    # ==============================

    cv2.imshow(
        "AIRA - Body Regions",
        annotated_frame
    )


    # ==============================
    # QUIT
    # ==============================

    if cv2.waitKey(1) & 0xFF == ord("q"):
        break


cap.release()
cv2.destroyAllWindows()