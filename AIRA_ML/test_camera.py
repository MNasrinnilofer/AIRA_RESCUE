from ultralytics import YOLO
import cv2
import math

model = YOLO("yolo11n-pose.pt")

cap = cv2.VideoCapture(0)

if not cap.isOpened():
    print("Camera could not be opened")
    exit()


def calculate_angle(a, b, c):
    ba = (a[0] - b[0], a[1] - b[1])
    bc = (c[0] - b[0], c[1] - b[1])

    dot = ba[0] * bc[0] + ba[1] * bc[1]

    mag_ba = math.sqrt(
        ba[0] ** 2 + ba[1] ** 2
    )

    mag_bc = math.sqrt(
        bc[0] ** 2 + bc[1] ** 2
    )

    if mag_ba == 0 or mag_bc == 0:
        return 0

    cosine = dot / (mag_ba * mag_bc)
    cosine = max(-1, min(1, cosine))

    return math.degrees(math.acos(cosine))


def classify_posture(keypoints):

    shoulder = (
        (keypoints[5][0] + keypoints[6][0]) / 2,
        (keypoints[5][1] + keypoints[6][1]) / 2
    )

    hip = (
        (keypoints[11][0] + keypoints[12][0]) / 2,
        (keypoints[11][1] + keypoints[12][1]) / 2
    )

    knee = (
        (keypoints[13][0] + keypoints[14][0]) / 2,
        (keypoints[13][1] + keypoints[14][1]) / 2
    )

    ankle = (
        (keypoints[15][0] + keypoints[16][0]) / 2,
        (keypoints[15][1] + keypoints[16][1]) / 2
    )

    # Body dimensions
    body_height = abs(ankle[1] - shoulder[1])
    body_width = abs(ankle[0] - shoulder[0])

    # Knee angle
    left_angle = calculate_angle(
        keypoints[11],
        keypoints[13],
        keypoints[15]
    )

    right_angle = calculate_angle(
        keypoints[12],
        keypoints[14],
        keypoints[16]
    )

    knee_angle = (left_angle + right_angle) / 2

    # -------------------------
    # LYING
    # -------------------------

    if body_width > body_height * 1.3:
        return "LYING"

    # -------------------------
    # STANDING
    # -------------------------

    if knee_angle > 150:
        return "STANDING"

    # -------------------------
    # SITTING
    # -------------------------

    return "SITTING"


print("AIRA posture detection started.")
print("Press Q to quit.")

while True:

    ret, frame = cap.read()

    if not ret:
        break

    results = model(frame, verbose=False)

    annotated_frame = results[0].plot()

    if results[0].keypoints is not None:

        keypoints_data = (
            results[0]
            .keypoints
            .xy
            .cpu()
            .numpy()
        )

        for i, person_keypoints in enumerate(
            keypoints_data
        ):

            posture = classify_posture(
                person_keypoints
            )

            x = int(person_keypoints[0][0])
            y = int(person_keypoints[0][1])

            cv2.putText(
                annotated_frame,
                f"PERSON {i + 1}: {posture}",
                (x, y - 20),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.7,
                (0, 255, 0),
                2
            )

    cv2.imshow(
        "AIRA_ML - Posture Detection",
        annotated_frame
    )

    if cv2.waitKey(1) & 0xFF == ord("q"):
        break


cap.release()
cv2.destroyAllWindows()