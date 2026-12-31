from ultralytics import YOLO
import cv2
import numpy as np
import os
import time

model = YOLO("yolo11n-pose.pt")

posture = input("Enter posture (standing/sitting/lying): ").lower()

if posture not in ["standing", "sitting", "lying"]:
    print("Invalid posture.")
    exit()

save_folder = os.path.join("posture_data", posture)
os.makedirs(save_folder, exist_ok=True)

cap = cv2.VideoCapture(0)

if not cap.isOpened():
    print("Camera could not be opened.")
    exit()

count = len(os.listdir(save_folder))

last_saved_time = 0
save_interval = 0.5

print()
print(f"Collecting: {posture.upper()}")
print("Stand/sit/lie in front of the camera.")
print("Samples will save automatically.")
print("Press Q to stop.")
print()

while True:

    ret, frame = cap.read()

    if not ret:
        break

    results = model(frame, verbose=False)

    annotated_frame = results[0].plot()

    if results[0].keypoints is not None:

        keypoints = results[0].keypoints.xy.cpu().numpy()

        if len(keypoints) > 0:

            person = keypoints[0]

            current_time = time.time()

            if current_time - last_saved_time >= save_interval:

                filename = os.path.join(
                    save_folder,
                    f"pose_{count}.npy"
                )

                np.save(filename, person)

                count += 1
                last_saved_time = current_time

                print(f"Saved sample {count}")

            cv2.putText(
                annotated_frame,
                f"COLLECTING: {posture.upper()}",
                (20, 40),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.8,
                (0, 255, 0),
                2
            )

            cv2.putText(
                annotated_frame,
                f"Samples: {count}",
                
                (20, 75),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.7,
                (0, 255, 0),
                2
            )

            cv2.putText(
                annotated_frame,
                "Press Q to stop",
                (20, 110),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.6,
                (0, 255, 0),
                2
            )

    cv2.imshow(
        "AIRA - Automatic Pose Collection",
        annotated_frame
    )

    if cv2.waitKey(1) & 0xFF == ord("q"):
        break

cap.release()
cv2.destroyAllWindows()