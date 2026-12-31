from ultralytics import YOLO
import cv2
import numpy as np
import os

# ==========================================
# AIRA POSTURE KEYPOINT EXTRACTION
# ==========================================

DATASET_PATH = "posture_dataset"
OUTPUT_PATH = "posture_data_public"

CLASSES = [
    "standing",
    "sitting",
    "lying"
]

print("==============================================")
print("       AIRA POSTURE DATASET PROCESSOR")
print("==============================================")

# Load YOLO11 Pose
print()
print("[AIRA] Loading YOLO11 Pose model...")

model = YOLO("yolo11n-pose.pt")

print("[AIRA] YOLO11 Pose loaded.")
print()

total_saved = 0
total_skipped = 0

for posture in CLASSES:

    input_folder = os.path.join(
        DATASET_PATH,
        posture.capitalize()
    )

    output_folder = os.path.join(
        OUTPUT_PATH,
        posture
    )

    os.makedirs(output_folder, exist_ok=True)

    print("----------------------------------------------")
    print(f"POSTURE: {posture.upper()}")
    print("----------------------------------------------")

    if not os.path.exists(input_folder):

        print(f"[ERROR] Folder not found: {input_folder}")
        continue

    files = [
        file
        for file in os.listdir(input_folder)
        if file.lower().endswith(
            (".jpg", ".jpeg", ".png", ".bmp", ".webp")
        )
    ]

    print(f"Images found: {len(files)}")

    saved = 0
    skipped = 0

    for index, filename in enumerate(files):

        image_path = os.path.join(
            input_folder,
            filename
        )

        image = cv2.imread(image_path)

        if image is None:

            skipped += 1
            continue

        # ==========================================
        # YOLO11 POSE
        # ==========================================

        results = model(
            image,
            verbose=False
        )

        result = results[0]

        if result.keypoints is None:

            skipped += 1
            continue

        if len(result.keypoints) == 0:

            skipped += 1
            continue

        # ==========================================
        # GET KEYPOINTS
        # ==========================================

        keypoints = (
            result.keypoints.xy
            .cpu()
            .numpy()
        )

        if len(keypoints) == 0:

            skipped += 1
            continue

        # Use the first detected person
        person = keypoints[0]

        # Must contain exactly 17 COCO keypoints
        if person.shape != (17, 2):

            skipped += 1
            continue

        # ==========================================
        # NORMALIZATION
        # ==========================================

        left_hip = person[11]
        right_hip = person[12]

        hip_center = (
            left_hip + right_hip
        ) / 2

        normalized = person - hip_center

        left_shoulder = person[5]
        right_shoulder = person[6]

        shoulder_center = (
            left_shoulder + right_shoulder
        ) / 2

        scale = np.linalg.norm(
            shoulder_center - hip_center
        )

        if scale <= 0:

            skipped += 1
            continue

        normalized = normalized / scale

        # ==========================================
        # SAVE
        # ==========================================

        output_file = os.path.join(
            output_folder,
            f"pose_{saved}.npy"
        )

        np.save(
            output_file,
            normalized
        )

        saved += 1
        total_saved += 1

        if saved % 100 == 0:

            print(
                f"Processed: {saved}/{len(files)}"
            )

    total_skipped += skipped

    print()
    print(f"Valid samples : {saved}")
    print(f"Skipped       : {skipped}")
    print()

# ==========================================
# FINAL RESULT
# ==========================================

print("==============================================")
print("          EXTRACTION COMPLETE")
print("==============================================")

print()
print(f"Total valid samples : {total_saved}")
print(f"Total skipped       : {total_skipped}")

print()
print("Generated dataset:")
print()
print("posture_data_public/")
print("    ├── standing/")
print("    ├── sitting/")
print("    └── lying/")
print()

print("AIRA posture keypoint dataset is ready.")