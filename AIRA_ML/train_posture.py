import os
import numpy as np

from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, classification_report
import joblib


# ==============================
# AIRA POSTURE DATASET
# ==============================

DATASET_PATH = "posture_data"

CLASSES = [
    "standing",
    "sitting",
    "lying"
]


X = []
y = []


print("================================")
print("AIRA POSTURE MODEL TRAINING")
print("================================")
print()


# ==============================
# LOAD DATA
# ==============================

for label, posture in enumerate(CLASSES):

    folder = os.path.join(
        DATASET_PATH,
        posture
    )

    if not os.path.exists(folder):
        print(f"{posture.upper()}: folder not found")
        continue

    files = [
        file
        for file in os.listdir(folder)
        if file.endswith(".npy")
    ]

    print(
        f"{posture.upper()}: "
        f"{len(files)} samples"
    )

    # Skip empty folders
    if len(files) == 0:
        continue

    for file in files:

        filepath = os.path.join(
            folder,
            file
        )

        keypoints = np.load(filepath)

        # Make sure the pose contains 17 keypoints
        if keypoints.shape != (17, 2):
            print(
                f"Skipping invalid file: {file}"
            )
            continue

        # ==============================
        # NORMALIZE KEYPOINTS
        # ==============================

        # Use hip center as reference
        left_hip = keypoints[11]
        right_hip = keypoints[12]

        hip_center = (
            left_hip + right_hip
        ) / 2

        normalized = keypoints - hip_center

        # Scale using shoulder-to-hip distance
        left_shoulder = keypoints[5]
        right_shoulder = keypoints[6]

        shoulder_center = (
            left_shoulder + right_shoulder
        ) / 2

        scale = np.linalg.norm(
            shoulder_center - hip_center
        )

        if scale > 0:
            normalized = normalized / scale

        # Flatten 17 × 2 → 34 features
        features = normalized.flatten()

        X.append(features)
        y.append(label)


# ==============================
# CONVERT TO NUMPY
# ==============================

X = np.array(X)
y = np.array(y)


print()
print("Total samples:", len(X))


# ==============================
# CHECK DATA
# ==============================

unique_classes = np.unique(y)

if len(unique_classes) < 2:

    print()
    print("ERROR:")
    print("At least 2 posture classes are required.")

    exit()


print()
print("Classes found:")

for class_id in unique_classes:

    print(
        f"{class_id} = "
        f"{CLASSES[class_id]}"
    )


# ==============================
# TRAIN / TEST SPLIT
# ==============================

X_train, X_test, y_train, y_test = train_test_split(

    X,
    y,

    test_size=0.20,

    random_state=42,

    stratify=y
)


print()
print("Training samples:", len(X_train))
print("Testing samples:", len(X_test))


# ==============================
# RANDOM FOREST MODEL
# ==============================

print()
print("Training model...")


model = RandomForestClassifier(

    n_estimators=200,

    random_state=42,

    n_jobs=-1
)


model.fit(
    X_train,
    y_train
)


# ==============================
# EVALUATE MODEL
# ==============================

predictions = model.predict(
    X_test
)


accuracy = accuracy_score(
    y_test,
    predictions
)


print()
print("================================")
print("AIRA POSTURE MODEL RESULTS")
print("================================")

print(
    f"Accuracy: {accuracy * 100:.2f}%"
)


# Only report classes actually present
target_labels = np.unique(
    np.concatenate(
        (y_test, predictions)
    )
)


target_names = [
    CLASSES[i]
    for i in target_labels
]


print()

print(
    classification_report(

        y_test,

        predictions,

        labels=target_labels,

        target_names=target_names,

        zero_division=0
    )
)


# ==============================
# SAVE MODEL
# ==============================

model_filename = "posture_model.pkl"


joblib.dump(
    model,
    model_filename
)


print()
print("================================")
print("MODEL SAVED")
print("================================")

print(
    f"Saved as: {model_filename}"
)

print()
print("AIRA posture model is ready.")