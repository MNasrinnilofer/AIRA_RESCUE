import os
import numpy as np

from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix
)

import joblib


# ==========================================
# AIRA PUBLIC POSTURE MODEL V2
# ==========================================

DATASET_PATH = "posture_data_public"

CLASSES = [
    "standing",
    "sitting",
    "lying"
]

# Balance all three classes
SAMPLES_PER_CLASS = 852


X = []
y = []


print("==============================================")
print("     AIRA PUBLIC POSTURE MODEL V2")
print("==============================================")
print()


# ==========================================
# LOAD DATA
# ==========================================

rng = np.random.default_rng(42)


for label, posture in enumerate(CLASSES):

    folder = os.path.join(
        DATASET_PATH,
        posture
    )

    if not os.path.exists(folder):

        print(
            f"ERROR: {folder} not found"
        )

        continue


    files = [
        file
        for file in os.listdir(folder)
        if file.endswith(".npy")
    ]


    print(
        f"{posture.upper():10} : "
        f"{len(files)} available"
    )


    # ======================================
    # BALANCE DATASET
    # ======================================

    if len(files) < SAMPLES_PER_CLASS:

        print(
            f"WARNING: Only {len(files)} "
            f"samples available."
        )

        selected_files = files

    else:

        selected_files = rng.choice(
            files,
            SAMPLES_PER_CLASS,
            replace=False
        )


    print(
        f"{posture.upper():10} : "
        f"{len(selected_files)} used"
    )


    # ======================================
    # PROCESS KEYPOINTS
    # ======================================

    for file in selected_files:

        filepath = os.path.join(
            folder,
            file
        )


        keypoints = np.load(
            filepath
        )


        if keypoints.shape != (17, 2):

            continue


        # ==================================
        # NORMALIZATION
        # SAME AS EDGE MODEL
        # ==================================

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


        # ==================================
        # 34 FEATURES
        # ==================================

        features = (
            normalized
            .flatten()
        )


        X.append(features)

        y.append(label)


# ==========================================
# NUMPY
# ==========================================

X = np.array(X)

y = np.array(y)


print()
print("----------------------------------------------")
print("Dataset prepared")
print("----------------------------------------------")

print(
    "Total samples:",
    len(X)
)

print(
    "Features per sample:",
    X.shape[1]
)


# ==========================================
# TRAIN / TEST SPLIT
# ==========================================

X_train, X_test, y_train, y_test = train_test_split(

    X,

    y,

    test_size=0.20,

    random_state=42,

    stratify=y
)


print()

print(
    "Training samples:",
    len(X_train)
)

print(
    "Testing samples :",
    len(X_test)
)


# ==========================================
# RANDOM FOREST
# ==========================================

print()

print(
    "Training Random Forest..."
)


model = RandomForestClassifier(

    n_estimators=500,

    max_depth=None,

    min_samples_split=2,

    min_samples_leaf=1,

    random_state=42,

    n_jobs=-1
)


model.fit(
    X_train,
    y_train
)


# ==========================================
# PREDICTION
# ==========================================

predictions = model.predict(
    X_test
)


# ==========================================
# ACCURACY
# ==========================================

accuracy = accuracy_score(
    y_test,
    predictions
)


print()

print("==============================================")
print("     AIRA POSTURE MODEL V2 RESULTS")
print("==============================================")

print(
    f"Accuracy: {accuracy * 100:.2f}%"
)


# ==========================================
# CLASSIFICATION REPORT
# ==========================================

print()

print(
    classification_report(

        y_test,

        predictions,

        target_names=CLASSES,

        zero_division=0
    )
)


# ==========================================
# CONFUSION MATRIX
# ==========================================

print(
    "Confusion Matrix:"
)


matrix = confusion_matrix(
    y_test,
    predictions
)


print(matrix)


# ==========================================
# SAVE MODEL
# ==========================================

MODEL_FILE = "posture_model_v2.pkl"


joblib.dump(
    model,
    MODEL_FILE
)


print()

print("==============================================")
print("MODEL SAVED")
print("==============================================")

print(
    f"Saved as: {MODEL_FILE}"
)

print()

print(
    "AIRA posture model V2 is ready."
)