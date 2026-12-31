import os
import numpy as np
import joblib

from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix
)


# ============================================================
# AIRA POSTURE AI V2
# Geometry-Based Posture Classification
# ============================================================

DATASET_PATH = "posture_data_public"

CLASSES = [
    "standing",
    "sitting",
    "lying"
]

SAMPLES_PER_CLASS = 852


# ============================================================
# KEYPOINT INDEXES
# ============================================================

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


# ============================================================
# FEATURE FUNCTIONS
# ============================================================

def distance(p1, p2):

    return np.linalg.norm(
        p1 - p2
    )


def calculate_angle(a, b, c):

    ba = a - b
    bc = c - b

    denominator = (
        np.linalg.norm(ba) *
        np.linalg.norm(bc)
    )

    if denominator == 0:
        return 0.0

    cosine = np.dot(
        ba,
        bc
    ) / denominator

    cosine = np.clip(
        cosine,
        -1.0,
        1.0
    )

    return np.degrees(
        np.arccos(cosine)
    )


# ============================================================
# FEATURE EXTRACTION
# ============================================================

def extract_features(keypoints):

    # --------------------------------------------------------
    # BODY CENTERS
    # --------------------------------------------------------

    shoulder_center = (
        keypoints[LEFT_SHOULDER] +
        keypoints[RIGHT_SHOULDER]
    ) / 2

    hip_center = (
        keypoints[LEFT_HIP] +
        keypoints[RIGHT_HIP]
    ) / 2


    # --------------------------------------------------------
    # BODY SCALE
    # --------------------------------------------------------

    body_scale = distance(
        shoulder_center,
        hip_center
    )

    if body_scale < 1e-6:
        body_scale = 1.0


    # --------------------------------------------------------
    # NORMALIZED KEYPOINTS
    # --------------------------------------------------------

    normalized = (
        keypoints -
        hip_center
    ) / body_scale


    features = []


    # --------------------------------------------------------
    # NORMALIZED KEYPOINT COORDINATES
    # --------------------------------------------------------

    for point in normalized:

        features.extend([
            point[0],
            point[1]
        ])


    # --------------------------------------------------------
    # BODY LENGTH FEATURES
    # --------------------------------------------------------

    features.extend([

        distance(
            keypoints[LEFT_SHOULDER],
            keypoints[LEFT_HIP]
        ) / body_scale,

        distance(
            keypoints[RIGHT_SHOULDER],
            keypoints[RIGHT_HIP]
        ) / body_scale,

        distance(
            shoulder_center,
            hip_center
        ) / body_scale
    ])


    # --------------------------------------------------------
    # LEG FEATURES
    # --------------------------------------------------------

    features.extend([

        distance(
            keypoints[LEFT_HIP],
            keypoints[LEFT_KNEE]
        ) / body_scale,

        distance(
            keypoints[LEFT_KNEE],
            keypoints[LEFT_ANKLE]
        ) / body_scale,

        distance(
            keypoints[RIGHT_HIP],
            keypoints[RIGHT_KNEE]
        ) / body_scale,

        distance(
            keypoints[RIGHT_KNEE],
            keypoints[RIGHT_ANKLE]
        ) / body_scale
    ])


    # --------------------------------------------------------
    # ARM FEATURES
    # --------------------------------------------------------

    features.extend([

        distance(
            keypoints[LEFT_SHOULDER],
            keypoints[LEFT_ELBOW]
        ) / body_scale,

        distance(
            keypoints[LEFT_ELBOW],
            keypoints[LEFT_WRIST]
        ) / body_scale,

        distance(
            keypoints[RIGHT_SHOULDER],
            keypoints[RIGHT_ELBOW]
        ) / body_scale,

        distance(
            keypoints[RIGHT_ELBOW],
            keypoints[RIGHT_WRIST]
        ) / body_scale
    ])


    # --------------------------------------------------------
    # JOINT ANGLES
    # --------------------------------------------------------

    angles = [

        # Left elbow
        calculate_angle(
            keypoints[LEFT_SHOULDER],
            keypoints[LEFT_ELBOW],
            keypoints[LEFT_WRIST]
        ),

        # Right elbow
        calculate_angle(
            keypoints[RIGHT_SHOULDER],
            keypoints[RIGHT_ELBOW],
            keypoints[RIGHT_WRIST]
        ),

        # Left knee
        calculate_angle(
            keypoints[LEFT_HIP],
            keypoints[LEFT_KNEE],
            keypoints[LEFT_ANKLE]
        ),

        # Right knee
        calculate_angle(
            keypoints[RIGHT_HIP],
            keypoints[RIGHT_KNEE],
            keypoints[RIGHT_ANKLE]
        ),

        # Left hip
        calculate_angle(
            keypoints[LEFT_SHOULDER],
            keypoints[LEFT_HIP],
            keypoints[LEFT_KNEE]
        ),

        # Right hip
        calculate_angle(
            keypoints[RIGHT_SHOULDER],
            keypoints[RIGHT_HIP],
            keypoints[RIGHT_KNEE]
        )
    ]


    features.extend(
        angles
    )


    # --------------------------------------------------------
    # TORSO ORIENTATION
    # --------------------------------------------------------

    torso_vector = (
        shoulder_center -
        hip_center
    )

    torso_angle = np.degrees(
        np.arctan2(
            torso_vector[1],
            torso_vector[0]
        )
    )


    features.append(
        torso_angle
    )


    # --------------------------------------------------------
    # LEG ORIENTATION
    # --------------------------------------------------------

    left_leg_vector = (
        keypoints[LEFT_ANKLE] -
        keypoints[LEFT_HIP]
    )

    right_leg_vector = (
        keypoints[RIGHT_ANKLE] -
        keypoints[RIGHT_HIP]
    )


    left_leg_angle = np.degrees(
        np.arctan2(
            left_leg_vector[1],
            left_leg_vector[0]
        )
    )

    right_leg_angle = np.degrees(
        np.arctan2(
            right_leg_vector[1],
            right_leg_vector[0]
        )
    )


    features.extend([

        left_leg_angle,
        right_leg_angle
    ])


    return np.array(
        features,
        dtype=np.float32
    )


# ============================================================
# LOAD DATASET
# ============================================================

X = []
y = []


print()
print("================================================")
print("        AIRA POSTURE AI V2 TRAINING")
print("================================================")
print()


rng = np.random.default_rng(
    42
)


for label, posture in enumerate(CLASSES):

    folder = os.path.join(
        DATASET_PATH,
        posture
    )


    if not os.path.exists(folder):

        print(
            f"[ERROR] Folder not found: {folder}"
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


    if len(files) > SAMPLES_PER_CLASS:

        files = rng.choice(
            files,
            SAMPLES_PER_CLASS,
            replace=False
        )


    print(
        f"{posture.upper():10} : "
        f"{len(files)} used"
    )


    for file in files:

        filepath = os.path.join(
            folder,
            file
        )


        try:

            keypoints = np.load(
                filepath
            )


            if keypoints.shape != (17, 2):

                continue


            features = extract_features(
                keypoints
            )


            X.append(
                features
            )

            y.append(
                label
            )


        except Exception as error:

            print(
                f"Skipping {file}: {error}"
            )


# ============================================================
# NUMPY CONVERSION
# ============================================================

X = np.array(
    X,
    dtype=np.float32
)

y = np.array(
    y
)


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


# ============================================================
# TRAIN / TEST SPLIT
# ============================================================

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
    "Testing samples:",
    len(X_test)
)


# ============================================================
# RANDOM FOREST V2
# ============================================================

print()
print("Training Random Forest V2...")
print()


model = RandomForestClassifier(

    n_estimators=500,

    max_depth=None,

    min_samples_split=2,

    min_samples_leaf=1,

    class_weight="balanced",

    random_state=42,

    n_jobs=-1
)


model.fit(
    X_train,
    y_train
)


# ============================================================
# PREDICTION
# ============================================================

predictions = model.predict(
    X_test
)


# ============================================================
# ACCURACY
# ============================================================

accuracy = accuracy_score(
    y_test,
    predictions
)


print()
print("================================================")
print("        AIRA POSTURE AI V2 RESULTS")
print("================================================")


print(
    f"Accuracy: {accuracy * 100:.2f}%"
)


# ============================================================
# CLASSIFICATION REPORT
# ============================================================

print()

print(
    classification_report(

        y_test,

        predictions,

        target_names=CLASSES,

        zero_division=0
    )
)


# ============================================================
# CONFUSION MATRIX
# ============================================================

print(
    "Confusion Matrix:"
)


matrix = confusion_matrix(
    y_test,
    predictions
)


print(
    matrix
)


# ============================================================
# SAVE MODEL
# ============================================================

MODEL_FILE = (
    "posture_model_v2.pkl"
)


joblib.dump(
    model,
    MODEL_FILE
)


print()
print("================================================")
print("MODEL SAVED")
print("================================================")


print(
    f"Saved as: {MODEL_FILE}"
)

print()
print(
    "AIRA Posture AI V2 is ready."
)