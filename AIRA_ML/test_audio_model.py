import numpy as np
import tensorflow as tf

from sklearn.metrics import (
    classification_report,
    confusion_matrix,
    f1_score
)

# =========================
# LOAD DATA
# =========================

X = np.load("X_audio.npy")
y = np.load("y_audio.npy")

# CNN format
X = X[..., np.newaxis]

print("X shape:", X.shape)
print("y shape:", y.shape)

# =========================
# RECREATE TEST SPLIT
# =========================

from sklearn.model_selection import train_test_split

RANDOM_STATE = 42

X_temp, X_test, y_temp, y_test = train_test_split(
    X,
    y,
    test_size=0.20,
    random_state=RANDOM_STATE,
    stratify=y
)

X_train, X_val, y_train, y_val = train_test_split(
    X_temp,
    y_temp,
    test_size=0.20,
    random_state=RANDOM_STATE,
    stratify=y_temp
)

print("\nTest samples:", len(X_test))

# =========================
# LOAD BEST MODEL
# =========================

print("\nLoading best AIRA audio model...")

model = tf.keras.models.load_model(
    "aira_audio_best.keras"
)

print("Model loaded successfully.")

# =========================
# PREDICTIONS
# =========================

print("\nGenerating predictions...")

probabilities = model.predict(
    X_test,
    verbose=1
).ravel()

threshold = 0.50

y_pred = (
    probabilities >= threshold
).astype(int)

# =========================
# CLASSIFICATION REPORT
# =========================

print("\n====================================")
print("AIRA AUDIO CLASSIFICATION REPORT")
print("====================================")

print(
    classification_report(
        y_test,
        y_pred,
        target_names=[
            "Non-Distress",
            "Distress"
        ],
        digits=4
    )
)

# =========================
# CONFUSION MATRIX
# =========================

print("\n====================================")
print("CONFUSION MATRIX")
print("====================================")

cm = confusion_matrix(
    y_test,
    y_pred
)

print(cm)

# =========================
# F1 SCORE
# =========================

f1 = f1_score(
    y_test,
    y_pred
)

print("\nDistress F1 Score:", round(f1, 4))

# =========================
# SAVE TEST RESULTS
# =========================

np.save(
    "audio_test_probabilities.npy",
    probabilities
)

print("\nTest probabilities saved.")