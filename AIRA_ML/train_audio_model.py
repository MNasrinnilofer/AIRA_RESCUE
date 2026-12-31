import numpy as np
import tensorflow as tf

from sklearn.model_selection import train_test_split
from sklearn.utils.class_weight import compute_class_weight
from sklearn.metrics import (
    classification_report,
    confusion_matrix,
    f1_score
)

# =========================
# SETTINGS
# =========================

RANDOM_STATE = 42
BATCH_SIZE = 32
EPOCHS = 50

tf.random.set_seed(RANDOM_STATE)
np.random.seed(RANDOM_STATE)

# =========================
# LOAD DATA
# =========================

X = np.load("X_audio.npy")
y = np.load("y_audio.npy")

print("Original X shape:", X.shape)
print("Original y shape:", y.shape)

# CNN format: samples, height, width, channels
X = X[..., np.newaxis]

print("CNN X shape:", X.shape)

# =========================
# TRAIN / VALIDATION / TEST
# =========================

# First: separate TEST set
X_temp, X_test, y_temp, y_test = train_test_split(
    X,
    y,
    test_size=0.20,
    random_state=RANDOM_STATE,
    stratify=y
)

# Second: separate VALIDATION set
X_train, X_val, y_train, y_val = train_test_split(
    X_temp,
    y_temp,
    test_size=0.20,
    random_state=RANDOM_STATE,
    stratify=y_temp
)

print("\nDataset split:")
print("Training samples:", len(X_train))
print("Validation samples:", len(X_val))
print("Testing samples:", len(X_test))

# =========================
# CLASS WEIGHTS
# =========================

classes = np.unique(y_train)

weights = compute_class_weight(
    class_weight="balanced",
    classes=classes,
    y=y_train
)

class_weights = dict(zip(classes, weights))

print("\nClass weights:")
print(class_weights)

# =========================
# CNN MODEL
# =========================

model = tf.keras.Sequential([

    tf.keras.layers.Input(shape=(40, 94, 1)),

    # Block 1
    tf.keras.layers.Conv2D(
        32,
        (3, 3),
        activation="relu",
        padding="same"
    ),
    tf.keras.layers.BatchNormalization(),
    tf.keras.layers.MaxPooling2D((2, 2)),
    tf.keras.layers.Dropout(0.15),

    # Block 2
    tf.keras.layers.Conv2D(
        64,
        (3, 3),
        activation="relu",
        padding="same"
    ),
    tf.keras.layers.BatchNormalization(),
    tf.keras.layers.MaxPooling2D((2, 2)),
    tf.keras.layers.Dropout(0.20),

    # Block 3
    tf.keras.layers.Conv2D(
        128,
        (3, 3),
        activation="relu",
        padding="same"
    ),
    tf.keras.layers.BatchNormalization(),
    tf.keras.layers.MaxPooling2D((2, 2)),
    tf.keras.layers.Dropout(0.25),

    # Feature aggregation
    tf.keras.layers.GlobalAveragePooling2D(),

    # Classification
    tf.keras.layers.Dense(64, activation="relu"),
    tf.keras.layers.BatchNormalization(),
    tf.keras.layers.Dropout(0.35),

    tf.keras.layers.Dense(1, activation="sigmoid")
])

# =========================
# COMPILE
# =========================

model.compile(
    optimizer=tf.keras.optimizers.Adam(
        learning_rate=0.001
    ),
    loss="binary_crossentropy",
    metrics=[
        "accuracy",
        tf.keras.metrics.Precision(name="precision"),
        tf.keras.metrics.Recall(name="recall")
    ]
)

model.summary()

# =========================
# CALLBACKS
# =========================

callbacks = [

    tf.keras.callbacks.EarlyStopping(
        monitor="val_loss",
        patience=8,
        restore_best_weights=True,
        verbose=1
    ),

    tf.keras.callbacks.ReduceLROnPlateau(
        monitor="val_loss",
        factor=0.5,
        patience=3,
        min_lr=1e-6,
        verbose=1
    ),

    tf.keras.callbacks.ModelCheckpoint(
        "aira_audio_best.keras",
        monitor="val_loss",
        save_best_only=True,
        verbose=1
    )
]

# =========================
# TRAIN
# =========================

print("\nStarting AIRA audio model training...\n")

history = model.fit(
    X_train,
    y_train,

    validation_data=(X_val, y_val),

    epochs=EPOCHS,
    batch_size=BATCH_SIZE,

    class_weight=class_weights,

    callbacks=callbacks,

    verbose=1
)

# =========================
# TEST EVALUATION
# =========================

print("\n====================================")
print("Evaluating AIRA audio model...")
print("====================================")

results = model.evaluate(
    X_test,
    y_test,
    verbose=1
)

print("\nTest Results:")

for name, value in zip(model.metrics_names, results):
    print(f"{name}: {value:.4f}")

# =========================
# PREDICTIONS
# =========================

print("\nGenerating predictions...")

probabilities = model.predict(
    X_test,
    verbose=1
).ravel()

# Default threshold
threshold = 0.50

y_pred = (probabilities >= threshold).astype(int)

# =========================
# CLASSIFICATION REPORT
# =========================

print("\n====================================")
print("CLASSIFICATION REPORT")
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

cm = confusion_matrix(
    y_test,
    y_pred
)

print("\n====================================")
print("CONFUSION MATRIX")
print("====================================")

print(cm)

# =========================
# F1 SCORE
# =========================

f1 = f1_score(
    y_test,
    y_pred
)

print("\nF1 Score:", round(f1, 4))

# =========================
# SAVE FINAL MODEL
# =========================

model.save(
    "aira_audio_model.keras"
)

print("\n====================================")
print("AIRA AUDIO MODEL SAVED")
print("====================================")

print("Best model: aira_audio_best.keras")
print("Final model: aira_audio_model.keras")
