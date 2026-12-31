import numpy as np
import tensorflow as tf

from sklearn.model_selection import train_test_split
from sklearn.utils.class_weight import compute_class_weight
from sklearn.metrics import classification_report, confusion_matrix, f1_score

# ============================================================
# CONFIGURATION
# ============================================================

DATA_X = "X_audio.npy"
DATA_Y = "y_audio.npy"

BEST_MODEL = "aira_audio_best_v2.keras"
FINAL_MODEL = "aira_audio_model_v2.keras"

RANDOM_STATE = 42

# ============================================================
# LOAD DATA
# ============================================================

print("\n========================================")
print("        AIRA AUDIO AI V2")
print("========================================")

X = np.load(DATA_X)
y = np.load(DATA_Y)

print("Original X shape:", X.shape)
print("Original y shape:", y.shape)

# Add CNN channel
X = X[..., np.newaxis]

print("CNN X shape:", X.shape)

# ============================================================
# TRAIN / VALIDATION / TEST SPLIT
# ============================================================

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

print("\nDataset split:")
print("Training:", len(X_train))
print("Validation:", len(X_val))
print("Testing:", len(X_test))

# ============================================================
# CLASS WEIGHTS
# ============================================================

classes = np.unique(y_train)

weights = compute_class_weight(
    class_weight="balanced",
    classes=classes,
    y=y_train
)

class_weights = dict(zip(classes, weights))

print("\nClass weights:")
print(class_weights)

# ============================================================
# DATA AUGMENTATION
# ============================================================

data_augmentation = tf.keras.Sequential([
    tf.keras.layers.RandomTranslation(
        height_factor=0.08,
        width_factor=0.08
    ),
    tf.keras.layers.RandomZoom(
        height_factor=0.08,
        width_factor=0.08
    ),
])

# ============================================================
# CNN MODEL
# ============================================================

model = tf.keras.Sequential([

    tf.keras.layers.Input(shape=(40, 94, 1)),

    # ----- Block 1 -----

    data_augmentation,

    tf.keras.layers.Conv2D(
        32,
        (3, 3),
        padding="same",
        activation="relu"
    ),

    tf.keras.layers.BatchNormalization(),

    tf.keras.layers.MaxPooling2D((2, 2)),

    tf.keras.layers.Dropout(0.20),

    # ----- Block 2 -----

    tf.keras.layers.Conv2D(
        64,
        (3, 3),
        padding="same",
        activation="relu"
    ),

    tf.keras.layers.BatchNormalization(),

    tf.keras.layers.MaxPooling2D((2, 2)),

    tf.keras.layers.Dropout(0.25),

    # ----- Block 3 -----

    tf.keras.layers.Conv2D(
        128,
        (3, 3),
        padding="same",
        activation="relu"
    ),

    tf.keras.layers.BatchNormalization(),

    tf.keras.layers.MaxPooling2D((2, 2)),

    tf.keras.layers.Dropout(0.30),

    # ----- Feature extraction -----

    tf.keras.layers.GlobalAveragePooling2D(),

    tf.keras.layers.Dense(
        64,
        activation="relu"
    ),

    tf.keras.layers.BatchNormalization(),

    tf.keras.layers.Dropout(0.40),

    # ----- Binary output -----

    tf.keras.layers.Dense(
        1,
        activation="sigmoid"
    )
])

# ============================================================
# COMPILE
# ============================================================

model.compile(
    optimizer=tf.keras.optimizers.Adam(
        learning_rate=0.001
    ),

    loss="binary_crossentropy",

    metrics=[
        tf.keras.metrics.BinaryAccuracy(
            name="accuracy"
        ),

        tf.keras.metrics.Precision(
            name="precision"
        ),

        tf.keras.metrics.Recall(
            name="recall"
        ),

        tf.keras.metrics.AUC(
            name="auc"
        )
    ]
)

print("\nModel architecture:")
model.summary()

# ============================================================
# CALLBACKS
# ============================================================

callbacks = [

    tf.keras.callbacks.ModelCheckpoint(
        BEST_MODEL,
        monitor="val_auc",
        mode="max",
        save_best_only=True,
        verbose=1
    ),

    tf.keras.callbacks.ReduceLROnPlateau(
        monitor="val_loss",
        factor=0.5,
        patience=3,
        min_lr=1e-6,
        verbose=1
    ),

    tf.keras.callbacks.EarlyStopping(
        monitor="val_auc",
        mode="max",
        patience=7,
        restore_best_weights=True,
        verbose=1
    )
]

# ============================================================
# TRAIN
# ============================================================

print("\n========================================")
print("Starting AIRA Audio AI V2 training...")
print("========================================\n")

history = model.fit(

    X_train,
    y_train,

    validation_data=(
        X_val,
        y_val
    ),

    epochs=50,

    batch_size=32,

    class_weight=class_weights,

    callbacks=callbacks,

    verbose=1
)

# ============================================================
# LOAD BEST MODEL
# ============================================================

print("\nLoading best model...")

model = tf.keras.models.load_model(
    BEST_MODEL
)

# ============================================================
# EVALUATION
# ============================================================

print("\n========================================")
print("Evaluating AIRA Audio AI V2")
print("========================================")

results = model.evaluate(
    X_test,
    y_test,
    verbose=1
)

print("\nTest metrics:")

for name, value in zip(
    model.metrics_names,
    results
):
    print(f"{name}: {value:.4f}")

# ============================================================
# PREDICTIONS
# ============================================================

print("\nGenerating predictions...")

probabilities = model.predict(
    X_test,
    verbose=1
).ravel()

# Standard threshold
threshold = 0.50

predictions = (
    probabilities >= threshold
).astype(int)

# ============================================================
# CLASSIFICATION REPORT
# ============================================================

print("\n========================================")
print("CLASSIFICATION REPORT")
print("========================================")

print(
    classification_report(
        y_test,
        predictions,
        target_names=[
            "Non-Distress",
            "Distress"
        ],
        digits=4
    )
)

# ============================================================
# CONFUSION MATRIX
# ============================================================

print("\n========================================")
print("CONFUSION MATRIX")
print("========================================")

cm = confusion_matrix(
    y_test,
    predictions
)

print(cm)

# ============================================================
# F1 SCORE
# ============================================================

f1 = f1_score(
    y_test,
    predictions
)

print(f"\nF1 Score: {f1:.4f}")

# ============================================================
# SAVE FINAL MODEL
# ============================================================

model.save(
    FINAL_MODEL
)

print("\n========================================")
print("AIRA AUDIO AI V2 COMPLETE")
print("========================================")

print("Best model:")
print(BEST_MODEL)

print("\nFinal model:")
print(FINAL_MODEL)