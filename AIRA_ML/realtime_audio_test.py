import sounddevice as sd
import soundfile as sf
import librosa
import numpy as np
import tensorflow as tf

# -----------------------------
# SETTINGS
# -----------------------------

SAMPLE_RATE = 16000
DURATION = 5
THRESHOLD = 0.40

MODEL_PATH = "aira_audio_best.keras"

# -----------------------------
# LOAD MODEL
# -----------------------------

print("Loading AIRA audio model...")

model = tf.keras.models.load_model(MODEL_PATH)

print("Model loaded successfully.")
print()

# -----------------------------
# RECORD AUDIO
# -----------------------------

print("=" * 60)
print("AIRA REAL-TIME AUDIO DISTRESS DETECTION")
print("=" * 60)

input("Press ENTER to start recording...")

print()
print(f"Recording for {DURATION} seconds...")

audio = sd.rec(
    int(DURATION * SAMPLE_RATE),
    samplerate=SAMPLE_RATE,
    channels=1,
    dtype="float32"
)

sd.wait()

print("Recording complete.")

# Convert to 1D
audio = audio.flatten()

# Save recording
sf.write(
    "realtime_test.wav",
    audio,
    SAMPLE_RATE
)

print("Audio saved as realtime_test.wav")

# -----------------------------
# EXTRACT MFCC
# -----------------------------

print()
print("Extracting MFCC features...")

mfcc = librosa.feature.mfcc(
    y=audio,
    sr=SAMPLE_RATE,
    n_mfcc=40
)

# Make exactly 94 time frames
TARGET_FRAMES = 94

if mfcc.shape[1] < TARGET_FRAMES:

    pad_width = TARGET_FRAMES - mfcc.shape[1]

    mfcc = np.pad(
        mfcc,
        ((0, 0), (0, pad_width)),
        mode="constant"
    )

else:

    mfcc = mfcc[:, :TARGET_FRAMES]

# Model expects:
# (samples, 40, 94, 1)

X = mfcc[np.newaxis, ..., np.newaxis]

print("MFCC shape:", mfcc.shape)

# -----------------------------
# PREDICTION
# -----------------------------

print()
print("Running AIRA audio model...")

probability = model.predict(
    X,
    verbose=0
)[0][0]

# -----------------------------
# RESULT
# -----------------------------

print()
print("=" * 60)
print("AIRA AUDIO RESULT")
print("=" * 60)

print(f"Distress probability : {probability * 100:.2f}%")
print(f"Decision threshold   : {THRESHOLD * 100:.0f}%")

if probability >= THRESHOLD:

    print()
    print("🚨 DISTRESS DETECTED")
    print("AIRA should escalate this audio event.")

else:

    print()
    print("NORMAL / NON-DISTRESS")
    print("No audio distress detected.")

print("=" * 60)