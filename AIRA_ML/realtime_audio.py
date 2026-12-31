import sounddevice as sd
import numpy as np
import librosa
import joblib

SAMPLE_RATE = 16000
DURATION = 3

# Minimum volume required before ML classification
VOLUME_THRESHOLD = 0.003

# Minimum confidence required
CONFIDENCE_THRESHOLD = 0.65

model = joblib.load("audio_model.pkl")

classes = [
    "silence",
    "normal_voice",
    "loud_sound",
    "distress_sound"
]


def extract_features(audio):

    audio = audio.astype(np.float32)

    mfcc = librosa.feature.mfcc(
        y=audio,
        sr=SAMPLE_RATE,
        n_mfcc=40
    )

    mfcc_mean = np.mean(mfcc, axis=1)
    mfcc_std = np.std(mfcc, axis=1)

    centroid = librosa.feature.spectral_centroid(
        y=audio,
        sr=SAMPLE_RATE
    )

    centroid_mean = np.mean(centroid)

    bandwidth = librosa.feature.spectral_bandwidth(
        y=audio,
        sr=SAMPLE_RATE
    )

    bandwidth_mean = np.mean(bandwidth)

    zcr = librosa.feature.zero_crossing_rate(
        audio
    )

    zcr_mean = np.mean(zcr)

    features = np.concatenate([
        mfcc_mean,
        mfcc_std,
        [centroid_mean],
        [bandwidth_mean],
        [zcr_mean]
    ])

    return features.reshape(1, -1)


print("==============================")
print(" AIRA REAL-TIME AUDIO SYSTEM")
print("==============================")
print()
print("Speak or make a sound.")
print("Press Ctrl + C to stop.")
print()


try:

    while True:

        print("Listening...")

        audio = sd.rec(
            int(DURATION * SAMPLE_RATE),
            samplerate=SAMPLE_RATE,
            channels=1,
            dtype="float32"
        )

        sd.wait()

        audio = audio.flatten()

        # Calculate volume
        volume = np.sqrt(
            np.mean(audio ** 2)
        )

        print(
            f"Volume: {volume:.4f}"
        )

        # -----------------------------
        # SILENCE / BACKGROUND FILTER
        # -----------------------------

        if volume < VOLUME_THRESHOLD:

            print("SOUND: SILENCE")
            print()

            continue

        # -----------------------------
        # ML CLASSIFICATION
        # -----------------------------

        features = extract_features(audio)

        prediction = model.predict(
            features
        )[0]

        probabilities = model.predict_proba(
            features
        )[0]

        confidence = probabilities[prediction]

        label = classes[prediction]

        # -----------------------------
        # CONFIDENCE FILTER
        # -----------------------------

        if confidence < CONFIDENCE_THRESHOLD:

            label = "unknown_sound"

        print()
        print("------------------------------")
        print(
            f"SOUND: {label.upper()}"
        )
        print(
            f"CONFIDENCE: {confidence * 100:.1f}%"
        )
        print("------------------------------")
        print()


except KeyboardInterrupt:

    print()
    print("AIRA audio system stopped.")