import os
import numpy as np
import librosa
import joblib


DATASET_PATH = "AIRA_AUDIO_DATASET"

CLASSES = [
    "non_distress",
    "distress"
]

X = []
y = []


def extract_features(file_path):

    audio, sr = librosa.load(
        file_path,
        sr=16000,
        mono=True
    )

    # MFCC features
    mfcc = librosa.feature.mfcc(
        y=audio,
        sr=sr,
        n_mfcc=40
    )

    mfcc_mean = np.mean(
        mfcc,
        axis=1
    )

    mfcc_std = np.std(
        mfcc,
        axis=1
    )

    # Spectral centroid
    centroid = librosa.feature.spectral_centroid(
        y=audio,
        sr=sr
    )

    centroid_mean = np.mean(
        centroid
    )

    # Spectral bandwidth
    bandwidth = librosa.feature.spectral_bandwidth(
        y=audio,
        sr=sr
    )

    bandwidth_mean = np.mean(
        bandwidth
    )

    # Zero crossing rate
    zcr = librosa.feature.zero_crossing_rate(
        audio
    )

    zcr_mean = np.mean(
        zcr
    )

    features = np.concatenate([
        mfcc_mean,
        mfcc_std,
        [centroid_mean],
        [bandwidth_mean],
        [zcr_mean]
    ])

    return features


print("AIRA audio feature extraction started.")
print()


for label, class_name in enumerate(CLASSES):

    folder = os.path.join(
        DATASET_PATH,
        class_name
    )

    print(
        f"Processing: {class_name}"
    )

    files = [
        f for f in os.listdir(folder)
        if f.lower().endswith(".wav")
    ]

    for filename in files:

        file_path = os.path.join(
            folder,
            filename
        )

        try:

            features = extract_features(
                file_path
            )

            X.append(features)
            y.append(label)

        except Exception as e:

            print(
                f"Error processing "
                f"{filename}: {e}"
            )


X = np.array(X)
y = np.array(y)


print()
print("Feature extraction complete.")
print(
    f"Samples: {X.shape[0]}"
)
print(
    f"Features per sample: {X.shape[1]}"
)

print()
print("Class distribution:")

for label, class_name in enumerate(CLASSES):

    count = np.sum(y == label)

    print(
        f"{class_name}: {count}"
    )


dataset = {
    "X": X,
    "y": y,
    "classes": CLASSES
}


joblib.dump(
    dataset,
    "audio_features.pkl"
)


print()
print(
    "Saved: audio_features.pkl"
)