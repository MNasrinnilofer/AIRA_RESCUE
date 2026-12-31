import os
import numpy as np
import librosa

DATASET_PATH = r"C:\Users\nasri\AIRA_ML\AIRA_AUDIO_DATASET"

SAMPLE_RATE = 16000
DURATION = 3
N_MFCC = 40


def extract_mfcc(file_path):
    try:
        audio, sr = librosa.load(
            file_path,
            sr=SAMPLE_RATE,
            duration=DURATION
        )

        target_length = SAMPLE_RATE * DURATION

        if len(audio) < target_length:
            audio = np.pad(
                audio,
                (0, target_length - len(audio))
            )
        else:
            audio = audio[:target_length]

        mfcc = librosa.feature.mfcc(
            y=audio,
            sr=sr,
            n_mfcc=N_MFCC
        )

        return mfcc

    except Exception as e:
        print("Error:", file_path)
        print(e)
        return None


X = []
y = []

classes = {
    "non_distress": 0,
    "distress": 1
}

for class_name, label in classes.items():

    folder = os.path.join(DATASET_PATH, class_name)

    print("\nProcessing:", class_name)

    files = [
        f for f in os.listdir(folder)
        if f.lower().endswith(".wav")
    ]

    for i, filename in enumerate(files):

        file_path = os.path.join(folder, filename)

        mfcc = extract_mfcc(file_path)

        if mfcc is not None:
            X.append(mfcc)
            y.append(label)

        if (i + 1) % 500 == 0:
            print(f"Processed {i + 1}/{len(files)}")

X = np.array(X)
y = np.array(y)

print("\nFeature extraction completed.")
print("X shape:", X.shape)
print("y shape:", y.shape)

np.save("X_audio.npy", X)
np.save("y_audio.npy", y)

print("\nSaved:")
print("X_audio.npy")
print("y_audio.npy")