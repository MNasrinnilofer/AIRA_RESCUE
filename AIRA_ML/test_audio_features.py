import librosa
import numpy as np

file_path = "AIRA_AUDIO_DATASET/distress/03-01-04-01-00-101-02-01-00-14-01.wav"

print("Loading audio...")

audio, sample_rate = librosa.load(
    file_path,
    sr=16000,
    mono=True
)

print("--------------------------------")
print("AUDIO TEST")
print("--------------------------------")
print(f"Sample rate: {sample_rate} Hz")
print(f"Audio samples: {len(audio)}")
print(f"Duration: {len(audio) / sample_rate:.2f} seconds")
print(f"Minimum amplitude: {np.min(audio):.4f}")
print(f"Maximum amplitude: {np.max(audio):.4f}")
print(f"Mean amplitude: {np.mean(audio):.4f}")
print("--------------------------------")

# Extract MFCC features
mfcc = librosa.feature.mfcc(
    y=audio,
    sr=sample_rate,
    n_mfcc=13
)

print(f"MFCC shape: {mfcc.shape}")
print("Audio feature extraction: SUCCESS")