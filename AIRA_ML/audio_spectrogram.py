import sounddevice as sd
import numpy as np
import librosa
import librosa.display
import matplotlib.pyplot as plt

SAMPLE_RATE = 16000
DURATION = 5

print("AIRA Audio Spectrogram Test")
print("Make a sound for 5 seconds...")

audio = sd.rec(
    int(DURATION * SAMPLE_RATE),
    samplerate=SAMPLE_RATE,
    channels=1,
    dtype="float32"
)

sd.wait()

audio = audio.flatten()

print("Recording complete.")
print("Generating spectrogram...")

# Convert audio into a spectrogram
spectrogram = librosa.feature.melspectrogram(
    y=audio,
    sr=SAMPLE_RATE,
    n_mels=128
)

# Convert power to decibels
spectrogram_db = librosa.power_to_db(
    spectrogram,
    ref=np.max
)

# Display spectrogram
plt.figure(figsize=(10, 5))

librosa.display.specshow(
    spectrogram_db,
    sr=SAMPLE_RATE,
    x_axis="time",
    y_axis="mel"
)

plt.colorbar(
    format="%+2.0f dB"
)

plt.title(
    "AIRA Audio Spectrogram"
)

plt.tight_layout()

plt.show()