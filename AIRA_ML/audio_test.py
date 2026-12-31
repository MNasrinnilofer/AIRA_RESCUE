import sounddevice as sd
import numpy as np

SAMPLE_RATE = 16000
DURATION = 5

print("AIRA microphone test started.")
print("Speak or make a sound for 5 seconds...")

audio = sd.rec(
    int(DURATION * SAMPLE_RATE),
    samplerate=SAMPLE_RATE,
    channels=1,
    dtype="float32"
)

sd.wait()

audio = audio.flatten()

volume = np.sqrt(
    np.mean(audio ** 2)
)

print()
print(f"Audio recorded successfully.")
print(f"Average volume: {volume:.4f}")