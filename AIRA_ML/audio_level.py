import sounddevice as sd
import numpy as np

SAMPLE_RATE = 16000
CHUNK_DURATION = 1

print("AIRA Audio Level Monitor")
print("Press Ctrl + C to stop.")
print()

try:
    while True:

        audio = sd.rec(
            int(SAMPLE_RATE * CHUNK_DURATION),
            samplerate=SAMPLE_RATE,
            channels=1,
            dtype="float32"
        )

        sd.wait()

        audio = audio.flatten()

        volume = np.sqrt(
            np.mean(audio ** 2)
        )

        if volume < 0.01:
            level = "SILENCE"

        elif volume < 0.03:
            level = "LOW SOUND"

        elif volume < 0.08:
            level = "NORMAL SOUND"

        else:
            level = "LOUD SOUND"

        print(
            f"Volume: {volume:.4f} | "
            f"Level: {level}"
        )

except KeyboardInterrupt:

    print()
    print("AIRA audio monitor stopped.")