from pathlib import Path
import wave

DATASET_PATH = Path("AIRA_AUDIO_DATASET")

folders = ["distress", "non_distress"]

suspicious = []

for folder_name in folders:
    folder = DATASET_PATH / folder_name

    for file in folder.glob("*.wav"):
        try:
            with wave.open(str(file), "rb") as audio:
                frames = audio.getnframes()
                rate = audio.getframerate()
                duration = frames / rate

                # Normal short audio should not be anywhere near this long
                if duration > 30:
                    suspicious.append(
                        (file, duration, frames, rate)
                    )

        except Exception as e:
            print("ERROR:", file, e)

print("=" * 60)
print("SUSPICIOUS AUDIO FILES (>30 SECONDS)")
print("=" * 60)

print(f"\nNumber of suspicious files: {len(suspicious)}")

for file, duration, frames, rate in sorted(
    suspicious,
    key=lambda x: x[1],
    reverse=True
)[:30]:

    print(f"\nFile: {file}")
    print(f"Duration: {duration:.2f} seconds")
    print(f"Frames: {frames}")
    print(f"Sample rate: {rate}")