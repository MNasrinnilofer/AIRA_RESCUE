from pathlib import Path
import wave

DATASET_PATH = Path("AIRA_AUDIO_DATASET")

total = 0
distress = 0
non_distress = 0
bad = 0

for folder_name in ["distress", "non_distress"]:
    folder = DATASET_PATH / folder_name

    for file in folder.glob("*.wav"):
        try:
            with wave.open(str(file), "rb") as audio:
                frames = audio.getnframes()
                rate = audio.getframerate()
                duration = frames / rate

                # Ignore malformed files
                if duration > 1000:
                    bad += 1
                    continue

                total += 1

                if folder_name == "distress":
                    distress += 1
                else:
                    non_distress += 1

        except Exception:
            bad += 1

print("--------------------------------")
print("CLEAN AUDIO DATASET")
print("--------------------------------")
print(f"Distress files:     {distress}")
print(f"Non-distress files: {non_distress}")
print(f"Usable total:       {total}")
print(f"Ignored bad files:  {bad}")
print("--------------------------------")