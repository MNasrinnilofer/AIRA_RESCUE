from pathlib import Path
import shutil
import wave

DATASET_PATH = Path("AIRA_AUDIO_DATASET")
BAD_PATH = DATASET_PATH / "bad_files"

moved = 0

for folder_name in ["distress", "non_distress"]:
    source_folder = DATASET_PATH / folder_name
    destination_folder = BAD_PATH / folder_name

    destination_folder.mkdir(parents=True, exist_ok=True)

    for file in source_folder.glob("*.wav"):
        try:
            with wave.open(str(file), "rb") as audio:
                frames = audio.getnframes()
                rate = audio.getframerate()

                duration = frames / rate

                # Only quarantine the clearly malformed files
                if duration > 1000:
                    destination = destination_folder / file.name

                    shutil.move(str(file), str(destination))

                    print(f"Moved: {file.name}")
                    moved += 1

        except Exception as e:
            print(f"Could not check: {file}")
            print(e)

print("\n--------------------------------")
print(f"Total malformed files moved: {moved}")
print("--------------------------------")