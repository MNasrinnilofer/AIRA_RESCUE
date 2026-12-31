from pathlib import Path
import shutil

DATASET_PATH = Path("AIRA_AUDIO_DATASET")
BAD_PATH = DATASET_PATH / "bad_files"

bad_files = [
    ("distress", "03-01-04-01-01-65-02-02-02.wav"),
    ("distress", "03-02-11-01-01-65-02-02-02.wav"),

    ("non_distress", "03-01-08-01-02-65-02-02-02.wav"),
    ("non_distress", "03-01-08-01-04-65-02-02-02.wav"),
    ("non_distress", "03-01-09-02-01-65-02-02-04.wav"),
    ("non_distress", "03-01-09-02-02-65-02-02-04.wav"),
    ("non_distress", "03-01-12-01-01-65-02-02-02.wav"),
    ("non_distress", "03-02-02-01-01-65-02-02-02.wav"),
    ("non_distress", "03-02-03-02-01-65-02-02-02.wav"),
    ("non_distress", "03-02-08-01-69-64-02-01-00-18.wav"),
    ("non_distress", "03-02-08-01-71-64-02-02-02-18.wav"),
    ("non_distress", "03-02-08-01-72-64-02-02-02-18.wav"),
    ("non_distress", "03-02-08-01-73-64-02-02-02-18.wav"),
    ("non_distress", "03-02-08-01-74-64-02-02-02-18.wav"),
    ("non_distress", "03-02-08-01-75-64-02-02-02-18.wav"),
    ("non_distress", "03-02-08-01-76-64-02-02-02-18.wav"),
    ("non_distress", "03-02-08-01-80-64-02-01-00-18.wav"),
    ("non_distress", "03-02-08-01-86-64-02-01-00-18.wav"),
    ("non_distress", "03-02-10-01-20-64-02-02-02-10.wav"),
]

copied = 0

for folder, filename in bad_files:

    source = DATASET_PATH / folder / filename
    destination_folder = BAD_PATH / folder
    destination_folder.mkdir(parents=True, exist_ok=True)

    destination = destination_folder / filename

    try:
        shutil.copy2(source, destination)
        print(f"Copied: {filename}")
        copied += 1

    except Exception as e:
        print(f"FAILED: {filename}")
        print(e)

print("\n--------------------------------")
print(f"Total malformed files copied: {copied}")
print("--------------------------------")