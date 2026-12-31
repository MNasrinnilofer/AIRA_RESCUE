from pathlib import Path
from collections import Counter

# Change this ONLY if your ASVP-ESD folder is somewhere else
DATASET_PATH = Path("AIRA_AUDIO_DATASET")

wav_files = list(DATASET_PATH.rglob("*.wav"))

print(f"Total WAV files found: {len(wav_files)}")
print("\nFirst 20 filenames:\n")

for file in wav_files[:20]:
    print(file)

print("\n" + "=" * 60)
print("FILENAME STRUCTURE")
print("=" * 60)

for file in wav_files[:10]:
    print("\nFilename:", file.name)

    parts = file.stem.split("_")

    for i, part in enumerate(parts):
        print(f"Field {i + 1}: {part}")