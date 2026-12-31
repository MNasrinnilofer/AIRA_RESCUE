from pathlib import Path
from collections import Counter

DATASET_PATH = Path("AIRA_AUDIO_DATASET")

print("Audio dataset folders:\n")

for folder in sorted(DATASET_PATH.iterdir()):
    if folder.is_dir():
        wav_count = len(list(folder.rglob("*.wav")))
        print(f"{folder.name}: {wav_count} WAV files")

print("\nTotal WAV files:")

total = len(list(DATASET_PATH.rglob("*.wav")))
print(total)