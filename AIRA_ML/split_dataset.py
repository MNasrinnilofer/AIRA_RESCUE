import os
import shutil
import random

random.seed(42)

SOURCE = r"C:\Users\nasri\AIRA_ML\AIRA_AUDIO_DATASET"
OUTPUT = r"C:\Users\nasri\AIRA_ML\AIRA_SPLIT_DATASET"

CLASSES = ["distress", "non_distress"]

for split in ["train", "val", "test"]:
    for cls in CLASSES:
        os.makedirs(
            os.path.join(OUTPUT, split, cls),
            exist_ok=True
        )

for cls in CLASSES:

    source_folder = os.path.join(SOURCE, cls)

    files = [
        f for f in os.listdir(source_folder)
        if f.lower().endswith(".wav")
    ]

    random.shuffle(files)

    total = len(files)

    train_end = int(total * 0.70)
    val_end = int(total * 0.85)

    train_files = files[:train_end]
    val_files = files[train_end:val_end]
    test_files = files[val_end:]

    datasets = {
        "train": train_files,
        "val": val_files,
        "test": test_files
    }

    for split, split_files in datasets.items():

        destination = os.path.join(
            OUTPUT,
            split,
            cls
        )

        for filename in split_files:

            source = os.path.join(
                source_folder,
                filename
            )

            target = os.path.join(
                destination,
                filename
            )

            shutil.copy2(source, target)

        print(
            cls,
            "->",
            split,
            ":",
            len(split_files)
        )

print()
print("===== SPLIT COMPLETE =====")