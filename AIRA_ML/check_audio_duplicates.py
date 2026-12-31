import os
import hashlib
from collections import defaultdict

# ============================================================
# AIRA AUDIO DATASET DUPLICATE CHECKER
# ============================================================

DATASETS = {
    "ASVP_ESD": r"C:\Users\nasri\AIRA_ML\ASVP_ESD",
    "FSDD": r"C:\Users\nasri\AIRA_ML\FSDD",
    "DRONE_NOISE": r"C:\Users\nasri\AIRA_ML\DRONE_NOISE",
}

AUDIO_EXTENSIONS = {
    ".wav",
    ".mp3",
    ".flac",
    ".ogg",
    ".m4a"
}


def calculate_hash(filepath):
    """Calculate SHA-256 hash of a file."""

    sha256 = hashlib.sha256()

    try:
        with open(filepath, "rb") as file:

            while True:

                chunk = file.read(1024 * 1024)

                if not chunk:
                    break

                sha256.update(chunk)

        return sha256.hexdigest()

    except Exception as e:

        print(f"[ERROR] Could not read: {filepath}")
        print(f"        {e}")

        return None


print("=" * 60)
print("        AIRA AUDIO DUPLICATE CHECKER")
print("=" * 60)

all_hashes = defaultdict(list)

total_files = 0
errors = 0


# ============================================================
# SCAN DATASETS
# ============================================================

for dataset_name, dataset_path in DATASETS.items():

    print()
    print("-" * 60)
    print(f"Scanning: {dataset_name}")
    print("-" * 60)

    if not os.path.exists(dataset_path):

        print(f"[NOT FOUND] {dataset_path}")
        continue

    dataset_count = 0

    for root, dirs, files in os.walk(dataset_path):

        for filename in files:

            extension = os.path.splitext(filename)[1].lower()

            if extension not in AUDIO_EXTENSIONS:
                continue

            filepath = os.path.join(root, filename)

            file_hash = calculate_hash(filepath)

            if file_hash is None:

                errors += 1
                continue

            all_hashes[file_hash].append(
                (dataset_name, filepath)
            )

            dataset_count += 1
            total_files += 1

    print(f"Audio files found: {dataset_count}")


# ============================================================
# FIND DUPLICATES
# ============================================================

duplicate_groups = []

for file_hash, files in all_hashes.items():

    if len(files) > 1:

        duplicate_groups.append(
            (file_hash, files)
        )


print()
print("=" * 60)
print("              DUPLICATE REPORT")
print("=" * 60)

print()
print(f"Total audio files scanned : {total_files}")
print(f"Duplicate groups          : {len(duplicate_groups)}")


duplicate_file_count = sum(
    len(files) - 1
    for _, files in duplicate_groups
)

print(
    f"Extra duplicate files     : "
    f"{duplicate_file_count}"
)

print(f"Read errors               : {errors}")


# ============================================================
# DISPLAY DUPLICATES
# ============================================================

if duplicate_groups:

    print()
    print("=" * 60)
    print("DUPLICATES FOUND")
    print("=" * 60)

    for number, (file_hash, files) in enumerate(
        duplicate_groups,
        start=1
    ):

        print()
        print(f"DUPLICATE GROUP {number}")
        print(f"SHA256: {file_hash}")

        for dataset_name, filepath in files:

            print()
            print(f"Dataset : {dataset_name}")
            print(f"File    : {filepath}")

else:

    print()
    print("NO EXACT DUPLICATES FOUND.")


print()
print("=" * 60)
print("Duplicate scan completed.")
print("=" * 60)