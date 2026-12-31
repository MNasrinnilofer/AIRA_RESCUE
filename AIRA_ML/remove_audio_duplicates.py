import os
import hashlib

DATASETS = [
    r"C:\Users\nasri\AIRA_ML\ASVP_ESD",
    r"C:\Users\nasri\AIRA_ML\FSDD",
    r"C:\Users\nasri\AIRA_ML\DRONE_NOISE"
]

hashes = {}
duplicates = []

print("=" * 60)
print("        AIRA AUDIO DUPLICATE REMOVER")
print("=" * 60)

for dataset in DATASETS:
    print(f"\nScanning: {os.path.basename(dataset)}")

    for root, dirs, files in os.walk(dataset):
        for file in files:

            if not file.lower().endswith((".wav", ".mp3", ".flac", ".ogg")):
                continue

            path = os.path.join(root, file)

            try:
                sha256 = hashlib.sha256()

                with open(path, "rb") as f:
                    for block in iter(lambda: f.read(1024 * 1024), b""):
                        sha256.update(block)

                file_hash = sha256.hexdigest()

                if file_hash in hashes:
                    duplicates.append(path)
                else:
                    hashes[file_hash] = path

            except Exception as e:
                print("ERROR:", path)
                print(e)

print("\n" + "=" * 60)
print("DUPLICATES FOUND:", len(duplicates))
print("=" * 60)

if not duplicates:
    print("No duplicates found.")
    exit()

print("\nThe following files will be deleted:\n")

for path in duplicates[:30]:
    print(path)

if len(duplicates) > 30:
    print(f"\n...and {len(duplicates) - 30} more.")

print("\n" + "=" * 60)
answer = input("DELETE THESE DUPLICATE FILES? Type YES: ")

if answer != "YES":
    print("\nNothing deleted.")
    exit()

deleted = 0

for path in duplicates:
    try:
        os.remove(path)
        deleted += 1
    except Exception as e:
        print("Could not delete:", path)
        print(e)

print("\n" + "=" * 60)
print("        CLEANUP COMPLETE")
print("=" * 60)
print("Files deleted :", deleted)
print("Files kept    :", len(hashes))
print("Total unique  :", len(hashes))