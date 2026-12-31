import numpy as np

X = np.load("X_audio.npy")
y = np.load("y_audio.npy")

print("X shape:", X.shape)
print("y shape:", y.shape)

print("\nClass distribution:")
unique, counts = np.unique(y, return_counts=True)

for label, count in zip(unique, counts):
    print(f"Class {label}: {count}")

print("\nChecking sample count...")

if len(X) != len(y):
    print("MISMATCH FOUND")
    print(f"X has {len(X)} samples")
    print(f"y has {len(y)} labels")
else:
    print("Dataset is aligned.")