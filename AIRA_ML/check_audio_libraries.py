libraries = [
    "numpy",
    "scipy",
    "sklearn",
    "librosa",
    "soundfile"
]

print("Checking installed libraries...\n")

for library in libraries:
    try:
        module = __import__(library)
        version = getattr(module, "__version__", "version unknown")
        print(f"[OK]      {library} - {version}")
    except ImportError:
        print(f"[MISSING] {library}")

print("\nCheck complete.")