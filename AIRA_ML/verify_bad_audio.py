from pathlib import Path
import wave

DATASET_PATH = Path("AIRA_AUDIO_DATASET")

for folder_name in ["distress", "non_distress"]:
    folder = DATASET_PATH / folder_name

    for file in folder.glob("*.wav"):
        try:
            with wave.open(str(file), "rb") as audio:
                frames = audio.getnframes()
                rate = audio.getframerate()
                duration = frames / rate

                if duration > 1000:
                    print(f"\nBAD / MALFORMED:")
                    print(file)
                    print(f"Frames: {frames}")
                    print(f"Sample rate: {rate}")
                    print(f"Duration reported: {duration:.2f} seconds")

        except Exception as e:
            print(f"\nERROR:")
            print(file)
            print(e)