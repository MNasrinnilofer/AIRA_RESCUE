import sounddevice as sd
import soundfile as sf
import os
import time

SAMPLE_RATE = 16000
DURATION = 3
SAMPLES_PER_CLASS = 100

classes = [
    "loud_sound",
    "distress_sound"
]


def record_sample(class_name, sample_number):

    folder = os.path.join(
        "audio_data",
        class_name
    )

    os.makedirs(
        folder,
        exist_ok=True
    )

    filename = os.path.join(
        folder,
        f"{class_name}_{sample_number}.wav"
    )

    print()
    print("--------------------------------")
    print(f"Class: {class_name}")
    print(f"Sample: {sample_number}/{SAMPLES_PER_CLASS}")
    print("--------------------------------")

    print("Get ready...")

    time.sleep(2)

    print("RECORDING!")

    audio = sd.rec(
        int(DURATION * SAMPLE_RATE),
        samplerate=SAMPLE_RATE,
        channels=1,
        dtype="float32"
    )

    sd.wait()

    sf.write(
        filename,
        audio,
        SAMPLE_RATE
    )

    print("Saved:", filename)

    time.sleep(1)


print()
print("===================================")
print("      AIRA AUDIO DATA COLLECTOR")
print("===================================")
print()

print(
    f"This will record "
    f"{SAMPLES_PER_CLASS} samples "
    f"for each class."
)

print()

input(
    "Press ENTER to start..."
)


for class_name in classes:

    print()
    print("===================================")
    print(f"NEXT CLASS: {class_name}")
    print("===================================")

    if class_name == "silence":

        print(
            "Stay completely quiet "
            "during each recording."
        )

    elif class_name == "normal_voice":

        print(
            "Speak normally during "
            "each recording."
        )

    elif class_name == "loud_sound":

        print(
            "Make a safe loud sound "
            "such as a clap."
        )

    elif class_name == "distress_sound":

        print(
            "Make a simulated distress "
            "vocalization or call for help."
        )

    input(
        "Press ENTER when you are ready..."
    )

    for sample_number in range(
        1,
        SAMPLES_PER_CLASS + 1
    ):

        record_sample(
            class_name,
            sample_number
        )


print()
print("===================================")
print("      DATA COLLECTION COMPLETE")
print("===================================")
print()

print(
    "Your audio dataset is now ready."
)