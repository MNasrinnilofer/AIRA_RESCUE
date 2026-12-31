import speech_recognition as sr

recognizer = sr.Recognizer()

print("AIRA speech recognition test")
print("Speak after the message...")

with sr.Microphone() as source:

    recognizer.adjust_for_ambient_noise(
        source,
        duration=1
    )

    print("Listening...")

    audio = recognizer.listen(
        source,
        timeout=5,
        phrase_time_limit=5
    )

try:

    text = recognizer.recognize_google(
        audio
    )

    print()
    print("AIRA heard:")
    print(text)

except sr.UnknownValueError:

    print()
    print("AIRA could not understand the audio.")

except sr.RequestError as error:

    print()
    print(
        "Speech recognition service error:",
        error
    )