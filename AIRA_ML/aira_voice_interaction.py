import pyttsx3
import speech_recognition as sr


# -------------------------
# AIRA SPEAKER
# -------------------------

engine = pyttsx3.init()

engine.setProperty("rate", 150)
engine.setProperty("volume", 1.0)


def speak(text):

    print("AIRA:", text)

    engine.say(text)
    engine.runAndWait()


# -------------------------
# AIRA LISTENER
# -------------------------

recognizer = sr.Recognizer()


def listen():

    with sr.Microphone() as source:

        print()
        print("AIRA is listening...")

        recognizer.adjust_for_ambient_noise(
            source,
            duration=0.5
        )

        try:

            audio = recognizer.listen(
                source,
                timeout=5,
                phrase_time_limit=5
            )

        except sr.WaitTimeoutError:

            print("No response detected.")

            return ""

    try:

        text = recognizer.recognize_google(
            audio
        )

        print(
            "Survivor:",
            text
        )

        return text.lower()

    except sr.UnknownValueError:

        print(
            "AIRA could not understand."
        )

        return ""

    except sr.RequestError:

        print(
            "Speech recognition service unavailable."
        )

        return ""


# -------------------------
# STANDALONE TEST
# -------------------------

if __name__ == "__main__":

    print("==============================")
    print("      AIRA VOICE SYSTEM")
    print("==============================")

    speak(
        "Hello. I am AIRA. "
        "I am here to assist you."
    )

    speak(
        "Are you able to respond?"
    )

    response = listen()


    # -------------------------
    # RESPONSE ANALYSIS
    # -------------------------

    positive_words = [
        "yes",
        "yeah",
        "yep",
        "i can",
        "okay",
        "fine",
        "good"
    ]

    negative_words = [
        "no",
        "can't",
        "cannot",
        "help",
        "hurt",
        "injured"
    ]


    if any(
        word in response
        for word in positive_words
    ):

        speak(
            "Thank you. "
            "Please remain calm."
        )

        status = "RESPONSIVE"


    elif any(
        word in response
        for word in negative_words
    ):

        speak(
            "I understand. "
            "Please remain calm. "
            "Help is being coordinated."
        )

        status = "NEEDS_ASSISTANCE"


    else:

        speak(
            "I could not clearly understand "
            "your response. Please try again."
        )

        status = "UNKNOWN"


    print()
    print("==============================")
    print("AIRA STATUS:", status)
    print("==============================")