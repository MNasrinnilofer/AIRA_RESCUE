import pyttsx3

engine = pyttsx3.init()

engine.setProperty("rate", 150)
engine.setProperty("volume", 1.0)


def speak(text):
    print("AIRA:", text)
    engine.say(text)
    engine.runAndWait()


def ask_question(question):
    speak(question)

    answer = input("Survivor: ")

    return answer


print("================================")
print("       AIRA INTERACTION")
print("================================")

speak(
    "Hello. I am AIRA. "
    "I am here to assist you."
)

answer = ask_question(
    "Are you able to respond?"
)

print()
print("Response received:", answer)

if answer.strip().lower() in [
    "yes",
    "yeah",
    "yep",
    "i can",
    "i am okay",
    "okay"
]:

    speak(
        "Thank you. Please remain calm."
    )

else:

    speak(
        "I understand. Please remain calm. "
        "Help is being coordinated."
    )

print()
print("AIRA interaction complete.")