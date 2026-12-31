import pyttsx3

engine = pyttsx3.init()

engine.setProperty("rate", 150)
engine.setProperty("volume", 1.0)

print("AIRA voice system started.")

engine.say(
    "Hello. I am AIRA. "
    "I am here to assist you. "
    "Are you able to respond?"
)

engine.runAndWait()

print("AIRA voice test complete.")