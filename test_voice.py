
import pyttsx3
import time

print("Voice test starting...")

engine = pyttsx3.init("sapi5")
engine.setProperty("rate", 150)
engine.setProperty("volume", 1.0)

voices = engine.getProperty("voices")
print("Available voices:", len(voices))

for i, voice in enumerate(voices):
    print(i, voice.name)

engine.say("Hello! This is a speaker test.")
engine.say("Samne kursi hai. Samne car hai. Savdhan!")
engine.runAndWait()

print("Voice test completed.")
