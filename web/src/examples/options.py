from vivut import ViVut
# ---8<---
tts = ViVut(voice="duc-tri")  # [[giọng mặc định||default voice]]
tts.speak("Mời quý khách ra cửa số hai.", speed=0.9)
tts.speak("Câu này do Kim Thanh đọc.", voice="kim-thanh", pitch=-1)

for voice in tts.voices:
    print(voice.id, voice.name, voice.gender, voice.region)
