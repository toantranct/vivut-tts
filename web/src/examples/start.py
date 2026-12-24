from vivut import ViVut

tts = ViVut()
audio = tts.speak("Xin chào! Hôm nay bạn thế nào?")
audio.save("chao.wav")
