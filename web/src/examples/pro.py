from vivut import ViVut

tts = ViVut(edition="pro")
audio = tts.speak("Họp lúc 3h, see you there!", voice="gia-huy")
audio.save("hop.wav")
