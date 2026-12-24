from vivut import ViVut
# ---8<---
audio = ViVut().speak("Hẹn bạn 7h30 tối thứ Bảy ở hồ Gươm.")
for text, start, end in audio.words:
    print(f"{start:5.2f} {end:5.2f}  {text}")

audio.save("hen.wav")
audio.save("hen.srt")  # [[phụ đề cho tệp trên||subtitles for the file above]]
