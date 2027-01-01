from vivut import ViVut
tts = ViVut(edition="pro")
# ---8<---
text = "Ngày mai được nghỉ. Let's go to the beach!"
tts.speak(text, seed=7)                # [[cùng số này thì đọc y như cũ||the same number gives the same reading]]
tts.speak(text, pace=2, liveliness=1)  # [[đọc nhanh hơn, lên xuống nhiều hơn||reads faster, goes up and down more]]
tts.speak("[vui] " + text, strength=0.5)
