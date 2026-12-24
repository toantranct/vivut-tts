from vivut import ViVut
speaker = __import__("fakes").speaker
tts = ViVut()
# ---8<---
def words():
    yield "Nguồn nào trả về "
    yield "từng phần văn bản "
    yield "cũng dùng được."

for chunk in tts.stream(words()):
    speaker.write(chunk)
