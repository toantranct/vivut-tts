MODEL, speaker = "test", __import__("fakes").speaker
# ---8<---
from google import genai
from vivut import ViVut

client, tts = genai.Client(), ViVut()

answer = client.models.generate_content_stream(
    model=MODEL, contents="Vì sao bầu trời màu xanh?")
for chunk in tts.stream(answer):
    speaker.write(chunk)
