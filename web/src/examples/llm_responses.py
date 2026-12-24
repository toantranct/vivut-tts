from openai import OpenAI
from vivut import ViVut
MODEL, speaker = "test", __import__("fakes").speaker
client, tts = OpenAI(), ViVut()
# ---8<---
answer = client.responses.create(
    model=MODEL, input="Vì sao bầu trời màu xanh?", stream=True)

for chunk in tts.stream(answer):
    speaker.write(chunk)
