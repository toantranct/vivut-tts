MODEL, speaker = "test", __import__("fakes").speaker
# ---8<---
from openai import OpenAI
from vivut import ViVut

client, tts = OpenAI(), ViVut()

answer = client.chat.completions.create(
    model=MODEL,
    messages=[{"role": "user", "content": "Vì sao bầu trời màu xanh?"}],
    stream=True,
)
for chunk in tts.stream(answer):
    speaker.write(chunk)
