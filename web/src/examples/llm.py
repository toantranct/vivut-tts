from openai import OpenAI
from vivut import ViVut
MODEL, messages, speaker = "test", [{"role": "user", "content": "Vì sao trời xanh?"}], __import__("fakes").speaker
client, tts = OpenAI(), ViVut()
# ---8<---
answer = client.chat.completions.create(
    model=MODEL, messages=messages, stream=True)

for chunk in tts.stream(answer, voice="kim-thanh"):
    speaker.write(chunk)  # numpy float32, 24 kHz
