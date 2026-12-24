MODEL, speaker = "claude-opus-5-6", __import__("fakes").speaker
# ---8<---
from anthropic import Anthropic
from vivut import ViVut

client, tts = Anthropic(), ViVut()

with client.messages.stream(
    model=MODEL,
    max_tokens=16000,
    messages=[{"role": "user", "content": "Vì sao bầu trời màu xanh?"}],
) as answer:
    for chunk in tts.stream(answer.text_stream):
        speaker.write(chunk)
