MODEL, speaker = "test", __import__("fakes").speaker
# ---8<---
from openai import OpenAI
from vivut import ViVut

# [[địa chỉ của Ollama||address of Ollama]]
client = OpenAI(base_url="http://127.0.0.1:11434/v1", api_key="none")
tts = ViVut()

answer = client.chat.completions.create(
    model=MODEL,
    messages=[{"role": "user", "content": "Vì sao bầu trời màu xanh?"}],
    stream=True,
)
for chunk in tts.stream(answer):
    speaker.write(chunk)
