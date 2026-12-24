import os
os.environ.pop("GOOGLE_GEMINI_BASE_URL", None)
# ---8<---
from google import genai
from google.genai import types

client = genai.Client(
    api_key="none", http_options=types.HttpOptions(base_url="http://127.0.0.1:8040"))

answer = client.models.generate_content(
    model="vivut-1.0",
    contents="Xin chào!",
    config=types.GenerateContentConfig(
        response_modalities=["AUDIO"],
        speech_config=types.SpeechConfig(voice_config=types.VoiceConfig(
            prebuilt_voice_config=types.PrebuiltVoiceConfig(voice_name="mai-anh")))),
)
with open("chao.wav", "wb") as file:
    file.write(answer.candidates[0].content.parts[0].inline_data.data)
