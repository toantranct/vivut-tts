from openai import OpenAI

client = OpenAI(base_url="http://127.0.0.1:8040/v1", api_key="none")
speech = client.audio.speech.create(
    model="vivut-1.0", voice="mai-anh", input="Xin chào!")
speech.write_to_file("chao.mp3")
