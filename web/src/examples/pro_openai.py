from openai import OpenAI

client = OpenAI(base_url="http://127.0.0.1:8040/v1", api_key="none")
speech = client.audio.speech.create(
    model="vivut-pro-1.0", voice="gia-huy", input="Họp lúc 3h, see you there!",
    extra_body={"seed": 7})
speech.write_to_file("hop.mp3")
