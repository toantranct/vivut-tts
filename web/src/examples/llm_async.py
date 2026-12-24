import asyncio
MODEL, speaker = "test", __import__("fakes").speaker
# ---8<---
from openai import AsyncOpenAI
from vivut import ViVut

client, tts = AsyncOpenAI(), ViVut()

async def reply(question):
    answer = await client.chat.completions.create(
        model=MODEL, messages=[{"role": "user", "content": question}], stream=True)
    async for chunk in tts.astream(answer):
        speaker.write(chunk)
# ---8<--- end
asyncio.run(reply("Vì sao bầu trời màu xanh?"))
