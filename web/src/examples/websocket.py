import asyncio
import json
from websockets.asyncio.client import connect

heard = []
class speaker:
    write = staticmethod(lambda data: heard.append(len(data) / 48000))

async def answer_of_a_model():
    for piece in ["Vì ánh sáng xanh ", "bị tán xạ nhiều hơn ", "các màu khác."]:
        yield piece
# ---8<---
async def speak(answer):
    async with connect("ws://127.0.0.1:8040/v1/stream?voice=mai-anh") as socket:
        async def write():
            async for piece in answer:
                await socket.send(json.dumps({"type": "text", "text": piece}))
            await socket.send(json.dumps({"type": "end"}))

        writing = asyncio.create_task(write())
        async for message in socket:
            if isinstance(message, bytes):
                speaker.write(message)  # [[16 bit, 24 kHz||16 bits, 24 kHz]]
            elif json.loads(message)["type"] == "end":
                break
        await writing
# ---8<--- end
asyncio.run(speak(answer_of_a_model()))
print(f"HEARD {sum(heard):.2f} s")
