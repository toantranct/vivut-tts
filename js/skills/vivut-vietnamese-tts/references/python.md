# ViVút in Python

Python 3.10 or later on Windows, macOS and Linux (x64 and ARM64). It does not run on Alpine Linux or on 32-bit systems. The model is inside the package.

| Install | What it adds |
|---|---|
| `vivut` | speech as arrays and WAV files |
| `vivut[audio]` | mp3, flac, ogg and opus files |
| `vivut[play]` | playing a stream while it is made |
| `vivut[server]` | `vivut serve`, see [server.md](server.md) |

## Files and subtitles

```python
from vivut import ViVut

tts = ViVut()
audio = tts.speak("Hẹn bạn 7h30 tối thứ Bảy ở hồ Gươm.", voice="duc-tri", speed=1.1)
audio.save("hen.wav")  # or .mp3, .flac, .ogg, .opus with vivut[audio]
audio.save("hen.srt")  # subtitles for it, or .vtt
for word in audio.words:
    print(word.text, word.start, word.end)  # seconds
```

`audio.samples` is a float32 array from -1 to 1, `audio.sample_rate` is 24000, `audio.duration` is in seconds. `audio.to_bytes("wav")` gives the bytes of a file, for example for an HTTP response. `audio.play()` plays it.

Arguments of `speak`, `stream` and `astream`: `voice`, `speed` (0.5 to 2), `pitch` (-10 to 10 semitones), `phrasing` (0 to 1: pauses in long sentences that the text does not show, 0 turns them off). `tts.voices` lists the voices.

## While an LLM is still writing

```python
import sounddevice  # pip install "vivut[play]"
from openai import OpenAI
from vivut import ViVut

client, tts = OpenAI(), ViVut()
answer = client.chat.completions.create(model=MODEL, messages=messages, stream=True)
with sounddevice.OutputStream(samplerate=tts.sample_rate, channels=1) as speaker:
    for chunk in tts.stream(answer):
        speaker.write(chunk)
```

`stream` knows the streams of OpenAI (chat completions and responses), Anthropic, Gemini and Ollama, and takes any iterable of strings. Leaving the loop also ends the request to the LLM. An error that the LLM reports inside its stream is raised after everything before it has been said.

With asyncio:

```python
import asyncio
from openai import AsyncOpenAI
from vivut import ViVut

client, tts = AsyncOpenAI(), ViVut()

async def reply(messages, send):
    answer = await client.chat.completions.create(model=MODEL, messages=messages, stream=True)
    async for chunk in tts.astream(answer):
        await send(chunk.tobytes())

asyncio.run(reply(messages, send))
```

## The text as it will be read

```python
from vivut import normalize

print(normalize("Giá 1,5tr/tháng, liên hệ trước 25/12."))
```

## Errors

An unknown voice or a number out of range is a `ValueError` whose text lists what is possible. A misspelt argument is a `TypeError`. Both come before any sound is made.
