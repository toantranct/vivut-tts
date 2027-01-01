"""How programs use the package, for the type checker: pyright. It is not run."""
from __future__ import annotations

import numpy as np

from vivut import Audio, ViVut, Voice, normalize


def play(samples: np.ndarray) -> None: ...


def threads(tts: ViVut) -> None:
    audio: Audio = tts.speak("Xin chào!", voice="mai-anh", speed=1, pitch=-2.5, phrasing=None)
    seconds: float = audio.duration
    data: bytes = audio.to_bytes("mp3")
    path: str = str(audio.save("chao.wav"))
    voice: Voice = tts.voices[0]
    chunks = tts.stream(["Xin ", "chào!"], voice=voice)
    for chunk in chunks:
        play(chunk)
    chunks.close()
    text: str = normalize("5kg")
    play(audio.samples[: audio.sample_rate])
    print(seconds, data, path, text)


async def tasks(tts: ViVut) -> None:
    async def words():
        yield "Xin chào!"

    async for chunk in tts.astream(words(), mood="vui", strength=0.5, breaths=True):
        play(chunk)
    await tts.astream("Xin chào!").aclose()


def pro(folder: str) -> None:
    tts = ViVut("bao-trang", edition="pro", model=folder, threads=2)
    edition: str = tts.edition
    chunks = tts.stream("See you at 5 pm nhé!", pace=1, liveliness=-0.5, seed=7)
    play(next(chunks))
    live = tts.live(voice="gia-huy", mood="vui", seed=None)
    print(edition, live.made, normalize("I need 2 tickets", edition="pro"))


def assistant(tts: ViVut) -> None:
    live = tts.live(voice="adam")
    for chunk in live.feed("Xin chào!"):
        play(chunk)
    print(live.heard(live.made))
