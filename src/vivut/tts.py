"""The voice: text in, sound out."""
from __future__ import annotations

import threading
import time
from collections.abc import AsyncGenerator, AsyncIterable, Awaitable, Callable, Generator, Iterable
from pathlib import Path
from typing import TYPE_CHECKING, Any

from . import pieces
from .audio import Audio
from .editions import NAMES, find_model
from .engine import files
from .voices import Voice, find_mood, find_voice, pro_voices, read_voices

if TYPE_CHECKING:  # what is large is loaded when a voice is made, not with "import vivut"
    import numpy as np

    from .engine.live import LiveSpeech
    from .engine.style import VoiceFiles


class ViVut:
    """Vietnamese speech, made on this computer.

        tts = ViVut()
        tts.speak("Xin chào!").save("chao.wav")
        for chunk in tts.stream(answer_of_a_language_model):
            play(chunk)

    One object is enough for a whole program: threads and tasks can all use it at the same time.

    These words mean the same wherever they are taken:

    * ``voice``: who speaks, one of ``tts.voices`` or its name, such as "mai-anh".
    * ``speed``: from 0.5 to 2.
    * ``pitch``: higher or lower, in semitones, from -10 to 10.
    * ``phrasing``: pauses in long sentences that the text does not show. None is what suits the voice, 0 turns
      them off, 1 is as many as the voice would make.
    * ``breaths``: whether the voice breathes in some of its pauses.
    * ``mood`` and its ``strength`` (0 is neutral, 1.5 exaggerated): an experiment, not everybody hears what is
      meant. ``tts.voice.moods`` has their names.

    Tags in the text: [cười], [thở dài], [hắng giọng] are sounds of the voice, [nghỉ 2s] is a pause. The name of
    a mood, such as [vui], sets it until the next one or the end of the paragraph.

    ``ViVut(edition="pro")`` is ViVút Pro: larger, livelier, and it reads Vietnamese and English in one text. Its model,
    15 MB, is fetched when it is first asked for. It has voices of its own, and it reads a text in another way every
    time. For this edition there are also:

    * ``seed``: a whole number; the same one gives the same reading on this computer. None is another one every time.
    * ``pace``: how fast it reads by its own choice, from -3 to 3, where 0 is what is usual for the voice. ``speed`` only
      stretches what was read.
    * ``liveliness``: how much its voice goes up and down, from -3 to 3.
    """

    def __init__(self, voice: str | Voice | None = None, *, edition: str | None = None, model: str | Path | None = None,
                 threads: int | None = None):
        """``voice`` is for all that is said without one. ``edition``: "light", which is in the package, or "pro".
        ``model`` is the folder of another model, or of ViVút Pro on a computer without a network. ``threads``:
        1 by default; more of them read a long text a little faster, for much more work. There are never more than the
        cores that the program may use, also in a container."""
        self._arguments = {"model": model, "threads": threads, **({"edition": edition} if edition else {})}
        if edition == "pro" and voice and model is None:
            find_voice(pro_voices(), voice)  # a mistake is told before anything is fetched
        self._edition, folder = find_model(edition, model or None)
        self._voices = pro_voices(folder) if self._edition == "pro" else read_voices(folder)
        self._voice = find_voice(self._voices, voice) if voice else self._voices[0]
        text = _load_text(self._edition)
        from .text.split import hold_vocab

        vocab = files.get_vocab_path(folder)
        hold_vocab(vocab)
        self._engine: Any  # an OnnxBackend, or the ReaderBackend of ViVút Pro
        self._files: dict[Path, VoiceFiles] = {}
        if self._edition == "pro":
            from .engine.reader import ReaderBackend

            self._engine = ReaderBackend(folder, threads)
            text.join()
            self._engine.warm_up()
        else:
            from .engine.onnx import OnnxBackend

            self._engine = OnnxBackend(files.get_onnx_model_path("fp32", folder), vocab, num_threads=threads)
            text.join()
            self._engine.warm_up()
            self._read(self._voice)

    def __repr__(self) -> str:
        return f"ViVut(voice={self._voice.id!r}{', edition=' + repr(self._edition) if self._edition != 'light' else ''})"

    def __reduce__(self) -> tuple[Any, ...]:
        """Another process makes one of its own."""
        from functools import partial

        return partial(ViVut, **self._arguments), (self._voice.id,)

    @property
    def voice(self) -> Voice:
        """Who speaks when nobody else is asked for."""
        return self._voice

    @property
    def voices(self) -> list[Voice]:
        """All who can speak."""
        return list(self._voices)

    @property
    def edition(self) -> str:
        """"light" or "pro"."""
        return self._edition

    @property
    def sample_rate(self) -> int:
        """Samples per second of all sound: 24000."""
        return self._engine.sample_rate

    def speak(
        self, text: str | Iterable[Any], *, voice: str | Voice | None = None, speed: float = 1.0, pitch: float = 0.0,
        phrasing: float | None = None, breaths: bool = False, mood: str | None = None, strength: float = 1.0,
        pace: float = 0.0, liveliness: float = 0.0, seed: int | None = None,
    ) -> Audio:
        """The whole text as one sound."""
        how = self._how(voice, speed, pitch, phrasing, breaths, mood, strength, pace, liveliness, seed)
        text = _source(text)
        from .engine.base import EXACT_WHOLE, wants_style
        from .engine.words import find_words
        from .text.split import read_pieces

        engine, rate, pro = self._engine, self.sample_rate, self._edition == "pro"
        if pro or not isinstance(text, str) or wants_style(text, how["voice"], how["style"]):
            tagged = not isinstance(text, str) or wants_style(text, how["voice"], how["style"])
            live = self._live(how, markdown=not isinstance(text, str), **({"whole": True, "tagged": tagged} if pro else {}))
            chunks = list(live.finish(pieces.read_all(text))) or [engine._nothing()]
            return Audio(_join(chunks), rate, lambda: live.words)
        said: list[tuple[int, int]] = []
        chunks = engine._run_vi_text(text, how["voice_path"].vector, how["speed"], EXACT_WHOLE, how["voice"], phrasing, how["pitch"], said)
        samples = _join(chunks)
        return Audio(samples, rate, lambda: find_words((p[:2] for p in read_pieces(text)), said, engine))

    def stream(
        self, text: str | Iterable[Any], *, voice: str | Voice | None = None, speed: float = 1.0, pitch: float = 0.0,
        phrasing: float | None = None, breaths: bool = False, mood: str | None = None, strength: float = 1.0,
        pace: float = 0.0, liveliness: float = 0.0, seed: int | None = None,
    ) -> Generator[np.ndarray, None, None]:
        """The sound piece by piece, float32 at 24 kHz, the first after some milliseconds.

        ``text`` may still be in the making: the stream of a language model as its client gives it, or any
        iterable of strings. Markdown in it is not read aloud. Every word is spoken as soon as nothing that
        follows can change its sound; when the text is late, the voice makes a pause where a person would. If the
        source fails, what has come is spoken before its error is raised. In a paragraph of more than 500 characters a
        pause between two sentences may be shorter than in ``speak``.
        """
        how = self._how(voice, speed, pitch, phrasing, breaths, mood, strength, pace, liveliness, seed)
        text = _source(text)
        if isinstance(text, str):
            return self._engine.stream(text, **how)
        return self._follow(self._live(how), lambda: pieces.Reader(text))

    def astream(
        self, text: str | Iterable[Any] | AsyncIterable[Any] | Awaitable[Any], *, voice: str | Voice | None = None,
        speed: float = 1.0, pitch: float = 0.0, phrasing: float | None = None, breaths: bool = False,
        mood: str | None = None, strength: float = 1.0, pace: float = 0.0, liveliness: float = 0.0, seed: int | None = None,
    ) -> AsyncGenerator[np.ndarray, None]:
        """``stream`` for asyncio: ``async for chunk in tts.astream(...)``. The text may be asynchronous, too."""
        how = self._how(voice, speed, pitch, phrasing, breaths, mood, strength, pace, liveliness, seed)
        text = _source(text, with_async=True)
        return self._astream(text, how)

    def live(
        self, *, voice: str | Voice | None = None, speed: float = 1.0, pitch: float = 0.0, phrasing: float | None = None,
        breaths: bool = False, mood: str | None = None, strength: float = 1.0, pace: float = 0.0, liveliness: float = 0.0,
        seed: int | None = None, **more: Any,
    ) -> LiveSpeech:
        """What is behind ``stream``, for those who build an assistant: they give it the text themselves
        (``feed``, ``finish``, ``pause``, ``follow``) and can ask what has been said by now (``heard``).
        """
        return self._live(self._how(voice, speed, pitch, phrasing, breaths, mood, strength, pace, liveliness, seed), **more)

    # Behind them

    def _read(self, voice: Voice) -> VoiceFiles:
        """The files of a voice, read once."""
        if voice._file not in self._files:
            from .engine.style import VoiceFiles

            self._files[voice._file] = VoiceFiles.read(voice._file, self._engine.voice_dim)
        return self._files[voice._file]

    def _how(
        self, voice: str | Voice | None, speed: float, pitch: float, phrasing: float | None, breaths: bool, mood: str | None,
        strength: float, pace: float, liveliness: float, seed: int | None,
    ) -> dict[str, Any]:
        """The arguments for the engine, or a ValueError that says what is possible."""
        from .engine.style import Style

        who, name = find_voice(self._voices, voice) if voice else self._voice, NAMES["pro"]
        strength = _number("strength", strength, 0, 1.5)
        speed, pitch = _number("speed", speed, 0.5, 2), _number("pitch", pitch, -10, 10)
        phrasing = None if phrasing is None else _number("phrasing", phrasing, 0, 1, " or None")
        pace, liveliness = _number("pace", pace, -3, 3), _number("liveliness", liveliness, -3, 3)
        if seed is not None and (not hasattr(seed, "__index__") or seed < 0):
            raise ValueError(f"seed must be a whole number, 0 or more, or None, not {seed!r}.")
        wanted = Style(find_mood(who, mood), strength, breaths=bool(breaths))
        style = None if wanted == Style() else wanted
        if self._edition == "pro":
            return {"voice": who._file.stem, "speed": speed, "pitch": pitch, "phrasing": phrasing, "pace": pace,
                    "liveliness": liveliness, "seed": None if seed is None else int(seed), "style": style}
        for option, value in (("pace", pace), ("liveliness", liveliness)):
            if value:
                raise ValueError(f'Only {name} has a {option}: ViVut(edition="pro"). The light edition has speed.')
        for name, wanted in (("speed", speed != 1), ("pitch", pitch != 0)):
            if wanted and name not in self._engine.controls:
                raise ValueError(f"This model cannot change its {name}: {self._engine.model_path}")
        return {"voice": who._file.stem, "voice_path": self._read(who), "speed": speed, "pitch": pitch, "phrasing": phrasing,
                "style": style}

    def _live(self, how: dict[str, Any], **more: Any) -> LiveSpeech:
        if self._edition == "pro":
            from .engine.live_reader import LiveReader

            return LiveReader(self._engine, **how, **more)
        from .engine.live import LiveSpeech

        return LiveSpeech(self._engine, **how, **more)

    def _follow(self, live: LiveSpeech, read: Callable[[], Any]) -> Generator[np.ndarray, None, None]:
        """The sound of a text that somebody else brings. Only now is it asked for: a stream that nobody listens
        to costs nothing."""
        reader, end = read(), 0.0

        def played() -> int:  # as if every chunk was heard as soon as the one before it had ended
            return live.made - int(max(end - time.monotonic(), 0.0) * self.sample_rate)

        try:
            for chunk in live.follow(reader, played):
                end = max(end, time.monotonic()) + len(chunk) / self.sample_rate
                yield chunk
            if reader.error:
                raise reader.error
        finally:
            reader.stop()

    async def _astream(self, text: Any, how: dict[str, Any]) -> AsyncGenerator[np.ndarray, None]:
        """The work is done in a thread of its own, one step whenever a chunk is asked for."""
        import asyncio

        reader: pieces.Reader | pieces.AsyncReader | None = None
        if isinstance(text, str):
            chunks = self._engine.stream(text, **how)
        else:
            reader = pieces.AsyncReader(text) if pieces.is_async(text) else pieces.Reader(text)
            chunks = self._follow(self._live(how), lambda: reader)
        worker = pieces.Worker()
        try:
            while (chunk := await worker.run(next, chunks, None)) is not None:
                yield chunk
        finally:
            if reader:
                reader.stop()
            worker.end(chunks.close)  # after the step that it may be in
            if isinstance(reader, pieces.AsyncReader):
                await asyncio.wait({reader.task}, timeout=1)


def _source(text: Any, with_async: bool = False) -> Any:
    """A string as it is to be read, or what brings the text piece by piece."""
    if isinstance(text, str):
        from .engine.style import cleaned

        return cleaned(text)
    if (answer := pieces.answer_of(text)) is not None:
        return [answer]
    pieces.check(text, with_async)
    return text


def _join(chunks: Iterable[np.ndarray]) -> np.ndarray:
    import numpy as np

    return np.concatenate(list(chunks))


def _load_text(edition: str = "light") -> threading.Thread:
    """Loads the dictionary while the model is loaded: a sixth less to wait for."""
    def load() -> None:
        try:
            if edition == "pro":
                from .engine import live_reader  # noqa: F401
                from .text.bilingual import phonemize_words

                phonemize_words("Chào bạn, video trên YouTube giá 25.000 đồng, hẹn 7h30 ngày 25/12 ở TP. HCM nhé! See you at 5 pm.")
                return
            from .text.textnorm_vi import phonemize_vi

            phonemize_vi("Chào bạn, video trên YouTube giá 25.000 đồng, hẹn 7h30 ngày 25/12 ở TP. HCM nhé!")
            from .engine import live  # noqa: F401
            from .text.phrasing import load_model

            load_model()
        except Exception:  # it comes again with the first text, where somebody hears of it
            pass

    thread = threading.Thread(target=load, name="vivut-start", daemon=True)
    thread.start()
    return thread


def _number(name: str, value: Any, low: float, high: float, more: str = "") -> float:
    if not isinstance(value, (int, float)) and not hasattr(value, "__float__") or not low <= value <= high:
        raise ValueError(f"{name} must be a number from {low} to {high}{more}, not {value!r}.")
    return float(value)
