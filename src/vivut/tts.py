"""The voice: text in, sound out."""
from __future__ import annotations

import threading
import time
from collections.abc import AsyncGenerator, AsyncIterable, Awaitable, Callable, Generator, Iterable
from pathlib import Path
from typing import TYPE_CHECKING, Any

from . import pieces
from .audio import Audio
from .engine import files
from .voices import Voice, find_mood, find_voice, read_voices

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
    """

    def __init__(self, voice: str | Voice | None = None, *, model: str | Path | None = None, threads: int | None = None):
        """``voice`` is for all that is said without one, ``model`` the folder of another model. ``threads``:
        1 by default; more of them read a long text a little faster, for much more work. There are never more than the
        cores that the program may use, also in a container."""
        self._arguments = {"model": model, "threads": threads}
        folder = Path(model) if model else files.MODEL
        self._voices = read_voices(folder)
        self._voice = find_voice(self._voices, voice) if voice else self._voices[0]
        text = _load_text()
        from .engine.onnx import OnnxBackend
        from .text.split import hold_vocab

        vocab = files.get_vocab_path(folder)
        hold_vocab(vocab)
        self._engine = OnnxBackend(files.get_onnx_model_path("fp32", folder), vocab, num_threads=threads)
        self._files: dict[Path, VoiceFiles] = {}
        text.join()
        self._engine.warm_up()
        self._read(self._voice)

    def __repr__(self) -> str:
        return f"ViVut(voice={self._voice.id!r})"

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
    def sample_rate(self) -> int:
        """Samples per second of all sound: 24000."""
        return self._engine.sample_rate

    def speak(
        self, text: str | Iterable[Any], *, voice: str | Voice | None = None, speed: float = 1.0, pitch: float = 0.0,
        phrasing: float | None = None, breaths: bool = False, mood: str | None = None, strength: float = 1.0,
    ) -> Audio:
        """The whole text as one sound."""
        how, text = self._how(voice, speed, pitch, phrasing, breaths, mood, strength), _source(text)
        from .engine.base import EXACT_WHOLE, wants_style
        from .engine.words import find_words
        from .text.split import read_pieces

        engine, rate = self._engine, self.sample_rate
        if not isinstance(text, str) or wants_style(text, how["voice"], how["style"]):
            live = self._live(how, markdown=not isinstance(text, str))
            chunks = list(live.finish(pieces.read_all(text))) or [engine._nothing()]
            return Audio(_join(chunks), rate, lambda: live.words)
        said: list[tuple[int, int]] = []
        chunks = engine._run_vi_text(text, how["voice_path"].vector, how["speed"], EXACT_WHOLE, how["voice"], phrasing, how["pitch"], said)
        samples = _join(chunks)
        return Audio(samples, rate, lambda: find_words((p[:2] for p in read_pieces(text)), said, engine))

    def stream(
        self, text: str | Iterable[Any], *, voice: str | Voice | None = None, speed: float = 1.0, pitch: float = 0.0,
        phrasing: float | None = None, breaths: bool = False, mood: str | None = None, strength: float = 1.0,
    ) -> Generator[np.ndarray, None, None]:
        """The sound piece by piece, float32 at 24 kHz, the first after some milliseconds.

        ``text`` may still be in the making: the stream of a language model as its client gives it, or any
        iterable of strings. Markdown in it is not read aloud. Every word is spoken as soon as nothing that
        follows can change its sound; when the text is late, the voice makes a pause where a person would. If the
        source fails, what has come is spoken before its error is raised. In a paragraph of more than 500 characters a
        pause between two sentences may be shorter than in ``speak``.
        """
        how, text = self._how(voice, speed, pitch, phrasing, breaths, mood, strength), _source(text)
        if isinstance(text, str):
            return self._engine.stream(text, **how)
        return self._follow(self._live(how), lambda: pieces.Reader(text))

    def astream(
        self, text: str | Iterable[Any] | AsyncIterable[Any] | Awaitable[Any], *, voice: str | Voice | None = None,
        speed: float = 1.0, pitch: float = 0.0, phrasing: float | None = None, breaths: bool = False,
        mood: str | None = None, strength: float = 1.0,
    ) -> AsyncGenerator[np.ndarray, None]:
        """``stream`` for asyncio: ``async for chunk in tts.astream(...)``. The text may be asynchronous, too."""
        how, text = self._how(voice, speed, pitch, phrasing, breaths, mood, strength), _source(text, with_async=True)
        return self._astream(text, how)

    def live(
        self, *, voice: str | Voice | None = None, speed: float = 1.0, pitch: float = 0.0, phrasing: float | None = None,
        breaths: bool = False, mood: str | None = None, strength: float = 1.0, **more: Any,
    ) -> LiveSpeech:
        """What is behind ``stream``, for those who build an assistant: they give it the text themselves
        (``feed``, ``finish``, ``pause``, ``follow``) and can ask what has been said by now (``heard``).
        """
        return self._live(self._how(voice, speed, pitch, phrasing, breaths, mood, strength), **more)

    # Behind them

    def _read(self, voice: Voice) -> VoiceFiles:
        """The files of a voice, read once."""
        if voice._file not in self._files:
            from .engine.style import VoiceFiles

            self._files[voice._file] = VoiceFiles.read(voice._file, self._engine.voice_dim)
        return self._files[voice._file]

    def _how(
        self, voice: str | Voice | None, speed: float, pitch: float, phrasing: float | None, breaths: bool, mood: str | None,
        strength: float,
    ) -> dict[str, Any]:
        """The arguments for the engine, or a ValueError that says what is possible."""
        from .engine.style import Style

        who = find_voice(self._voices, voice) if voice else self._voice
        style = Style(find_mood(who, mood), _number("strength", strength, 0, 1.5), breaths=bool(breaths))
        speed, pitch = _number("speed", speed, 0.5, 2), _number("pitch", pitch, -10, 10)
        for name, wanted in (("speed", speed != 1), ("pitch", pitch != 0)):
            if wanted and name not in self._engine.controls:
                raise ValueError(f"This model cannot change its {name}: {self._engine.model_path}")
        return {"voice": who._file.stem, "voice_path": self._read(who), "speed": speed, "pitch": pitch,
                "phrasing": None if phrasing is None else _number("phrasing", phrasing, 0, 1, " or None"),
                "style": None if style == Style() else style}

    def _live(self, how: dict[str, Any], **more: Any) -> LiveSpeech:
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


def _load_text() -> threading.Thread:
    """Loads the dictionary while the model is loaded: a sixth less to wait for."""
    def load() -> None:
        try:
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
