"""How a text is spoken chunk by chunk, whatever runs the model."""
from __future__ import annotations

import logging
from abc import ABC, abstractmethod
from collections.abc import Iterator, Sequence
from pathlib import Path
from typing import Any

import numpy as np

from ..text.phrasing import LIGHT_COMMA
from ..text.split import LOOKAHEAD_TOKENS, is_vietnamese_voice, load_vocab, split_vi_text, text_to_phoneme_ids
from ..voices import PRO
from .style import Style, VoiceFiles, has_tags

SAMPLE_RATE = 24000
Schedule = tuple[int, int, int]  # first chunk, growth per chunk, look-ahead, in tokens
Spoken = tuple[int, int]  # the samples at which something that is said as one word begins and ends
# Both give the same audio. A stream starts small to be heard soon, and grows no faster than a
# slow device can follow: a chunk has to be ready before the one before it has been played.
EXACT_STREAM: Schedule = (8, 16, LOOKAHEAD_TOKENS)
EXACT_WHOLE: Schedule = (96, 0, LOOKAHEAD_TOKENS)

# In the order of ViVutVocoder.init_states and forward_stream.
VOCODER_STATES = ("stem_buf", "conv_buf", "phase_state", "ola_tail", "noise_pos")


def check_speed(speed: float) -> float:
    if not 0.5 <= speed <= 2.0:
        raise ValueError(f"speed must be between 0.5 and 2.0, not {speed}")
    return float(speed)


def wants_style(text: str, voice: str, style: Style | None) -> bool:
    """Whether there is more to do than reading: a style, or a tag such as [vui] in the text."""
    return (is_vietnamese_voice(voice) or voice in PRO) and (style is not None or has_tags(text))


class Clock:
    """Finds the words in the tokens that are said: what stands between the marks."""

    def __init__(self, vocab: dict[str, int]):
        self._marks = {0, *(vocab[c] for c in " ;:,.!?—…" + LIGHT_COMMA if c in vocab)}
        self._begin: int | None = None  # of a word that goes on in the next piece

    def count(self, ids: list[int]) -> int:
        """How many words these tokens are."""
        return sum(i not in self._marks and before in self._marks for before, i in zip(ids, ids[1:]))

    def hear(self, ids: list[int], frames: Sequence[int], begin: int, hop: int) -> Iterator[Spoken]:
        """The words that end in these tokens, of which the first begins at the sample ``begin``."""
        at = begin
        for token, n in zip(ids, frames):
            if token not in self._marks:
                self._begin = at if self._begin is None else self._begin
            elif self._begin is not None:
                yield self._begin, at
                self._begin = None
            at += int(n) * hop


class ChunkedBackend(ABC):
    """Runs the stateful model chunk by chunk; subclasses implement a single step.

    Nothing of an utterance is kept in the object, so any number of threads can use it at once.
    """

    sample_rate: int
    vocab_path: Path
    voice_dim: int
    controls: frozenset[str] = frozenset()  # what the model can do of "speed", "pitch" and "colour"

    @abstractmethod
    def _init_states(self) -> dict[str, Any]:
        """The states of the model at the start of an utterance."""

    @abstractmethod
    def _step(
        self, window: list[int], commit: int, voice: Any, states: dict[str, Any]
    ) -> tuple[np.ndarray, dict[str, Any]]:
        """Audio of the first ``commit`` tokens of ``window`` (the rest is look-ahead); states."""

    @abstractmethod
    def _voice_input(
        self, vector: np.ndarray, speed: float, colour: np.ndarray | None = None, pitch: float = 0.0
    ) -> Any:
        """What is the same in every step: the ``[1, voice_dim]`` voice vector and the speed.

        ``colour`` ``[1, 6]`` makes the voice brighter or darker, ``pitch`` higher or lower, in
        semitones; they are only given to models that have them among their ``controls``.
        """

    def warm_up(self, voice: str = "vf_", speed: float = 1.0) -> None:
        """Load the phonemizer and speak the start of a sentence, so that the first request is not slow.

        Raises ``ValueError`` if the model cannot speak with this voice or speed.
        """
        nobody = np.zeros((1, self.voice_dim), dtype=np.float32)
        voice_input = self._voice_input(nobody, check_speed(speed))
        ids = text_to_phoneme_ids("Xin chào các bạn, mình nghe đây.", self.vocab_path, voice)
        next(self._run_ids(ids, voice_input, EXACT_STREAM))

    def _run_ids(
        self,
        ids: list[int],
        voice: Any,
        schedule: Schedule,
        start: int = 0,
        stop: int | None = None,
        sound: dict[str, Any] | None = None,
        frames: list[int] | None = None,
    ) -> Iterator[np.ndarray]:
        """Audio of ``ids[start:stop]``. The tokens before and after are only context.

        ``sound`` carries the vocoder states from one part of a sentence to the next, so that the
        waveform goes on without a click. ``frames`` gets how long each of these tokens is, if the
        model tells.
        """
        chunk, growth, lookahead = schedule
        stop = len(ids) if stop is None else stop
        states, pos = self._init_states(), 0
        while pos < stop:
            commit = min(chunk, stop - pos) if pos >= start else start
            audio, states = self._step(ids[pos : pos + commit + lookahead], commit, voice, states)
            if pos >= start:
                chunk += growth
                if frames is not None:
                    frames.extend(states.get("frames", ()))
                if audio.size:
                    yield audio
            elif sound:
                states.update(sound)
            pos += commit
        if sound is not None:
            sound.update({k: v for k, v in states.items() if k in VOCODER_STATES})

    def _run_vi_text(
        self, text: str, vector: np.ndarray, speed: float, schedule: Schedule, voice_name: str = "",
        phrasing: float | None = 0.0, pitch: float = 0.0, words: list[Spoken] | None = None,
    ) -> Iterator[np.ndarray]:
        """Vietnamese text of any length, sentence by sentence, with the pauses of the voice.

        ``words`` gets where every word that is said begins and ends, if the model tells.
        """
        voice = self._voice_input(vector, speed, pitch=pitch) if pitch else self._voice_input(vector, speed)
        sound: dict[str, Any] = {}
        silent, made = True, 0
        clock = Clock(load_vocab(self.vocab_path)) if words is not None else None
        for part in split_vi_text(text, self.vocab_path, voice_name, phrasing):
            silent = False
            if part.pause:
                made += (n := round(part.pause / speed * self.sample_rate))
                yield np.zeros(n, dtype=np.float32)
            frames: list[int] | None = None if words is None else []
            begin = made
            for audio in self._run_ids(part.ids, voice, schedule, part.start, part.stop, sound, frames):
                made += len(audio)
                yield audio
            if clock and words is not None and frames:
                words += clock.hear(part.ids[part.start : part.stop], frames, begin, self.sample_rate // 80)
        if silent:
            yield self._nothing()

    def _nothing(self) -> np.ndarray:
        """A tenth of a second of silence: a file or a player can do more with it than with no sound at all."""
        logging.getLogger("vivut").info("The text has nothing to read aloud.")
        return np.zeros(self.sample_rate // 10, dtype=np.float32)

    def _in_style(
        self, text: str, voice: str, voice_path: str | Path | VoiceFiles, speed: float, style: Style | None,
        phrasing: float | None = 0.0, pitch: float = 0.0,
    ) -> Iterator[np.ndarray]:
        """``_run_vi_text`` with moods, sounds and all else that a ``Style`` or a tag can ask for."""
        from .live import LiveSpeech  # which imports this module

        live = LiveSpeech(self, voice, voice_path=voice_path, speed=speed, style=style, markdown=False,
                          phrasing=phrasing, pitch=pitch)
        yield from live.finish(text)
        if not live.made:
            yield self._nothing()
