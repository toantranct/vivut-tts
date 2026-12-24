"""The sound that comes out: samples that know how to be saved, sent and played."""
from __future__ import annotations

import io
import os
import struct
from collections.abc import Callable, Iterable, Iterator
from dataclasses import dataclass, field
from functools import cached_property, partial
from pathlib import Path
from typing import TYPE_CHECKING, Any, BinaryIO, NamedTuple

if TYPE_CHECKING:
    import wave

    import numpy as np

# Name -> (format, subtype) of libsndfile. WAV and PCM need no library.
_ENCODED = {"mp3": ("MP3", "MPEG_LAYER_III"), "flac": ("FLAC", "PCM_16"), "ogg": ("OGG", "VORBIS"), "opus": ("OGG", "OPUS")}
FORMATS = ("wav", *_ENCODED, "pcm")


def to_pcm(samples: np.ndarray) -> bytes:
    """Samples in [-1, 1] as 16-bit numbers, little-endian: what sound cards, telephones and WAV files take."""
    import numpy as np

    return np.rint(np.clip(samples, -1.0, 1.0) * 32767.0).astype("<i2").tobytes()


def check_format(name: str) -> str:
    """The name of a format without a dot and in small letters, or an error if this computer cannot write it."""
    plain = str(name).lower().lstrip(".") or "wav"
    if plain not in FORMATS:
        raise ValueError(f"Unknown audio format {name!r}. Available: {', '.join(FORMATS)}")
    if plain in _ENCODED:
        try:
            import soundfile  # noqa: F401
        except ImportError as e:
            raise ImportError(f'{plain} files need one more package: pip install "vivut[audio]"') from e
    return plain


def check_target(path: str | Path) -> Path:
    """The file that is meant, or an error if it cannot be written, which is better known before the work."""
    path = Path(path)
    check_format(path.suffix)
    if path.is_dir():
        raise IsADirectoryError(f"{path} is a folder. Give the name of a file in it.")
    if path.is_file():
        path = path.resolve()  # a link stays a link
        if not os.access(path, os.W_OK) or _is_open(path):
            raise PermissionError(f"{path} cannot be replaced: it is open in another program, or protected.")
    return path


def _is_open(path: Path) -> bool:
    """Whether another program has the file open in a way that Windows does not let anybody replace it."""
    try:
        os.rename(path, path)  # changes nothing
    except PermissionError:
        return True
    except OSError:  # this file system does not say
        pass
    return False


def write_file(path: str | Path, chunks: Iterable[np.ndarray], sample_rate: int = 24000) -> float:
    """Write chunks into a file while they are made, so that a whole book fits; returns the seconds.

    The file has its name only when it is complete.
    """
    path, samples = check_target(path), 0
    name = check_format(path.suffix)
    path.parent.mkdir(parents=True, exist_ok=True)

    def counted() -> Iterator[np.ndarray]:
        nonlocal samples
        for chunk in chunks:
            samples += len(chunk)
            yield chunk

    if path.exists() and not path.is_file():  # /dev/stdout, NUL: nothing that could be replaced
        with open(path, "wb") as file:
            if name == "wav":
                write_stream(file, counted(), sample_rate)
            else:
                _write(file, name, counted(), sample_rate)
        return samples / sample_rate
    part = path.with_name(f"{path.name}.part")
    try:
        with open(part, "wb+") as file:
            _write(file, name, counted(), sample_rate)
    except BaseException:
        part.unlink(missing_ok=True)
        raise
    try:
        part.replace(path)
    except OSError as e:  # another program has opened it in the meantime
        raise PermissionError(f"{path} cannot be replaced: it is open in another program. The sound is complete in {part}") from e
    return samples / sample_rate


def _write(file: BinaryIO, name: str, chunks: Iterable[np.ndarray], rate: int) -> None:
    """The content of a file, in one of FORMATS."""
    if name in _ENCODED:
        import soundfile

        kind, subtype = _ENCODED[name]
        with soundfile.SoundFile(file, "w", rate, 1, subtype, format=kind) as sound:
            for chunk in chunks:
                # The encoder of Ogg Vorbis puts on the stack what it gets at once: 22 s would end the program.
                for i in range(0, len(chunk), rate):
                    sound.write(chunk[i : i + rate])
    elif name == "pcm":
        for chunk in chunks:
            file.write(to_pcm(chunk))
    else:
        with _open_wav(file, rate) as wav:
            for chunk in chunks:
                wav.writeframesraw(to_pcm(chunk))


def _open_wav(file: BinaryIO, rate: int) -> wave.Wave_write:
    import wave

    wav = wave.open(file, "wb")
    wav.setnchannels(1)
    wav.setsampwidth(2)
    wav.setframerate(rate)
    return wav


def write_stream(file: BinaryIO, chunks: Iterable[np.ndarray], sample_rate: int = 24000) -> None:
    """A WAV file into a pipe, for a program that plays it while it is made. Nobody knows its length yet: the
    header says "as long as possible"."""
    endless, size = 0xFFFFFFFF - 36, 2 * sample_rate
    file.write(struct.pack("<4sI8sIHHIIHH4sI", b"RIFF", endless + 36, b"WAVEfmt ", 16, 1, 1, sample_rate, size, 2, 16, b"data", endless))
    for chunk in chunks:
        file.write(to_pcm(chunk))
        file.flush()


class Word(NamedTuple):
    """A word as it was written ("15/3" is one) and where it is in the sound, in seconds."""

    text: str
    start: float
    end: float


def subtitles(words: Iterable[Word], format: str = "srt") -> str:
    """Words as subtitles, "srt" or "vtt": a sentence at a time, or what fits on two lines of it."""
    cues: list[list[Word]] = [[]]
    for word in words:
        last = cues[-1]
        length = len(" ".join(w.text for w in last))
        if last and (last[-1].text[-1] in ".!?…" or word.start - last[-1].end > 0.6 or length + len(word.text) > 80
                     or length > 40 and last[-1].text[-1] in ",;:"):
            cues.append([])
        cues[-1].append(word)

    def time(seconds: float) -> str:
        ms = round(1000 * seconds)
        return f"{ms // 3_600_000:02}:{ms // 60_000 % 60:02}:{ms // 1000 % 60:02}{',' if format == 'srt' else '.'}{ms % 1000:03}"

    def lines(cue: list[Word]) -> str:
        text = " ".join(w.text for w in cue)
        if format == "vtt":  # "<" begins a tag there
            text = text.replace("&", "&amp;").replace("<", "&lt;").replace(">", "&gt;")
        if len(text) <= 42:
            return text
        middle = min((i for i, c in enumerate(text) if c == " "), key=lambda i: abs(2 * i - len(text)), default=len(text))
        return f"{text[:middle]}\n{text[middle:].strip()}"

    blocks = [f"{i}\n{time(c[0].start)} --> {time(c[-1].end)}\n{lines(c)}\n" for i, c in enumerate(cues, 1) if c]
    return "WEBVTT\n\n" * (format == "vtt") + "\n".join(blocks)


@dataclass(frozen=True, eq=False)
class Audio:
    """Speech: ``samples`` are float32 in [-1, 1], one channel, ``sample_rate`` of them per second."""

    samples: np.ndarray
    sample_rate: int = 24000
    _find_words: Callable[[], list[Word]] = field(default=list, repr=False)

    @cached_property
    def words(self) -> list[Word]:
        """Every word as it was written, and where it is: ``for text, start, end in audio.words``, in seconds."""
        return self._find_words()

    def __reduce__(self) -> tuple[Any, ...]:
        return Audio, (self.samples, self.sample_rate, partial(list, self.words))

    @classmethod
    def join(cls, chunks: Iterable[np.ndarray], sample_rate: int = 24000) -> Audio:
        """The chunks of a stream as one piece."""
        import numpy as np

        return cls(np.concatenate([np.zeros(0, np.float32), *chunks]), sample_rate)

    @property
    def duration(self) -> float:
        """Seconds."""
        return len(self.samples) / self.sample_rate

    def to_bytes(self, format: str = "wav") -> bytes:
        """The content of a file: "wav", "mp3", "flac", "ogg", "opus", or "pcm" for bare 16-bit samples.

        All but WAV and PCM need ``pip install "vivut[audio]"``.
        """
        file = io.BytesIO()
        _write(file, check_format(format), [self.samples], self.sample_rate)
        return file.getvalue()

    def save(self, path: str | Path, format: str | None = None) -> Path:
        """Write a file. Its ending tells the format, unless ``format`` does. Returns the path.

        "srt" and "vtt" are the subtitles.
        """
        path = Path(path)
        kind = (format or path.suffix).lower().lstrip(".")
        data = subtitles(self.words, kind).encode() if kind in ("srt", "vtt") else self.to_bytes(format or path.suffix)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(data)
        return path

    def play(self) -> None:
        """Play it on this computer and wait for the end."""
        from .player import play

        play([self.samples], self.sample_rate)

    def _repr_html_(self) -> str:
        """A player in a notebook."""
        import base64

        data = base64.b64encode(self.to_bytes("wav")).decode()
        return f'<audio controls src="data:audio/wav;base64,{data}"></audio>'

    def __repr__(self) -> str:
        return f"Audio({self.duration:.2f} s, {self.sample_rate} Hz)"
