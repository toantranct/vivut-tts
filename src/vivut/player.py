"""Playing sound on this computer, for ``Audio.play`` and the command line."""
from __future__ import annotations

import shutil
import subprocess
import sys
from collections.abc import Iterable, Iterator
from contextlib import contextmanager
from typing import TYPE_CHECKING, Any

from .audio import Audio, to_pcm

if TYPE_CHECKING:
    import numpy as np

NO_PLAYER = ('This computer has nothing to play sound with that ViVut knows. Install a player with pip install "vivut[play]" '
             "(on Linux also the system package libportaudio2), or write a file instead.")
# Programs that take bare 16-bit samples from their standard input, and so can begin before the end is there.
_PLAYERS = (
    "aplay -q -t raw -f S16_LE -c 1 -r {rate} -",
    "paplay --raw --format=s16le --channels=1 --rate={rate}",
    "ffplay -nodisp -autoexit -nostats -loglevel error -f s16le -ch_layout mono -ar {rate} -i pipe:0",
)


def _sounddevice() -> Any:
    try:
        import sounddevice  # pyright: ignore[reportMissingImports]
    except (ImportError, OSError):  # OSError: the package is there, but not the library behind it
        return None
    return sounddevice


def _program(rate: int) -> list[str] | None:
    found = (command.format(rate=rate).split() for command in _PLAYERS)
    return next((c for c in found if shutil.which(c[0])), None)


def can_stream() -> bool:
    """Whether sound can be heard while the rest of it is still being made."""
    return _sounddevice() is not None or _program(24000) is not None


@contextmanager
def _speaker(rate: int) -> Iterator[Any]:
    """A function that plays a chunk and comes back when there is room for the next one."""
    if sounddevice := _sounddevice():
        try:
            stream = sounddevice.OutputStream(samplerate=rate, channels=1, dtype="float32")
        except sounddevice.PortAudioError as e:
            raise RuntimeError(f"There is no working sound output on this computer: {e}") from e
        with stream:  # at its end it waits until everything has been heard
            yield lambda chunk: stream.write(chunk.reshape(-1, 1))
    elif command := _program(rate):
        with subprocess.Popen(command, stdin=subprocess.PIPE) as program:
            pipe = program.stdin
            assert pipe
            yield lambda chunk: pipe.write(to_pcm(chunk)) and pipe.flush()
    else:
        chunks: list[np.ndarray] = []
        yield chunks.append
        _play_file(Audio.join(chunks, rate))


def _play_file(audio: Audio) -> None:
    """The way of the operating system, which wants to have everything at once."""
    if sys.platform == "win32":
        import winsound

        winsound.PlaySound(audio.to_bytes("wav"), winsound.SND_MEMORY)
    elif shutil.which("afplay"):  # macOS
        import tempfile
        from pathlib import Path

        with tempfile.TemporaryDirectory() as folder:
            subprocess.run(["afplay", str(audio.save(Path(folder) / "vivut.wav"))], check=True)
    else:
        raise RuntimeError(NO_PLAYER)


def play(chunks: Iterable[np.ndarray], sample_rate: int = 24000) -> None:
    """Play chunks one after the other, each as soon as it is there, and wait for the end."""
    with _speaker(sample_rate) as speaker:
        for chunk in chunks:
            speaker(chunk)
