"""Playing sound on this computer, for ``Audio.play`` and the command line."""
from __future__ import annotations

import shutil
import subprocess
import sys
from collections.abc import Iterable, Iterator
from contextlib import contextmanager, suppress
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
    return sys.platform == "win32" or _sounddevice() is not None or _program(24000) is not None


@contextmanager
def _speaker(rate: int) -> Iterator[Any]:
    """A function that plays a chunk and comes back when there is room for the next one."""
    if sounddevice := _sounddevice():
        try:
            stream = sounddevice.OutputStream(samplerate=rate, channels=1, dtype="float32")
        except sounddevice.PortAudioError as e:
            raise RuntimeError(f"There is no working sound output on this computer: {e}") from e
        def write(chunk: np.ndarray) -> None:
            for i in range(0, len(chunk), rate // 10):  # in short steps, so that Ctrl+C gets through
                stream.write(chunk[i : i + rate // 10].reshape(-1, 1))

        with stream:  # at its end it waits until everything has been heard
            try:
                yield write
            except BaseException:
                stream.abort()  # but not if somebody has enough
                raise
    elif sys.platform == "win32":
        from .waveout import WaveOut

        with WaveOut(rate) as output:
            yield lambda chunk: output.write(to_pcm(chunk))
    elif command := _program(rate):
        yield from _through(command)
    else:
        chunks: list[np.ndarray] = []
        yield chunks.append
        _play_file(Audio.join(chunks, rate))


def _through(command: list[str]) -> Iterator[Any]:
    """The same with a program, which may fail: without a sound card, for example."""
    failed = RuntimeError(f"{command[0]} cannot play sound on this computer. Install another player with "
                          'pip install "vivut[play]", or write a file instead.')
    with subprocess.Popen(command, stdin=subprocess.PIPE) as program:
        pipe = program.stdin
        assert pipe

        def write(chunk: np.ndarray) -> None:
            try:
                pipe.write(to_pcm(chunk))
                pipe.flush()
            except OSError as e:  # it has ended
                with suppress(OSError):
                    pipe.close()
                raise failed from e

        yield write
        with suppress(OSError):
            pipe.close()
    if program.returncode:
        raise failed


def _play_file(audio: Audio) -> None:
    """The way of macOS, which wants to have everything at once."""
    if shutil.which("afplay"):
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
