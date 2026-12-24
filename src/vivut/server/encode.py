"""Sound for the network, piece by piece: the first bytes are there as soon as the first sound is.

    encoder = new_encoder("mp3", rate=24000)
    data = encoder.start() + encoder.add(samples) + ... + encoder.end()

With ``whole=True`` all bytes come from ``end()``. Then the file also knows its own length, which nobody
can write into the head of a stream.
"""

from __future__ import annotations

import io
import math
import struct
from collections.abc import Iterable, Iterator
from functools import lru_cache
from typing import Any

import numpy as np

# The rates that a format can have, in Hz. All others can have any.
RATES = {
    "mp3": (8000, 11025, 12000, 16000, 22050, 24000, 32000, 44100, 48000),
    "opus": (8000, 12000, 16000, 24000, 48000),
    "aac": (8000, 11025, 12000, 16000, 22050, 24000, 32000, 44100, 48000),
}
RATES["m4a"] = RATES["aac"]
FORMATS = ("wav", "pcm", "mulaw", "alaw", "wav-mulaw", "wav-alaw", "flac", "mp3", "opus", "aac", "m4a")
LOWEST_RATE, HIGHEST_RATE = 8000, 48000
MOST_WHOLE = 32 << 20  # bytes of a file that is made as a whole: 11 minutes of 24 kHz and 16 bits
UNKNOWN = 0xFFFFFFFF  # the length in the head of a WAV stream, as ffmpeg and OpenAI write it


class Unsupported(ValueError):
    """This format cannot be made here, or not like this. The message tells what to do."""


# From numbers to bytes


def pcm16(samples: np.ndarray) -> np.ndarray:
    return np.rint(np.clip(samples, -1.0, 1.0) * 32767.0).astype("<i2")


@lru_cache(maxsize=2)
def _g711(law: str) -> np.ndarray:
    """The code of ITU-T G.711 for each of the 65,536 numbers of 16 bits, from -32768 on."""
    s = np.arange(-32768, 32768)
    if law == "mulaw":
        m = np.minimum(np.abs(s), 32635) + 132
        e = np.floor(np.log2(m)).astype(int) - 7
        code = ~((s < 0) * 128 | e << 4 | m >> (e + 3) & 15)
    else:
        m = np.where(s < 0, ~s, s) >> 3
        e = np.maximum(np.floor(np.log2(np.maximum(m, 1))).astype(int) - 4, 0)
        code = ((s >= 0) * 128 | e << 4 | m >> np.maximum(e, 1) & 15) ^ 0x55
    return (code & 255).astype(np.uint8)


def _coded(samples: np.ndarray, coding: str) -> bytes:
    pcm = pcm16(samples)
    return pcm.tobytes() if coding == "pcm" else _g711(coding)[pcm.astype(np.int32) + 32768].tobytes()


def wav_head(rate: int, coding: str = "pcm", samples: int | None = None) -> bytes:
    """What comes before the samples of a WAV file with one channel. ``None``: their number is not known."""
    tag, width = {"pcm": (1, 2), "mulaw": (7, 1), "alaw": (6, 1)}[coding]
    form = struct.pack("<HHIIHH", tag, 1, rate, rate * width, width, 8 * width)
    if coding == "pcm":
        chunks = b"fmt " + struct.pack("<I", 16) + form
    else:  # these need an empty extension and the number of samples
        chunks = b"fmt " + struct.pack("<I", 18) + form + b"\0\0"
        chunks += b"fact" + struct.pack("<II", 4, UNKNOWN if samples is None else samples)
    if samples is None:
        size, total = UNKNOWN, UNKNOWN
    else:
        size = samples * width
        total = 4 + len(chunks) + 8 + size + size % 2
    return b"RIFF" + struct.pack("<I", total) + b"WAVE" + chunks + b"data" + struct.pack("<I", size)


# The formats


class Encoder:
    """Bare samples, and the pattern for all others."""

    def __init__(self, rate: int, coding: str = "pcm"):
        self.rate, self.coding = rate, coding

    def start(self) -> bytes:
        """What can be sent before there is any sound."""
        return b""

    def add(self, samples: np.ndarray) -> bytes:
        return _coded(samples, self.coding)

    def end(self) -> bytes:
        return b""

    def close(self) -> None:
        """Free everything, also when the end never comes."""


class _Wav(Encoder):
    def __init__(self, rate: int, coding: str, whole: bool):
        super().__init__(rate, coding)
        self._parts: list[bytes] | None = [] if whole else None
        self._size = 0

    def start(self) -> bytes:
        return b"" if self._parts is not None else wav_head(self.rate, self.coding)

    def add(self, samples: np.ndarray) -> bytes:
        data = super().add(samples)
        if self._parts is None:
            return data
        self._parts.append(data)
        self._size += len(data)
        if self._size > MOST_WHOLE:
            raise Unsupported(
                f"The sound is larger than {MOST_WHOLE >> 20} MB. Ask for MP3 or Opus, for a stream, or for less text"
            )
        return b""

    def end(self) -> bytes:
        if self._parts is None:
            return b""
        parts, self._parts = self._parts, []
        head = wav_head(self.rate, self.coding, self._size // (2 if self.coding == "pcm" else 1))
        return b"".join((head, *parts, b"\0" * (self._size % 2)))


class _Tape(io.RawIOBase):
    """A file that hands out what has been written to its end and forgets it."""

    def __init__(self) -> None:
        super().__init__()
        self._size = self._at = 0
        self._new = bytearray()

    def seekable(self) -> bool:
        return True

    def writable(self) -> bool:
        return True

    def write(self, data) -> int:
        data = bytes(data)
        if self._at == self._size:
            self._new += data
            self._size += len(data)
        # Else it is a length or a checksum for the head of the file, which has been sent already.
        self._at += len(data)
        return len(data)

    def seek(self, offset: int, whence: int = 0) -> int:
        self._at = offset + (0, self._at, self._size)[whence]
        return self._at

    def tell(self) -> int:
        return self._at

    def take(self) -> bytes:
        data = bytes(self._new)
        self._new.clear()
        return data


class _LibSndFile(Encoder):
    """MP3, Opus and FLAC, written by libsndfile."""

    PAGE_LATENCY = 0x1302  # SFC_SET_OGG_PAGE_LATENCY_MS

    def __init__(self, kind: str, rate: int, kbps: float | None, whole: bool):
        super().__init__(rate)
        try:
            import soundfile
        except ImportError as e:  # pragma: no cover
            raise Unsupported(f'{kind} needs one more package: pip install "vivut[server]"') from e
        self._whole, self._kind = whole, kind
        self._tape: Any = io.BytesIO() if whole else _Tape()
        container, subtype = {"mp3": ("MP3", "MPEG_LAYER_III"), "opus": ("OGG", "OPUS"), "flac": ("FLAC", "PCM_16")}[
            kind
        ]
        options: dict[str, Any] = {}
        if kind == "mp3":  # a constant rate, so that players know the length of a stream
            low, high = (32, 320) if rate >= 32000 else (8, 160) if rate >= 16000 else (8, 64)
            level = (high - min(max(kbps or 96, low), high)) / (high - low)
            options = {"compression_level": min(level, 0.999), "bitrate_mode": "CONSTANT"}
        elif kind == "opus" and kbps:
            options = {"compression_level": min(max((256 - kbps) / 250, 0.0), 1.0)}
        self._file = soundfile.SoundFile(self._tape, "w", rate, 1, subtype, format=container, **options)
        if kind == "opus" and not whole:
            # By default the first page of sound leaves after a whole second.
            value = soundfile._ffi.new("double*", 100.0)
            soundfile._snd.sf_command(self._file._file, self.PAGE_LATENCY, value, 8)
        # The first frame of an MP3 file is a silent one that is made into a table of contents at the end.
        self._skip = kind == "mp3" and not whole

    def start(self) -> bytes:
        return self._take()

    def add(self, samples: np.ndarray) -> bytes:
        if len(samples):
            self._file.write(np.clip(samples, -1.0, 1.0))
        return self._take()

    def end(self) -> bytes:
        self.close()
        return self._tape.getvalue() if self._whole else self._take()

    def close(self) -> None:
        self._file.close()

    def _take(self) -> bytes:
        if self._whole:
            return b""
        data = self._tape.take()
        if self._skip and data:
            size = _mp3_frame(data)
            self._skip, data = False, data[size:]
        return data


def _mp3_frame(head: bytes) -> int:
    """The length of a frame of MPEG 1, 2 or 2.5 layer III in bytes."""
    first = head[1] >> 3 & 3 == 3
    rates = (
        (0, 32, 40, 48, 56, 64, 80, 96, 112, 128, 160, 192, 224, 256, 320)
        if first
        else (0, 8, 16, 24, 32, 40, 48, 56, 64, 80, 96, 112, 128, 144, 160)
    )
    hertz = (44100, 48000, 32000)[head[2] >> 2 & 3] // {3: 1, 2: 2, 0: 4}[head[1] >> 3 & 3]
    return (144 if first else 72) * rates[head[2] >> 4] * 1000 // hertz + (head[2] >> 1 & 1)


def _av():
    try:
        import av
    except ImportError as e:
        raise Unsupported('AAC needs one more package on the server: pip install "vivut[aac]"') from e
    return av


class _Aac(Encoder):
    """AAC-LC in ADTS frames, encoded by the libraries of ffmpeg that PyAV brings."""

    HERTZ = (96000, 88200, 64000, 48000, 44100, 32000, 24000, 22050, 16000, 12000, 11025, 8000, 7350)

    def __init__(self, rate: int, kbps: float | None):
        super().__init__(rate)
        self._lib = _av()
        self._codec = self._lib.CodecContext.create("aac", "w")
        self._codec.sample_rate, self._codec.layout, self._codec.format = rate, "mono", "fltp"
        self._codec.bit_rate = int((kbps or 64) * 1000)
        self._rest = np.zeros(0, np.float32)

    def add(self, samples: np.ndarray) -> bytes:
        self._rest = np.concatenate([self._rest, samples.astype(np.float32)])
        n = len(self._rest) // 1024 * 1024
        frames, self._rest = self._rest[:n], self._rest[n:]
        return b"".join(self._encode(f) for f in frames.reshape(-1, 1024))

    def end(self) -> bytes:
        rest = self._encode(np.pad(self._rest, (0, 1024 - len(self._rest)))) if len(self._rest) else b""
        return rest + self._encode(None)

    def _encode(self, samples: np.ndarray | None) -> bytes:
        frame = None
        if samples is not None:
            frame = self._lib.AudioFrame.from_ndarray(samples[None], format="fltp", layout="mono")
            frame.sample_rate = self.rate
        return b"".join(self._head(len(d)) + d for d in map(bytes, self._codec.encode(frame)) if d)

    def _head(self, size: int) -> bytes:
        """The head of an ADTS frame: MPEG-4 AAC-LC, one channel, no checksum."""
        size += 7
        bits = 0xFFF1 << 40 | 1 << 38 | self.HERTZ.index(self.rate) << 34 | 1 << 30 | size << 13 | 0x7FF << 2
        return bits.to_bytes(7, "big")


class _M4a(Encoder):
    """AAC in an MP4 file, which can only be made as a whole."""

    def __init__(self, rate: int, kbps: float | None):
        super().__init__(rate)
        lib = _av()
        self._lib, self._tape = lib, io.BytesIO()
        self._box = lib.open(self._tape, "w", format="ipod")
        self._track = self._box.add_stream("aac", rate=rate, layout="mono")
        self._track.codec_context.bit_rate = int((kbps or 64) * 1000)

    def add(self, samples: np.ndarray) -> bytes:
        if len(samples):
            frame = self._lib.AudioFrame.from_ndarray(samples.astype(np.float32)[None], format="fltp", layout="mono")
            frame.sample_rate = self.rate
            self._box.mux(self._track.encode(frame))
        return b""

    def end(self) -> bytes:
        self._box.mux(self._track.encode(None))
        self.close()
        return self._tape.getvalue()

    def close(self) -> None:
        self._box.close()


def check(kind: str, rate: int = 24000) -> None:
    """Raises ``Unsupported`` if this format cannot be made with this rate."""
    if kind not in FORMATS:
        raise Unsupported(f"There is no format {kind!r}. Available: {', '.join(FORMATS)}")
    if kind in RATES and rate not in RATES[kind]:
        raise Unsupported(f"{kind} cannot have {rate} samples per second, only {', '.join(map(str, RATES[kind]))}")
    if not LOWEST_RATE <= rate <= HIGHEST_RATE:
        raise Unsupported(f"The sample rate has to be between {LOWEST_RATE} and {HIGHEST_RATE} Hz, not {rate}")
    if kind in ("aac", "m4a"):
        _av()


def new_encoder(kind: str, rate: int = 24000, *, kbps: float | None = None, whole: bool = False) -> Encoder:
    """The encoder for one of ``FORMATS``. ``kbps`` is for those that lose something."""
    check(kind, rate)
    if kind in ("pcm", "mulaw", "alaw"):
        return Encoder(rate, kind)
    if kind.startswith("wav"):
        return _Wav(rate, kind.partition("-")[2] or "pcm", whole)
    if kind == "aac":
        return _Aac(rate, kbps)
    if kind == "m4a":
        return _M4a(rate, kbps)
    return _LibSndFile(kind, rate, kbps, whole)


# Other rates, speeds and levels


class Resampler:
    """Another number of samples per second, for sound that comes in pieces.

    A low-pass filter of 64 zero crossings under a Kaiser window: flat up to 85% of the smaller half
    rate, and 86 dB below from 103% on. Only the last 32 samples of a piece wait for the next one.

    An output lies between two samples of the source, at one of ``up`` places. Usual rates have few of them, and each has
    its filter. Rates such as 47,999 have thousands: then the filter is interpolated between ``PLACES`` ones, which adds
    an error of -110 dB.
    """

    ZEROS, BETA, CUT, PLACES = 32, 8.0, 0.94, 512

    def __init__(self, source: int, target: int):
        g = math.gcd(source, target)
        self.up, self.down = target // g, source // g
        self._filters = _filters(min(self.up, self.PLACES), min(1.0, target / source))
        self._half = self._filters.shape[1] // 2
        self._past = np.zeros(self._half - 1, np.float32)  # what the next output still has to see
        self._phase = 0  # how far behind the first of them it lies, in parts of 1 / up of a sample
        self._taken = self._given = 0

    def add(self, samples: np.ndarray) -> np.ndarray:
        if self.up == self.down:
            return samples
        self._taken += len(samples)
        return self._run(samples)

    def end(self) -> np.ndarray:
        """The last samples. Now the length is right to the sample."""
        if self.up == self.down:
            return np.zeros(0, np.float32)
        left = -(-self._taken * self.up // self.down) - self._given
        return self._run(np.zeros(self._half + self.down, np.float32))[: max(left, 0)]

    def _run(self, samples: np.ndarray) -> np.ndarray:
        x = np.concatenate([self._past, samples.astype(np.float32, copy=False)])
        up, down, width = self.up, self.down, 2 * self._half
        n = max(-((self._phase - (len(x) - width + 1) * up) // down), 0)
        out = np.empty(n, np.float32)
        if up > 8 and n:
            self._one_by_one(x, out)
        for i in range(min(up, n) if up <= 8 else 0):  # the outputs i, i + up, i + 2 * up ... have the same filter
            at, p = divmod(self._phase + i * down, up)
            count = (n - i + up - 1) // up
            part = x[at : at + (count - 1) * down + width]
            if down < width:
                out[i::up] = np.correlate(part, self._filters[p], "valid")[::down]
            else:  # few of all possible places are needed
                rows = np.lib.stride_tricks.sliding_window_view(part, width)[::down]
                out[i::up] = rows @ self._filters[p]
        at, self._phase = divmod(self._phase + n * down, up)
        self._past = x[at:].copy()
        self._given += n
        return out

    def _one_by_one(self, x: np.ndarray, out: np.ndarray) -> None:
        """For many places: every output with a filter of its own."""
        rows = np.lib.stride_tricks.sliding_window_view(x, 2 * self._half)
        for i in range(0, len(out), 1024):
            at, p = np.divmod(self._phase + np.arange(i, min(i + 1024, len(out)), dtype=np.int64) * self.down, self.up)
            if self.up <= self.PLACES:
                weights = self._filters[p]
            else:
                place = p * (self.PLACES / self.up)
                k = place.astype(np.int64)
                low, high = self._filters[k], self._filters[k + 1]
                weights = low + (place - k).astype(np.float32)[:, None] * (high - low)
            out[i : i + 1024] = np.einsum("ij,ij->i", rows[at], weights)


@lru_cache(maxsize=16)
def _filters(places: int, narrow: float) -> np.ndarray:
    """[places + 1, width]: for an output that lies p / places behind a sample, the weights of the samples around it."""
    half = math.ceil(Resampler.ZEROS / narrow)
    t = np.arange(-half + 1, half + 1)[None] - np.arange(places + 1)[:, None] / places
    window = np.i0(Resampler.BETA * np.sqrt(np.maximum(1 - (t / half) ** 2, 0))) / np.i0(Resampler.BETA)
    h = np.sinc(Resampler.CUT * narrow * t) * window
    return (h / h.sum(1, keepdims=True)).astype(np.float32)


def stretch(chunks: Iterable[np.ndarray], factor: float, rate: int = 24000) -> Iterator[np.ndarray]:
    """The same speech in ``1 / factor`` of the time, at the same pitch (WSOLA).

    The model itself speaks from half to double speed. This is for what the interfaces of others allow
    beyond that: windows of 30 ms are laid over each other where they fit best.
    """
    size, hop, slack = rate * 30 // 1000, rate * 15 // 1000, rate * 8 // 1000
    window = 0.5 - 0.5 * np.cos(2 * np.pi * (np.arange(size, dtype=np.float32) + 0.5) / size)
    x, begin = np.zeros(slack, np.float32), 0  # the sound that is still needed, and where it begins
    tail = np.zeros(size, np.float32)
    last = -hop  # where the last window began
    k = taken = 0
    for chunk in _with_end(chunks):
        more = chunk is not None
        taken += len(chunk) if more else 0
        x = np.concatenate([x, chunk if more else np.zeros(3 * size, np.float32)])
        out = []
        while more or k * hop * factor < taken:
            low = round(k * hop * factor)  # the window may begin from here to 2 * slack later
            if max(low + 2 * slack, last + hop) + size > begin + len(x):
                break
            around = x[low - begin : low - begin + 2 * slack + size]
            goal = x[last + hop - begin :][:size]  # how the last window would go on
            power = np.cumsum(np.concatenate([[0.0], around.astype(np.float64) ** 2]))
            fit = np.correlate(around, goal, "valid") / np.sqrt(power[size:] - power[:-size] + 1e-6)
            last = low + (int(np.argmax(fit)) if k else slack)
            tail += x[last - begin : last - begin + size] * window
            out.append(tail[:hop].copy())
            tail = np.concatenate([tail[hop:], np.zeros(hop, np.float32)])
            k += 1
        keep = min(last + hop, round(k * hop * factor))
        if keep > begin:
            x, begin = x[keep - begin :], keep
        if not more:
            out.append(tail[:hop])
        if out:
            yield np.concatenate(out)


def _with_end(chunks: Iterable[np.ndarray]) -> Iterator[np.ndarray | None]:
    yield from chunks
    yield None


def louder(samples: np.ndarray, db: float) -> np.ndarray:
    """Louder or softer by ``db``. What would be cut off bends smoothly instead, from 80% of the scale on."""
    if not db:
        return samples
    x = samples * np.float32(10 ** (db / 20))
    high = np.abs(x) > 0.8
    if high.any():
        x[high] = np.sign(x[high]) * (0.8 + 0.2 * np.tanh((np.abs(x[high]) - 0.8) / 0.2))
    return x
