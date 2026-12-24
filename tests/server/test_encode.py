"""Sound formats, piece by piece and whole, decoded again."""
from __future__ import annotations

import io
import struct
import wave

import numpy as np
import pytest
import soundfile

from vivut.server.encode import FORMATS, RATES, Resampler, Unsupported, louder, new_encoder, stretch, wav_head

RATE = 24000
T = np.arange(2 * RATE) / RATE
# Something like a voice: a gliding tone with overtones, in syllables.
VOICE = (0.3 * np.sin(2 * np.pi * (180 * T + 20 * T**2)) + 0.1 * np.sin(2 * np.pi * (900 * T + 60 * T**2))).astype(np.float32)
VOICE *= np.abs(np.sin(2 * np.pi * 2 * T)).astype(np.float32)
READABLE = ("wav", "wav-mulaw", "wav-alaw", "flac", "mp3", "opus")


def pieces(size: int = 5000):
    return [VOICE[i : i + size] for i in range(0, len(VOICE), size)]


def encode(kind: str, rate: int = RATE, whole: bool = False, sound=None) -> list[bytes]:
    encoder = new_encoder(kind, rate, whole=whole)
    try:
        return [encoder.start(), *map(encoder.add, sound or pieces()), encoder.end()]
    finally:
        encoder.close()


def likeness(a: np.ndarray, b: np.ndarray) -> float:
    """The best correlation over all shifts."""
    n = 1 << 17
    c = np.fft.irfft(np.fft.rfft(a, n) * np.conj(np.fft.rfft(b, n)))
    return float(c.max() / np.sqrt(np.sum(a**2) * np.sum(b**2)))


@pytest.mark.parametrize("whole", [False, True])
@pytest.mark.parametrize("kind", READABLE)
def test_what_goes_in_comes_out(kind, whole):
    data = bytearray(b"".join(encode(kind, whole=whole)))
    if kind == "flac" and not whole:  # soundfile reads no FLAC whose length is unknown, so it is written into the head
        assert int.from_bytes(data[18:26], "big") % (1 << 36) == 0
        data[18:26] = (int.from_bytes(data[18:26], "big") + len(VOICE)).to_bytes(8, "big")
    sound, rate = soundfile.read(io.BytesIO(data), dtype="float32")
    sound = sound[:: rate // RATE]
    assert abs(len(sound) - len(VOICE)) < 0.08 * RATE
    assert likeness(sound, VOICE) > 0.99


@pytest.mark.parametrize("kind", [k for k in FORMATS if k not in ("aac", "m4a")])
def test_the_first_piece_is_out_at_once(kind):
    """A piece of 0.4 s of sound makes bytes with sound in them."""
    encoder = new_encoder(kind)
    head, first = encoder.start(), encoder.add(VOICE[: int(0.4 * RATE)])
    encoder.close()
    least = 0.4 * RATE * {"pcm": 2, "wav": 2, "flac": 0.3, "mp3": 0.3, "opus": 0.05}.get(kind, 1) * 0.8
    assert len(first) >= least, (len(head), len(first))


def test_numbers_of_a_wav_head():
    stream, whole = b"".join(encode("wav")), b"".join(encode("wav", whole=True))
    assert stream[44:] == whole[44:] and stream[4:8] == stream[40:44] == b"\xff" * 4
    with wave.open(io.BytesIO(whole)) as w:
        assert (w.getframerate(), w.getnframes(), w.getsampwidth(), w.getnchannels()) == (RATE, len(VOICE), 2, 1)
    assert struct.unpack("<I", whole[4:8])[0] == len(whole) - 8
    odd = wav_head(8000, "mulaw", 3)
    assert struct.unpack("<I", odd[4:8])[0] == len(odd) - 8 + 3 + 1  # an odd number of bytes is filled up


def test_telephone_codes_are_those_of_the_standard():
    numbers = np.arange(-32768, 32768).astype(np.int16)
    for kind, subtype in (("mulaw", "ULAW"), ("alaw", "ALAW")):
        file = io.BytesIO()
        with soundfile.SoundFile(file, "w", 8000, 1, subtype, format="RAW") as f:
            f.write(numbers)
        ours = np.frombuffer(new_encoder(kind, 8000).add(numbers / 32767.0), np.uint8)
        # libsndfile rounds some negative numbers at the edges of A-law to the next code.
        assert np.count_nonzero(ours != np.frombuffer(file.getvalue(), np.uint8)) < 200


@pytest.mark.parametrize("target", [8000, 11025, 11981, 16000, 22050, 24001, 44100, 47999, 48000])  # also odd ones
def test_other_rates(target):
    whole = Resampler(RATE, target)
    whole = np.concatenate([whole.add(VOICE), whole.end()])
    parts, out, at = Resampler(RATE, target), [], 0
    for size in (1, 7, 300, 5000, 1, 20000, 10**6):
        out.append(parts.add(VOICE[at : at + size]))
        at += size
    out = np.concatenate([*out, parts.end()])
    assert len(whole) == len(out) == -(-len(VOICE) * target // RATE)
    assert np.abs(whole - out).max() < 1e-6
    for tone, expected in ((0.8, 1.0), (1.1, 0.0)):  # parts of the highest frequency that the target can have
        frequency = tone * min(target, RATE) / 2
        if frequency < RATE / 2:
            r = Resampler(RATE, target)
            y = np.concatenate([r.add(np.sin(2 * np.pi * frequency * T).astype(np.float32)), r.end()])[target // 4 : -target // 4]
            assert np.sqrt(2 * np.mean(y**2)) == pytest.approx(expected, abs=0.002)


@pytest.mark.parametrize("factor", [0.5, 0.7, 1.5, 2.0])
def test_faster_and_slower_than_the_model(factor):
    whole = np.concatenate(list(stretch(iter([VOICE]), factor)))
    parts = np.concatenate(list(stretch(iter(pieces(1234)), factor)))
    assert len(whole) == pytest.approx(len(VOICE) / factor, abs=0.05 * RATE)
    assert np.array_equal(whole, parts)
    assert np.sqrt(np.mean(whole**2)) == pytest.approx(np.sqrt(np.mean(VOICE**2)), rel=0.15)


def test_louder():
    assert louder(VOICE, 0) is VOICE
    assert np.abs(louder(VOICE, -6.02) - VOICE / 2).max() < 1e-3
    loud = louder(VOICE, 16)
    assert np.abs(loud).max() <= 1 and np.sum(loud**2) > 3 * np.sum(VOICE**2)


@pytest.mark.parametrize(("kind", "rate"), [("mp4", 24000), ("mp3", 23000), ("opus", 44100), ("wav", 4000), ("pcm", 96000)])
def test_what_is_not_possible(kind, rate):
    with pytest.raises(Unsupported):
        new_encoder(kind, rate)


@pytest.mark.parametrize("kind", ["mp3", "opus", "flac"])
def test_all_rates(kind):
    for rate in RATES.get(kind, (8000, 16000, 24000, 44100)):
        sound, found = soundfile.read(io.BytesIO(b"".join(encode(kind, rate, whole=True))))
        assert found in ((rate, 48000) if kind == "opus" else (rate,)) and len(sound) == pytest.approx(len(VOICE) * found / rate, rel=0.1)


@pytest.mark.parametrize("kbps", [32, 64, 128])
def test_bit_rate_of_mp3(kbps):
    encoder = new_encoder("mp3", kbps=kbps)
    size = len(encoder.add(VOICE) + encoder.end())
    assert size * 8 / 2 / 1000 == pytest.approx(kbps, rel=0.1)


@pytest.mark.parametrize("kind", ["aac", "m4a"])
def test_aac(kind):
    av = pytest.importorskip("av")
    data = b"".join(encode(kind, whole=kind == "m4a"))
    with av.open(io.BytesIO(data)) as box:
        sound = np.concatenate([frame.to_ndarray()[0] for frame in box.decode(audio=0)])
        assert box.streams.audio[0].codec_context.sample_rate == RATE
    assert likeness(sound, VOICE) > 0.99


def test_aac_without_its_package(monkeypatch):
    import sys

    monkeypatch.setitem(sys.modules, "av", None)
    with pytest.raises(Unsupported, match="pip install"):
        new_encoder("aac")
