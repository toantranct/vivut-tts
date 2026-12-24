"""Speech recognition on the CPU with a zipformer transducer of icefall, exported to ONNX.

The folder needs encoder.int8.onnx, decoder.int8.onnx, joiner.int8.onnx, and tokens.txt or bpe.model.
Only numpy and onnxruntime are used, so nothing else has to be installed.
"""
from __future__ import annotations

from collections.abc import Iterator
from functools import lru_cache
from pathlib import Path

import numpy as np

RATE, LENGTH, SHIFT, FFT, BINS = 16000, 400, 160, 512, 80
BLANK, UNKNOWN = 0, 2
# Subtracted from the score of "no new token". Without it the 68 M model leaves out words: in 600 clips
# 3.9% wrong syllables instead of 3.5%. The 30 M model is the same with and without it.
BLANK_PENALTY = 1.0
# Added on both sides. In 520 answers of one to three syllables, cut 64 ms after the last sound, 5.0% of
# the syllables are wrong with it and 6.0% without. After 0.3 s the model sometimes invents a word.
SILENCE = np.zeros(int(0.1 * RATE), np.float32)


@lru_cache(maxsize=1)
def _mel_banks() -> np.ndarray:
    def mel(f):
        return 1127.0 * np.log(1.0 + np.asarray(f, float) / 700.0)

    edges = np.linspace(mel(20.0), mel(RATE / 2 - 400.0), BINS + 2)
    at = mel(np.arange(FFT // 2) * RATE / FFT)
    up = (at - edges[:-2, None]) / (edges[1:-1] - edges[:-2])[:, None]
    down = (edges[2:, None] - at) / (edges[2:] - edges[1:-1])[:, None]
    return np.maximum(0.0, np.minimum(up, down)).astype(np.float32)


def fbank(x: np.ndarray) -> np.ndarray:
    """The filter banks of Kaldi as icefall uses them: [frames, 80] of samples from -1 to 1."""
    n = (len(x) + SHIFT // 2) // SHIFT
    at = np.arange(n)[:, None] * SHIFT + SHIFT // 2 - LENGTH // 2 + np.arange(LENGTH)
    at = np.where(at < 0, -at - 1, at)
    f = x[np.where(at >= len(x), 2 * len(x) - 1 - at, at)].astype(np.float32)
    f -= f.mean(1, keepdims=True)
    f -= 0.97 * np.concatenate([f[:, :1], f[:, :-1]], 1)
    f *= (0.5 - 0.5 * np.cos(2 * np.pi * np.arange(LENGTH) / (LENGTH - 1))) ** 0.85
    power = np.abs(np.fft.rfft(f, FFT)[:, : FFT // 2]) ** 2
    return np.log(np.maximum(power @ _mel_banks().T, np.finfo(np.float32).eps)).astype(np.float32)


def _fields(data: bytes) -> Iterator[tuple[int, bytes | int]]:
    """(number, value) of the fields of a protobuf message."""
    i = 0

    def varint() -> int:
        nonlocal i
        n = shift = 0
        while True:
            byte = data[i]
            i += 1
            n |= (byte & 127) << shift
            shift += 7
            if byte < 128:
                return n

    while i < len(data):
        key = varint()
        if key & 7 == 0:
            yield key >> 3, varint()
            continue
        size = {1: 8, 5: 4}.get(key & 7) or varint()
        yield key >> 3, data[i : i + size]
        i += size


def read_tokens(folder: Path) -> list[str]:
    if (folder / "tokens.txt").exists():
        lines = (folder / "tokens.txt").read_text(encoding="utf-8").splitlines()
        return [line.rsplit(" ", 1)[0] for line in lines]
    # A sentencepiece model is a list of pieces (field 1), and the text of a piece is its field 1.
    pieces = _fields((folder / "bpe.model").read_bytes())
    return [dict(_fields(piece))[1].decode("utf-8") for number, piece in pieces if number == 1]


class Zipformer:
    def __init__(self, folder: Path, threads: int = 4):
        import onnxruntime as ort

        def load(name: str, n: int):
            options = ort.SessionOptions()
            options.intra_op_num_threads, options.inter_op_num_threads = n, 1
            options.add_session_config_entry("session.intra_op.allow_spinning", "0")
            return ort.InferenceSession(str(folder / f"{name}.int8.onnx"), options,
                                        providers=["CPUExecutionProvider"])

        self.encoder, self.decoder, self.joiner = load("encoder", threads), load("decoder", 1), load("joiner", 1)
        self.tokens = read_tokens(folder)

    @staticmethod
    def is_in(folder: Path) -> bool:
        return (folder / "encoder.int8.onnx").exists()

    def __call__(self, audio: np.ndarray) -> str:
        """The words, without punctuation, numbers written out."""
        x = fbank(np.concatenate([SILENCE, audio, SILENCE]))[None]
        frames, _ = self.encoder.run(None, {"x": x, "x_lens": np.array([x.shape[1]])})
        ids = [BLANK, BLANK]
        state = self.decoder.run(None, {"y": np.array([ids])})[0]
        for t in range(frames.shape[1]):
            score = self.joiner.run(None, {"encoder_out": frames[:, t], "decoder_out": state})[0][0]
            score[BLANK] -= BLANK_PENALTY
            best = int(score.argmax())
            if best not in (BLANK, UNKNOWN):
                ids.append(best)
                state = self.decoder.run(None, {"y": np.array([ids[-2:]])})[0]
        text = "".join(self.tokens[i] for i in ids[2:]).replace("▁", " ").strip().lower()
        return text[:1].upper() + text[1:]
