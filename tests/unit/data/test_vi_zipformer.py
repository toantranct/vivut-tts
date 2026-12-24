"""The zipformer recognizer, without its models."""
from __future__ import annotations

import struct
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from data.vi import zipformer


def _message(*fields: tuple[int, int, bytes]) -> bytes:
    return b"".join(bytes([number << 3 | kind]) + value for number, kind, value in fields)


def _text(data: bytes) -> bytes:
    return bytes([len(data)]) + data


def test_tokens_from_both_kinds_of_files(tmp_path):
    words = ["<blk>", "<unk>", "▁DẠ", "NG"]
    pieces = [_message((1, 2, _text(w.encode())), (2, 5, struct.pack("<f", -1.5)), (3, 0, b"\x02")) for w in words]
    trainer = (2, 2, _text(_message((1, 2, _text(b"not a piece")))))
    (tmp_path / "bpe.model").write_bytes(_message(*((1, 2, _text(p)) for p in pieces), trainer))
    assert zipformer.read_tokens(tmp_path) == words
    (tmp_path / "tokens.txt").write_text("<blk> 0\n▁A 1\n", encoding="utf-8")
    assert zipformer.read_tokens(tmp_path) == ["<blk>", "▁A"]


def test_filter_banks_find_the_tone():
    t = np.arange(16000) / 16000
    low, high = (zipformer.fbank(np.sin(2 * np.pi * f * t).astype(np.float32) / 2) for f in (300, 3000))
    assert low.shape == high.shape == (100, 80) and low.dtype == np.float32
    centers = np.linspace(*(1127 * np.log(1 + np.array([20, 7600]) / 700)), 82)[1:-1]
    for x, f in ((low, 300), (high, 3000)):
        assert abs(700 * (np.exp(centers[x[50].argmax()] / 1127) - 1) - f) < 0.08 * f
    silent = zipformer.fbank(np.zeros(4000, np.float32))
    assert np.isfinite(silent).all() and silent.max() < -15


def test_filter_banks_are_those_of_kaldi():
    torch, torchaudio = pytest.importorskip("torch"), pytest.importorskip("torchaudio")
    x = np.random.default_rng(0).normal(0, 0.1, 9000).astype(np.float32)
    theirs = torchaudio.compliance.kaldi.fbank(
        torch.from_numpy(x)[None], num_mel_bins=80, sample_frequency=16000, snip_edges=False, high_freq=-400)
    np.testing.assert_allclose(zipformer.fbank(x), theirs.numpy(), atol=2e-3)


def test_words_of_a_transducer():
    """Frame t of this encoder asks for token t of a list; the decoder counts what it was told."""
    wanted, told = [3, 0, 4, 2, 5, 0], []
    model = zipformer.Zipformer.__new__(zipformer.Zipformer)
    model.tokens = ["<blk>", "<sos>", "<unk>", "▁DẠ", "▁VÂ", "NG"]

    def joiner(_, feed):
        score = np.zeros((1, 6), np.float32)
        score[0, int(feed["encoder_out"][0, 0])] = 5
        return [score]

    def decoder(_, feed):
        told.append(feed["y"][0].tolist())
        return [np.zeros((1, 4), np.float32)]

    frames = np.array(wanted, np.float32)[None, :, None]
    model.encoder = SimpleNamespace(run=lambda _, feed: (frames, None))
    model.joiner, model.decoder = SimpleNamespace(run=joiner), SimpleNamespace(run=decoder)
    assert model(np.zeros(1600, np.float32)) == "Dạ vâng"
    assert told == [[0, 0], [0, 3], [3, 4], [4, 5]]
