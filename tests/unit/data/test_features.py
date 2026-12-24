# From Chotu-TTS v0.3, Copyright 2026 KingNish, Apache License 2.0; changed for ViVút.
from __future__ import annotations

import sys
import wave
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[3]
DATA = ROOT / "data"


def _write_wav(path: Path, samples: np.ndarray, sr: int = 24000) -> None:
    pcm = (np.clip(samples, -1, 1) * 32767).astype(np.int16)
    with wave.open(str(path), "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(sr)
        wf.writeframes(pcm.tobytes())


def _tone(seconds: float = 1.0, f: float = 140.0, sr: int = 24000) -> np.ndarray:
    t = np.arange(int(seconds * sr)) / sr
    return (0.3 * np.sin(2 * np.pi * f * t)).astype(np.float32)


def test_extract_80hz_features_shapes():
    sys.path.insert(0, str(DATA))
    try:
        from features import compute_log_energy_80hz, extract_80hz_features, n_frames_80hz

        wav = _tone(0.5)
        t80 = n_frames_80hz(len(wav))
        feats = extract_80hz_features(wav, t80)
        assert feats["mcep"].shape == (t80, 48)
        assert feats["bap"].shape == (t80, 5)
        assert feats["log_f0"].shape == (t80,)
        assert feats["voicing"].shape == (t80,)
        for v in feats.values():
            assert np.isfinite(v).all()
        le = compute_log_energy_80hz(wav, t80)
        assert le.shape == (t80,)
        assert np.isfinite(le).all()
    finally:
        sys.path.pop(0)


def test_features_deterministic():
    sys.path.insert(0, str(DATA))
    try:
        from features import extract_80hz_features, n_frames_80hz

        wav = _tone(0.3)
        t80 = n_frames_80hz(len(wav))
        a = extract_80hz_features(wav, t80)
        b = extract_80hz_features(wav, t80)
        for key in a:
            np.testing.assert_array_equal(a[key], b[key])
    finally:
        sys.path.pop(0)
