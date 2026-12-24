r"""Frame-level Vietnamese phoneme and tone recognizers, without a language model.

Two independent models are trained on the pack:

  loss.pt   frozen and differentiable: ``phonetic_loss`` compares what it hears in the
            generated audio with what it hears in the real audio of the same frames
  judge.pt  only for the evaluation (``score_segments``): other input features, another
            architecture, another seed and the other half of the training sentences

Neither model may repair unclear audio from its context, as an ASR model does. Therefore
the two questions are answered by separate streams that see only what they need:

  segments  short windows, all frequencies, but only about +-0.2 s of context: enough for
            the formant transitions of unreleased final stops, too short to guess words
  tones     pitch, periodicity and low-band energy with about +-0.6 s of context, so the
            pitch can be related to the speaker's range. The stream cannot see which
            sounds are spoken, otherwise it learns that "la" is nearly always "là".

Sounds can still be guessed from the rest of their syllable ("không" is far more frequent
than "khôn"); ``guessing`` measures how often that happens. Taking these statistics out of the
training was tried: it lowered the guessing a little, but found fewer wrong codas.

Usage:
    python -m training.vi.recognizer --pack runs/vi/pack --role loss \
        --out runs/vi/recognizer/loss.pt
    python -m training.vi.recognizer --pack runs/vi/pack --role judge \
        --out runs/vi/recognizer/judge.pt
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time
import zlib
from collections.abc import Iterable, Iterator
from itertools import chain, islice
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from torch import nn

from vivut.text.textnorm_vi import BOS_EOS_ID, VI_TOKEN_IDS
from training.config import lr_scale
from training.vi.dataset import prefetch

FS = 24000
HOP = 300  # samples per 80 Hz frame
IGNORE = -100

ONSETS = (
    "b", "ɗ", "z", "ɣ", "x", "h", "k", "l", "m", "n",
    "ŋ", "ɲ", "p", "f", "ɹ", "s", "t", "v", "t̪", "ʧ",
)
NUCLEI = ("iə", "iɛ", "uə", "yə", "aː", "əː", "a", "ə", "ɛ", "e", "i", "o", "ɔ", "u", "y", "ĕ")
CODAS = ("-p", "-t", "-c", "-k", "-m", "-n", "-ŋ", "-ɲ", "-w", "-j")
SEG_CLASSES = ("sil", *ONSETS, "w", *NUCLEI, *CODAS)
TONE_CLASSES = ("ngang", "huyen", "sac", "hoi", "nga", "nang")
N_SEG, N_TONES = len(SEG_CLASSES), len(TONE_CLASSES)

# Rows of the English v0.3 vocabulary that Vietnamese uses too (the rest is in VI_TOKEN_IDS).
_BASE_IDS = {
    "b": 44, "z": 68, "ɣ": 139, "x": 66, "h": 50, "k": 53, "l": 54, "m": 55, "n": 56, "ŋ": 112,
    "ɲ": 114, "p": 58, "f": 48, "ɹ": 123, "s": 61, "t": 62, "v": 64, "ʧ": 133, "w": 65, "a": 43,
    "ə": 83, "ɛ": 86, "e": 47, "i": 51, "o": 57, "ɔ": 76, "u": 63, "y": 67,
}
_PAUSE_IDS = (BOS_EOS_ID, 1, 2, 3, 4, 5, 6, 9, 10, 16)  # BOS/EOS ; : , . ! ? — … and the space
_TONE_CLASS = {  # the checked variants are not separate tones
    "<ngang>": 0, "<huyen>": 1, "<sac>": 2, "<hoi>": 3, "<nga>": 4, "<nang>": 5,
    "<sac_nhap>": 2, "<nang_nhap>": 5,
}
_ID = {**_BASE_IDS, **VI_TOKEN_IDS}


# -- labels -----------------------------------------------------------------------------
def _table(classes: dict[int, int]) -> torch.Tensor:
    out = torch.full((256,), IGNORE, dtype=torch.long)
    for token_id, c in classes.items():
        out[token_id] = c
    return out


_SEG_OF_ID = _table(
    {i: 0 for i in _PAUSE_IDS} | {_ID[s]: c for c, s in enumerate(SEG_CLASSES) if s != "sil"}
)
_TONE_OF_ID = _table({_ID[t]: c for t, c in _TONE_CLASS.items()})
_IS_NUCLEUS = torch.isin(torch.arange(256), torch.tensor([_ID[s] for s in NUCLEI]))
_IS_CODA = torch.isin(torch.arange(256), torch.tensor([_ID[s] for s in CODAS]))


def token_labels(ids: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """Token ids [B, P] -> segment and tone classes [B, P], -100 = no class.

    Tone and stress tokens and symbols that only occur in foreign words have no segment
    class. The nucleus and the coda of a syllable carry the class of the tone token that
    comes right before the nucleus.
    """
    dev = ids.device
    tone = _TONE_OF_ID.to(dev)[ids]
    nucleus, coda = _IS_NUCLEUS.to(dev)[ids], _IS_CODA.to(dev)[ids]
    of_nucleus = torch.where(nucleus, F.pad(tone, (1, -1), value=IGNORE), IGNORE)
    of_coda = torch.where(coda, F.pad(of_nucleus, (1, -1), value=IGNORE), IGNORE)
    return _SEG_OF_ID.to(dev)[ids], torch.maximum(of_nucleus, of_coda)


def _labels(ids: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """``token_labels`` of one sequence."""
    return tuple(y[0].numpy() for y in token_labels(torch.from_numpy(ids.astype(np.int64))[None]))


# -- input views ------------------------------------------------------------------------
def _power(
    wav: torch.Tensor, win: int, n_fft: int, hop: int, bins: int | None = None
) -> torch.Tensor:
    """Power spectra [B, N] -> [B, N / hop, bins]; slice k is centred on hop * (k + 0.5).

    White noise of variance v gives the expected value v in every bin.
    """
    w = torch.hann_window(win, periodic=False, device=wav.device)
    left = (n_fft - hop) // 2
    x = F.pad(wav, (left, n_fft - hop - left))
    x = torch.stft(x, n_fft, hop, win, w, center=False, return_complex=True)[:, :bins]
    return (x.real.square() + x.imag.square()).transpose(1, 2) / w.square().sum()


def _band_matrix(n: int, lo: float, hi: float, n_fft: int, corner: float) -> torch.Tensor:
    """Triangular bands [bins, n], equally wide on the scale log(1 + f / corner)."""
    f = np.arange(n_fft // 2 + 1) * FS / n_fft
    p = corner * np.expm1(np.linspace(np.log1p(lo / corner), np.log1p(hi / corner), n + 2))
    up, down = (f[:, None] - p[:-2]) / (p[1:-1] - p[:-2]), (p[2:] - f[:, None]) / (p[2:] - p[1:-1])
    m = np.maximum(0.0, np.minimum(up, down))
    return torch.from_numpy((m / m.sum(0)).astype(np.float32))


def _comb_matrix(f0: np.ndarray, n_fft: int, top: float = 3000.0) -> torch.Tensor:
    """[bins, len(f0)]: log spectrum -> mean height of the harmonics over the valleys between."""
    m = np.zeros((n_fft // 2 + 1, len(f0)), dtype=np.float32)
    for j, f in enumerate(f0):
        harmonics = np.arange(1, max(2, min(8, int(top / f))) + 1)
        a = harmonics**-0.5 / (harmonics**-0.5).sum()
        for shift, gain in ((0.0, 1.0), (-0.5, -0.5), (0.5, -0.5)):
            pos = (harmonics + shift) * f * n_fft / FS
            i = pos.astype(int)
            np.add.at(m, (i, j), gain * a * (1 - pos + i))
            np.add.at(m, (i + 1, j), gain * a * (pos - i))
    return torch.from_numpy(m)


F0_GRID = 60.0 * 2.0 ** (np.arange(112) / 36)  # 60 to 508 Hz, a third of a semitone apart


# -- layers -----------------------------------------------------------------------------
class ConvBlock(nn.Module):
    def __init__(self, d: int, kernel: int, dilation: int, drop: float) -> None:
        super().__init__()
        pad = dilation * (kernel // 2)
        self.conv = nn.Conv1d(d, d, kernel, padding=pad, dilation=dilation, groups=d)
        self.ff = nn.Sequential(
            nn.LayerNorm(d), nn.Linear(d, 3 * d), nn.GELU(), nn.Dropout(drop), nn.Linear(3 * d, d)
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:  # [B, T, D]
        return x + self.ff(self.conv(x.transpose(1, 2)).transpose(1, 2))


class AttentionBlock(nn.Module):
    """Self-attention that reaches only ``reach`` frames to each side."""

    def __init__(self, d: int, heads: int, reach: int, drop: float) -> None:
        super().__init__()
        self.heads, self.reach = heads, reach
        self.bias = nn.Parameter(torch.zeros(heads, 2 * reach + 1))
        self.norm = nn.LayerNorm(d)
        self.qkv, self.out = nn.Linear(d, 3 * d), nn.Linear(d, d)
        self.ff = nn.Sequential(
            nn.LayerNorm(d), nn.Linear(d, 3 * d), nn.GELU(), nn.Dropout(drop), nn.Linear(3 * d, d)
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:  # [B, T, D]
        b, t, d = x.shape
        at = torch.arange(t, device=x.device)
        rel = at[None] - at[:, None]
        mask = self.bias[:, rel.clamp(-self.reach, self.reach) + self.reach]
        mask = mask.masked_fill(rel.abs() > self.reach, float("-inf")).to(x.dtype)
        q, k, v = self.qkv(self.norm(x)).view(b, t, 3, self.heads, -1).permute(2, 0, 3, 1, 4)
        y = F.scaled_dot_product_attention(q, k, v, attn_mask=mask[None])
        x = x + self.out(y.transpose(1, 2).reshape(b, t, d))
        return x + self.ff(x)


# -- the loss model: log-mel + harmonic comb, dilated convolutions ------------------------
class MelConvSegments(nn.Module):
    def __init__(self, d: int = 256, drop: float = 0.1) -> None:
        super().__init__()
        self.register_buffer("bands", _band_matrix(64, 60, 11000, 1024, 700.0), persistent=False)
        self.stem = nn.Sequential(
            nn.Conv2d(2, 32, (3, 5), (1, 2), (1, 2)), nn.GELU(),
            nn.Conv2d(32, 64, 3, (1, 2), 1), nn.GELU(),
        )
        self.proj = nn.Linear(64 * 16, d)
        self.blocks = nn.Sequential(*(ConvBlock(d, 7, k, drop) for k in (1, 1, 2, 1)))
        self.head = nn.Sequential(nn.LayerNorm(d), nn.Linear(d, N_SEG))

    @torch.autocast("cuda", enabled=False)
    def features(self, wav: torch.Tensor) -> torch.Tensor:  # [B, T, 2 windows, bands]
        x = torch.log(_power(wav, 480, 1024, HOP // 2) @ self.bands + 1e-6)
        return ((x + 8.0) / 3.5).unflatten(1, (-1, 2))

    def forward(self, wav: torch.Tensor) -> torch.Tensor:
        x = self.stem(self.features(wav).transpose(1, 2))
        return self.head(self.blocks(self.proj(x.transpose(1, 2).flatten(2))))


class CombConvTones(nn.Module):
    def __init__(self, d: int = 160, drop: float = 0.1) -> None:
        super().__init__()
        self.register_buffer("comb", _comb_matrix(F0_GRID, 4096)[:576], persistent=False)
        self.register_buffer("low", _band_matrix(1, 60, 1500, 256, 1e5), persistent=False)
        self.proj = nn.Linear(2 * len(F0_GRID) + 3, d)
        self.blocks = nn.Sequential(*(ConvBlock(d, 7, k, drop) for k in (1, 2, 4, 8, 1, 1)))
        self.head = nn.Sequential(nn.LayerNorm(d), nn.Linear(d, N_TONES))

    @torch.autocast("cuda", enabled=False)
    def features(self, wav: torch.Tensor) -> torch.Tensor:  # [B, T, 2 * pitches + 3]
        long, short = (
            torch.log(_power(wav, win, 4096, HOP, 576) + 1e-6) @ self.comb / 4.0
            for win in (2048, 1200)
        )
        # Three 10 ms windows per frame show the irregular pulses and closures of ngã and nặng.
        energy = torch.log(_power(wav, 240, 256, HOP // 3) @ self.low + 1e-6)
        return torch.cat([long, short, ((energy + 5.0) / 3.0).view(*long.shape[:2], 3)], -1)

    def forward(self, wav: torch.Tensor) -> torch.Tensor:
        return self.head(self.blocks(self.proj(self.features(wav))))


# -- the judge: adaptive gain + autocorrelation, 2-D convolutions and local attention -------
class ResBlock2d(nn.Module):
    def __init__(self, c_in: int, c: int) -> None:
        super().__init__()
        self.conv1 = nn.Conv2d(c_in, c, 3, (1, 2), 1, bias=False)
        self.conv2 = nn.Conv2d(c, c, 3, 1, 1, bias=False)
        self.skip = nn.Conv2d(c_in, c, 1, (1, 2), bias=False)
        self.bn1, self.bn2 = nn.BatchNorm2d(c), nn.BatchNorm2d(c)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        y = self.bn2(self.conv2(F.relu(self.bn1(self.conv1(x)))))
        return F.relu(y + self.skip(x))


class PcenAttentionSegments(nn.Module):
    def __init__(self, d: int = 192, drop: float = 0.1) -> None:
        super().__init__()
        self.register_buffer("bands", _band_matrix(48, 80, 10000, 512, 230.0), persistent=False)
        self.stem = nn.Sequential(ResBlock2d(3, 32), ResBlock2d(32, 64), ResBlock2d(64, 96))
        self.proj = nn.Sequential(nn.Linear(96 * 6, d), nn.Dropout(drop))
        self.blocks = nn.Sequential(*(AttentionBlock(d, 4, 7, drop) for _ in range(2)))
        self.head = nn.Sequential(nn.LayerNorm(d), nn.Linear(d, N_SEG))

    @torch.autocast("cuda", enabled=False)
    def features(self, wav: torch.Tensor) -> torch.Tensor:  # [B, T, 3 windows, bands]
        x = _power(wav, 320, 512, HOP // 3) @ self.bands
        # Per-channel energy normalization: each band relative to its own mean over 0.5 s.
        mean = F.avg_pool1d(x.transpose(1, 2), 121, 1, 60, count_include_pad=False).transpose(1, 2)
        return ((x / (mean + 1e-6) ** 0.95 + 1.0).sqrt() - 1.0).unflatten(1, (-1, 3))

    def forward(self, wav: torch.Tensor) -> torch.Tensor:
        x = self.stem(self.features(wav).transpose(1, 2))
        return self.head(self.blocks(self.proj(x.transpose(1, 2).flatten(2))))


class AcfAttentionTones(nn.Module):
    def __init__(self, d: int = 128, drop: float = 0.1) -> None:
        super().__init__()
        f = torch.arange(256) * FS / 4096
        lags = torch.from_numpy((1.0 / F0_GRID).astype(np.float32))
        taper = torch.clamp((1500 - f) / 600, 0, 1) * torch.clamp((f - 40) / 40, 0, 1)
        self.register_buffer("taper", taper, persistent=False)
        self.register_buffer("cosines", torch.cos(2 * np.pi * f[:, None] * lags), persistent=False)
        self.conv = nn.Sequential(
            nn.Conv1d(len(F0_GRID) + 2, d, 5, 1, 2), nn.GELU(),
            nn.Conv1d(d, d, 5, 1, 2), nn.Dropout(drop),
        )
        self.blocks = nn.Sequential(*(AttentionBlock(d, 4, 15, drop) for _ in range(3)))
        self.head = nn.Sequential(nn.LayerNorm(d), nn.Linear(d, N_TONES))

    @torch.autocast("cuda", enabled=False)
    def features(self, wav: torch.Tensor) -> torch.Tensor:  # [B, T, lags + 2]
        # Autocorrelation of the compressed low band; compression evens out the formants.
        x = _power(wav, 1440, 4096, HOP, 256) * self.taper
        level = torch.log(x.mean(-1, keepdim=True) + 1e-7)
        x = (x + 1e-9) ** 0.3
        acf = x @ self.cosines / x.sum(-1, keepdim=True)
        rough = torch.log(_power(wav, 160, 256, HOP // 3, 16).mean(-1) + 1e-6)
        rough = rough.unflatten(1, (-1, 3)).std(-1, keepdim=True)
        return torch.cat([4.0 * acf, (level + 6.0) / 3.0, rough], -1)

    def forward(self, wav: torch.Tensor) -> torch.Tensor:
        return self.head(self.blocks(self.conv(self.features(wav).transpose(1, 2)).transpose(1, 2)))


class PhoneRecognizer(nn.Module):
    """wav [B, T * 300] in [-1, 1], 24 kHz -> (segment logits, tone logits) [B, T, classes]."""

    def __init__(self, role: str = "loss") -> None:
        super().__init__()
        self.role = role
        if role == "loss":
            self.segments, self.tones = MelConvSegments(), CombConvTones()
        else:
            self.segments, self.tones = PcenAttentionSegments(), AcfAttentionTones()

    def forward(self, wav: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        return self.segments(wav), self.tones(wav)


# -- frame labels -----------------------------------------------------------------------
def _runs(lab: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """Position of each frame [B, T] in its run of equal labels, and the length of the run."""
    t = torch.arange(lab.shape[1], device=lab.device).expand_as(lab)
    new = F.pad(lab[:, 1:] != lab[:, :-1], (1, 0), value=True)
    start = torch.where(new, t, 0).cummax(1).values
    last = torch.where(F.pad(new[:, 1:], (0, 1), value=True), t, lab.shape[1])
    end = last.flip(1).cummin(1).values.flip(1)
    return t - start, end - start + 1


def clean_labels(lab: torch.Tensor, pauses: bool = False) -> tuple[torch.Tensor, torch.Tensor]:
    """Drop frames without a clear identity; also returns weights that sum to 1 per segment.

    The first and the last frame of a segment belong half to its neighbour (segments of one
    or two frames are kept). A "pause" (class 0) below four frames is only the mandatory
    frame of a word boundary: nothing was silent there.
    """
    pos, n = _runs(lab)
    drop = (n > 2) & ((pos == 0) | (pos == n - 1))
    if pauses:
        drop |= (lab == 0) & (n < 4)
    lab = torch.where(drop, IGNORE, lab)
    weight = 1.0 / torch.where(n > 2, n - 2, n)
    return lab, weight * (lab != IGNORE)


# -- data -------------------------------------------------------------------------------
def half_of(clip_id: str) -> str:
    """The model that is trained on a clip of the train split: "loss" or "judge".

    The other one has never seen its sentence: the halves are split by sentence, because a
    sentence can be read by several voices. No model is trained on val and test clips.
    """
    return ("loss", "judge")[zlib.crc32(clip_id.split("-", 1)[-1].encode()) % 2]


class Pack:
    """Training crops from one half of the sentences; the val clips as a whole."""

    def __init__(self, root: str | Path, role: str) -> None:
        root = Path(root)
        with (root / "clips.jsonl").open(encoding="utf-8") as f:
            self.clips = [json.loads(line) for line in f if line.strip()]
        self.audio = np.load(root / "audio.npy", mmap_mode="r")
        self.tokens, self.durs = np.load(root / "tokens.npy"), np.load(root / "durs.npy")
        labels = np.stack(_labels(self.tokens)).astype(np.int16)
        self.frames = np.repeat(labels, self.durs, axis=1)
        train = [c for c in self.clips if c["split"] == "train" and half_of(c["id"]) == role]
        self.off, self.n = (np.array([c[k] for c in train]) for k in ("frame_off", "n_frames"))
        self.val = [c for c in self.clips if c["split"] == "val"]
        # Log-frequencies of the tones, relative to equally frequent ones. Added to the logits
        # during the training only: otherwise a doubtful ngã is called ngang, which is five times
        # as frequent.
        tones = _TONE_OF_ID[torch.from_numpy(self.tokens.astype(np.int64))]
        count = torch.bincount(tones[tones >= 0], minlength=N_TONES) + 1
        self.tone_offsets = torch.log(count / count.sum() * N_TONES)

    def crops(self, rng: np.random.Generator, batch: int, n: int) -> tuple[np.ndarray, np.ndarray]:
        """Audio [B, n * 300] and for each frame the segment and the tone [2, B, n]."""
        cum = np.cumsum(self.n)
        idx = np.searchsorted(cum, rng.random(batch) * cum[-1], side="right")
        start = (rng.random(batch) * np.maximum(self.n[idx] - n + 1, 1)).astype(np.int64)
        wav = np.zeros((batch, n * HOP), dtype=np.int16)
        frames = np.full((2, batch, n), IGNORE, dtype=np.int64)
        for b, (a, k) in enumerate(zip(self.off[idx] + start, np.minimum(self.n[idx] - start, n))):
            wav[b, : k * HOP] = self.audio[a * HOP : (a + k) * HOP]
            frames[:, b, :k] = self.frames[:, a : a + k]
        return wav, frames

    def clip(self, c: dict) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """(audio, ids, durations) of a whole clip."""
        a, n = c["frame_off"] * HOP, c["n_frames"] * HOP
        tok = slice(c["tok_off"], c["tok_off"] + c["n_tok"])
        return self.audio[a : a + n].astype(np.float32) / 32768.0, self.tokens[tok], self.durs[tok]


def augment(wav: torch.Tensor, copies: int = 1) -> torch.Tensor:
    """Random equalizer, band limit, coloured noise and level per clip [B, N]: what a recognizer
    has to ignore in order to judge the speech and not the recording.

    With ``copies``, the batch holds that many versions of the same clips one after the other,
    and all versions of a clip get the same recording.
    """
    b, n = len(wav) // copies, wav.shape[1]

    def draw(lo: float, hi: float) -> torch.Tensor:
        return lo + (hi - lo) * torch.rand(b, 1, device=wav.device)

    f = torch.linspace(0, FS / 2, n // 2 + 1, device=wav.device)
    axis = 8.99 * torch.log1p(f / 700) / float(np.log1p(FS / 2 / 700))
    i, r = axis.long(), axis.frac()
    points = torch.randn(b, 10, device=wav.device) * draw(0, 6)
    db = points[:, i] * (1 - r) + points[:, i + 1] * r
    cut = draw(3500, 24000)
    db = db - 36 * torch.log2(f.clamp(min=1) / cut).clamp(min=0)
    noise = torch.fft.rfft(torch.randn(b, n, device=wav.device)) * (f + 50) ** -draw(0, 1)
    noise = torch.fft.irfft(noise, n)
    noise = noise / noise.std(1, keepdim=True) * 10 ** (-draw(10, 50) / 20)
    level = 10 ** (draw(-12, 6) / 20)
    equalizer, noise, level = (x.repeat(copies, 1) for x in (10 ** (db / 20), noise, level))
    out = torch.fft.irfft(torch.fft.rfft(wav) * equalizer, n)
    return (out + noise * wav.detach().std(1, keepdim=True)) * level


# -- the training loss ------------------------------------------------------------------
def phonetic_loss(
    model: PhoneRecognizer,
    fake: torch.Tensor,
    real: torch.Tensor,
    seg: torch.Tensor,
    tone: torch.Tensor,
) -> dict[str, torch.Tensor]:
    """How much less clearly the sounds and the tones of ``real`` are heard in ``fake``.

    Audio [B, T * 300], frame labels [B, T] (``token_labels`` gathered per frame, -100 =
    ignore). KL divergence of the posteriors from those of the real audio. Every segment
    counts the same, however short, times the probability that the model gives the label
    in the real audio: misread or misaligned segments and southern hỏi/ngã do not count.
    Both signals get the same random recording, so that no faint pattern can fool the model.
    """
    fake, real = augment(torch.cat([fake, real]), copies=2).chunk(2)
    with torch.no_grad():
        heard = [z.log_softmax(-1) for z in model(real)]
    out = {}
    for name, z, ref, lab in zip(("seg", "tone"), model(fake), heard, (seg, tone)):
        lab, weight = clean_labels(lab, pauses=name == "seg")
        weight = weight * ref.gather(-1, lab.clamp(min=0)[..., None])[..., 0].exp()
        kl = F.kl_div(z.log_softmax(-1), ref, reduction="none", log_target=True).sum(-1)
        out[name] = (weight * kl).sum() / weight.sum().clamp(min=1.0)
    return out


# -- scoring ----------------------------------------------------------------------------
def score_segments(model: PhoneRecognizer, wav, ids, durs) -> list[dict]:
    """What the model hears in every Vietnamese syllable of a clip, against what was intended.

    ``wav`` [N] at 24 kHz in [-1, 1], ``ids`` and ``durs`` [P] as in the pack (BOS/EOS included,
    80 Hz frames; durations of 0 are allowed). One row per onset, glide, nucleus, coda and tone::

        {"syllable": 3, "token": 17, "role": "coda", "target": "-n", "pred": "-ŋ",
         "p": 0.21, "post": array of the probabilities of all classes}

    ``token`` is the index into ids, ``p`` the probability of the target. The classes are
    SEG_CLASSES, for tones TONE_CLASSES. The posterior is averaged over the segment without its
    first and last frame, for a tone over the nucleus and the coda. Words without a tone token
    (foreign ones) have no rows.
    """
    return next(score_clips(model, [(wav, ids, durs)]))


def score_clips(
    model: PhoneRecognizer, clips: Iterable[tuple], max_frames: int = 8000, ahead: int = 512
) -> Iterator[list[dict]]:
    """``score_segments`` for many clips (wav, ids, durs), batched; yields in the input order.

    A batch has at most ``max_frames`` frames (or one clip). Clips are read ``ahead`` at a time
    and batched by length, so ``clips`` can be a generator over a whole pack.
    """
    clips = iter(clips)
    while part := list(islice(clips, ahead)):
        frames = [int(np.sum(durs)) for _, _, durs in part]
        rows: list[list[dict]] = [[] for _ in part]
        batch: list[int] = []
        for i in sorted(range(len(part)), key=frames.__getitem__, reverse=True):
            if batch and frames[batch[0]] * (len(batch) + 1) > max_frames:
                _score_batch(model, part, frames, batch, rows)
                batch = []
            batch.append(i)
        _score_batch(model, part, frames, batch, rows)
        yield from rows


@torch.no_grad()
def _score_batch(model, part: list[tuple], frames: list[int], batch: list[int], rows: list) -> None:
    wav = np.zeros((len(batch), frames[batch[0]] * HOP), dtype=np.float32)  # the longest is first
    for x, i in zip(wav, batch):
        y = np.asarray(part[i][0], dtype=np.float32)[: frames[i] * HOP]
        x[: len(y)] = y
    logits = model(torch.from_numpy(wav).to(next(model.parameters()).device))
    # Sums over the frames up to each boundary give the mean of any segment at once.
    seg_sum, tone_sum = (
        F.pad(z.double().softmax(-1).cumsum(1), (0, 0, 1, 0)).cpu().numpy() for z in logits
    )
    for i, seg_i, tone_i in zip(batch, seg_sum, tone_sum):
        rows[i] = _segment_rows(np.asarray(part[i][1]), np.asarray(part[i][2]), seg_i, tone_i)


def _segment_rows(
    ids: np.ndarray, durs: np.ndarray, seg_sum: np.ndarray, tone_sum: np.ndarray
) -> list[dict]:
    """Rows of one clip; ``*_sum`` [frames + 1, classes] are cumulative posteriors."""
    ends = np.cumsum(durs, dtype=np.int64)
    seg, tone = _labels(ids)
    names = [SEG_CLASSES[c] if c >= 0 else "" for c in seg]
    parts = []  # (syllable, role, first token, last token)
    nuclei = [j for j in np.flatnonzero(tone >= 0) if names[j] in NUCLEI]
    for k, j in enumerate(nuclei):  # token j - 1 is the tone
        glide, coda = names[j - 2] == "w", int(tone[j + 1] >= 0)
        onset = j - 2 - glide
        parts += [(k, "onset", onset, onset)] * (names[onset] in ONSETS)
        parts += [(k, "glide", j - 2, j - 2)] * glide
        parts += [(k, "nucleus", j, j)] + [(k, "coda", j + 1, j + 1)] * coda
        parts += [(k, "tone", j, j + coda)]
    rows = []
    for syllable, role, first, last in parts:
        total, classes, lab = (
            (tone_sum, TONE_CLASSES, tone) if role == "tone" else (seg_sum, SEG_CLASSES, seg)
        )
        a, b = ends[first] - durs[first], ends[last]
        if b - a > 2:
            a, b = a + 1, b - 1
        elif b == a:  # the sound got no time at all: judge the place where it should be
            a = min(a, ends[-1] - 1)
            b = a + 1
        post = ((total[b] - total[a]) / (b - a)).astype(np.float32)
        target = lab[first]
        rows.append(
            {"syllable": syllable, "token": int(first), "role": role, "target": classes[target],
             "pred": classes[int(post.argmax())], "p": float(post[target]), "post": post}
        )
    return rows


def accuracy(rows: list[dict]) -> dict[str, float]:
    """Share of the segments of each role whose most likely class is the intended one."""
    hits: dict[str, list[bool]] = {r: [] for r in ("onset", "glide", "nucleus", "coda", "tone")}
    for r in rows:
        hits[r["role"]].append(r["pred"] == r["target"])
    return {r: float(np.mean(h)) for r, h in hits.items() if h}


def flatten_pitch(wav: np.ndarray) -> np.ndarray:
    """The same speech on one constant pitch (WORLD vocoder): all tones become level."""
    import pyworld

    x = wav.astype(np.float64)
    f0, t = pyworld.harvest(x, FS, f0_floor=60.0, f0_ceil=600.0)
    voiced = f0 > 0
    if not voiced.any():
        return wav
    flat = np.where(voiced, np.exp(np.log(f0[voiced]).mean()), 0.0)
    y = pyworld.synthesize(flat, pyworld.cheaptrick(x, f0, t, FS), pyworld.d4c(x, f0, t, FS), FS)
    return y[: len(x)].astype(np.float32)


def guessing(model: PhoneRecognizer, clips: list[tuple]) -> dict[str, float]:
    """Share of the sounds that are still "recognized" when they cannot be heard: these are guesses.

    Clips are (wav, ids, durs). Every onset is replaced by noise together with the start of the
    vowel, every coda together with its end. The noise has the spectrum of the clip: silence would
    be too easy, the models just hear a pause. The tones are scored on a flat pitch, without
    ngang, which is flat.
    """
    hits: dict[str, list[bool]] = {"onset": [], "coda": [], "tone": []}
    rng = np.random.default_rng(0)
    for wav, ids, durs in clips:
        spectrum = np.fft.rfft(wav)
        phase = np.exp(2j * np.pi * rng.random(len(spectrum)))
        noise = np.fft.irfft(np.abs(spectrum) * phase, len(wav))
        ends = np.cumsum(durs.astype(np.int64))
        names = [SEG_CLASSES[c] if c > 0 else "" for c in _labels(ids)[0]]
        heard = {"tone": flatten_pitch(wav)}
        for role, sounds, before, after in (("onset", ONSETS, 1, 3), ("coda", CODAS, 3, 0)):
            heard[role] = wav.copy()
            for j in np.flatnonzero(np.isin(names, sounds)):
                hide = slice(max(ends[j] - durs[j] - before, 0) * HOP, (ends[j] + after) * HOP)
                heard[role][hide] = noise[hide]
        for role, x in heard.items():
            hits[role] += [
                r["pred"] == r["target"]
                for r in score_segments(model, x, ids, durs)
                if r["role"] == role and r["target"] != "ngang"
            ]
    return {r: float(np.mean(h)) for r, h in hits.items() if h}


# -- files ------------------------------------------------------------------------------
def load_recognizer(path: str | Path, device: str | torch.device = "cpu") -> PhoneRecognizer:
    """A trained model in eval mode, frozen, float32."""
    ck = torch.load(path, map_location="cpu", weights_only=True)
    model = PhoneRecognizer(ck["role"])
    model.load_state_dict(ck["state_dict"])
    return model.to(device).float().eval().requires_grad_(False)


# -- training ---------------------------------------------------------------------------
def _frame_loss(
    logits: torch.Tensor, lab: torch.Tensor, pauses: bool, smoothing: float
) -> torch.Tensor:
    lab, weight = clean_labels(lab, pauses)
    ce = F.cross_entropy(
        logits.flatten(0, 1), lab.flatten(),
        reduction="none", ignore_index=IGNORE, label_smoothing=smoothing,
    )
    return (ce * weight.flatten()).sum() / weight.sum().clamp(min=1.0)


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Train a Vietnamese phoneme and tone recognizer")
    ap.add_argument("--pack", required=True)
    ap.add_argument("--role", choices=["loss", "judge"], required=True)
    ap.add_argument("--out", required=True, help="Model file")
    ap.add_argument("--steps", type=int, default=16000)
    ap.add_argument("--batch-size", type=int, default=64)
    ap.add_argument("--crop-frames", type=int, default=128)
    ap.add_argument("--lr", type=float, default=2e-3)
    ap.add_argument("--max-minutes", type=float, default=0.0, help="Stop after this time")
    ap.add_argument("--eval-every", type=int, default=2000,
                    help="Also saves <out>.state, from which the same command continues")
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    args = ap.parse_args(argv)

    t0 = time.perf_counter()
    seed = {"loss": 1, "judge": 2}[args.role]
    torch.manual_seed(seed)
    device = torch.device(args.device)
    out, state_path = Path(args.out), Path(f"{args.out}.state")
    out.parent.mkdir(parents=True, exist_ok=True)
    pack = Pack(args.pack, args.role)
    model = PhoneRecognizer(args.role).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, betas=(0.9, 0.98), weight_decay=0.02)
    start = 0
    if state_path.exists():
        state = torch.load(state_path, map_location=device, weights_only=True)
        model.load_state_dict(state["model"])
        opt.load_state_dict(state["opt"])
        start = state["step"]
    print(
        f"[{args.role}] {sum(p.numel() for p in model.parameters()):,} params, {len(pack.n)} "
        f"training clips ({pack.n.sum() / 80 / 3600:.2f} h), {len(pack.val)} val clips, "
        f"from step {start}",
        flush=True,
    )

    def report(title: str, values: dict[str, float]) -> None:
        text = " ".join(f"{k}={v:.3f}" for k, v in values.items())
        print(f"[{title}] {text} ({time.perf_counter() - t0:.0f} s)", flush=True)

    def validate() -> dict[str, float]:
        model.eval()
        rows = score_clips(model, (pack.clip(c) for c in pack.val))
        result = accuracy(list(chain.from_iterable(rows)))
        model.train()
        return result

    def make(step: int) -> tuple[np.ndarray, np.ndarray]:
        return pack.crops(np.random.default_rng([seed, step]), args.batch_size, args.crop_frames)

    tone_offsets = pack.tone_offsets.to(device)
    model.train()
    for step, batch in prefetch(make, start, args.steps):
        wav, (seg, tone) = (torch.from_numpy(x).to(device) for x in batch)
        for group in opt.param_groups:
            group["lr"] = args.lr * lr_scale(step, args.steps, args.steps // 20, 0.01)
        with torch.autocast("cuda", torch.bfloat16, enabled=device.type == "cuda"):
            seg_logits, tone_logits = model(augment(wav.float() / 32768.0))
        seg_loss = _frame_loss(seg_logits.float(), seg, True, smoothing=0.05)
        tone_loss = _frame_loss(tone_logits.float() + tone_offsets, tone, False, smoothing=0.0)
        opt.zero_grad(set_to_none=True)
        (seg_loss + tone_loss).backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        done = step + 1
        late = args.max_minutes and time.perf_counter() - t0 > args.max_minutes * 60
        if done == args.steps or not (late or done % args.eval_every == 0):
            continue
        part = state_path.with_suffix(".part")
        torch.save({"model": model.state_dict(), "opt": opt.state_dict(), "step": done}, part)
        os.replace(part, state_path)  # a crash never leaves half a file
        if late:
            print(f"[budget] step {done} of {args.steps}: run the command again", flush=True)
            return 0
        losses = {"seg_loss": seg_loss.item(), "tone_loss": tone_loss.item()}
        report(f"step {done}", losses | validate())

    accuracies = validate()
    report("val", accuracies)
    model.eval()
    guesses = guessing(model, [pack.clip(c) for c in pack.val[:: max(1, len(pack.val) // 48)]])
    report("guessed although inaudible", guesses)
    torch.save(
        {"format": 1, "role": args.role, "steps": args.steps, "state_dict": model.state_dict(),
         "accuracy": accuracies, "guesses": guesses},
        out,
    )
    state_path.unlink(missing_ok=True)
    print(f"[done] {out} ({time.perf_counter() - t0:.0f} s)", flush=True)
    return 0


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8")
    raise SystemExit(main())
