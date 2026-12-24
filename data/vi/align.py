"""Phoneme durations for the Vietnamese corpus, from an aligner trained on the corpus itself.

1. A small HMM with neural means: every sound has up to three targets, predicted from the token
   and the voice, trained with the forward-sum loss over all monotonic alignments. It has to
   explain every frame, so its boundaries fall where the spectrum changes.
2. A frame classifier trained on that alignment, whose posteriors drive a second search (hybrid
   NN-HMM). It hears some context and puts back sounds that a neighbour has swallowed. It also
   gives every clip a confidence: how well its worst syllable was recognized. Where the sound
   itself leaves the boundary open, the usual durations of each voice decide.

Rules of the result:

* Tone tokens and English stress marks have no sound: they are left out of the search and get
  one frame from the sound that follows them.
* A gap between words gets exactly one frame, the one its neighbours explain worst. It is longer
  only inside a real pause, so it cannot eat stop closures.
* Punctuation follows the audio, because the teacher often reads through a comma: a mark without
  a pause becomes a space, a clear pause at a space becomes a comma.

Runs on the CPU. The aligner is trained on a part of the corpus, saved as aligner.pt and then
applied to all clips. Start the same command again after an interruption or when clips have
changed: finished rows are kept, only new or changed clips are aligned. Clips that QC rejected
(qc.jsonl next to the metadata) are left out, clips that cannot be aligned are counted.
Usage (from the repo root):
    python -m data.vi.align --meta runs/vi/audio/metadata.jsonl
"""
from __future__ import annotations

import argparse
import json
import math
import time
import zlib
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numba
import numpy as np
import soundfile as sf
import torch
import torch.nn as nn
import torch.nn.functional as F

from vivut.text.textnorm_vi import _PUNCT, _WORD, TONE_TOKENS, tokenize_ipa
from data.features import FS, HOP_80HZ, n_frames_80hz
from data.vi.synthesize_vieneu import open_append, read_jsonl, write_jsonl

BOS, EOS, SIL = "<bos>", "<eos>", "<sil>"
MUTE = frozenset(TONE_TOKENS) | {"ˈ", "ˌ"}
GAP = frozenset(_PUNCT) | {" ", BOS, EOS}
VOWELS = frozenset("aəɛeioɔuyæɑɜɪʊʌɐᵊᵻAIOWY") | {"aː", "əː", "iə", "iɛ", "uə", "yə", "ĕ"}
FINAL_STOPS = frozenset({"-p", "-t", "-c", "-k"})
STOPS = FINAL_STOPS | {"p", "t", "t̪", "k", "c", "ʧ"}
VOICELESS = STOPS | {"s", "ʃ", "x", "f", "θ"}
NASALS = frozenset({"m", "n", "ŋ", "ɲ", "-m", "-n", "-ŋ", "-ɲ"})
OBSTRUENTS = VOICELESS | {"h", "b", "ɗ", "d", "ɡ", "ɣ", "v", "ð", "z", "ʒ", "ʤ", "T"}

STATES = 3
FLOOR = 60.0  # nats below the best state of a frame at which a likelihood is cut off
# Frames of 12.5 ms. Closures last up to about 10 frames, real pauses 12 and more.
PAUSE_AT_SPACE, PAUSE_AT_MARK = 12, 7
CLOSURE = 4  # frames of a silence that belong to the stop next to it
PAUSE_DB = 28.0  # below the loud part of the clip
# Nats per frame for the four entries of sound_costs, in the HMM and in the hybrid search.
HMM_ANCHOR, HYBRID_ANCHOR = (10.0, 10.0, 10.0, 10.0), (2.0, 2.0, 2.0, 16.0)
N_MEL, N_CEP, N_FFT, WIN = 80, 24, 1024, 600
CONTEXT = 4  # frames on each side that the classifier sees
TRAIN_CLIPS = 8000
LONGEST = 64  # frames of one sound
LENGTH_WEIGHT = 1.0  # of the duration prior against the posteriors of the classifier


# -- text ------------------------------------------------------------------------------------
def plan_units(tokens: list[str]) -> list[tuple[int, int, bool]]:
    """Group tokens (BOS/EOS included) into units with a sound: [(first, last, is_gap)].

    Mute tokens join the next sound; neighbouring gap tokens ("." and EOS) form one unit.
    """
    units: list[tuple[int, int, bool]] = []
    first = 0
    for i, tok in enumerate(tokens):
        if tok in MUTE and tokens[i + 1] not in GAP:
            continue
        gap = tok in GAP
        if units and (tok in MUTE or (gap and units[-1][2])):  # a stray mark joins the last sound
            units[-1] = (units[-1][0], i, units[-1][2])
        else:
            units.append((first, i, gap))
        first = i + 1
    return units


def unit_sounds(tokens: list[str], units: list[tuple[int, int, bool]]) -> list[str]:
    """The sound of each unit; BOS, EOS and SIL for the silent ones."""
    out = [
        SIL if gap else next(t for t in reversed(tokens[first : last + 1]) if t not in MUTE)
        for first, last, gap in units
    ]
    return [BOS, *out[1:-1], EOS]


def sound_costs(tok: str) -> tuple[float, float, float, float]:
    """How little a token should own a frame that is quiet / voiced / loud but voiceless / open
    like a vowel.

    Without this anchor the flat start is ambiguous: any vowel can learn to end in the closure
    of the stop that follows it, and a nasal to go on into the vowel.
    """
    if tok in (BOS, EOS, SIL):
        return 0.0, 1.0, 1.0, 0.0
    if tok in VOICELESS:  # final stops are not released, so they have no noise either
        return (0.0 if tok in STOPS else 0.5), 1.0, (1.0 if tok in FINAL_STOPS else 0.0), 0.0
    if tok in OBSTRUENTS:
        return 0.5, 0.0, 0.0, 0.0
    return 1.0, 0.0, 0.5, (1.0 if tok in NASALS else 0.0)


def sub_states(tok: str) -> tuple[int, int, int]:
    """Which of its three sub-states share one target: a sound with one target cannot model (and
    swallow) the sound next to it."""
    if tok in VOWELS or tok in (BOS, EOS, SIL):
        return 0, 1, 2
    return (0, 0, 2) if tok in STOPS | {"b", "ɗ", "d", "ɡ", "ʤ"} else (0, 0, 0)


def least_frames(units: list[tuple[int, int, bool]], n_frames: int) -> list[int]:
    """Two frames per sound, one per mute or gap token; one per token if the clip is too short."""
    bare = [last - first + 1 for first, last, _ in units]
    full = [n + (not gap) for n, (_, _, gap) in zip(bare, units)]
    return full if sum(full) <= n_frames else bare


def enforce_least(frames: np.ndarray, least: list[int]) -> np.ndarray:
    """Move boundaries as little as possible until every unit has its least number of frames."""
    ends = np.cumsum(frames)
    for k in range(len(ends) - 1):
        ends[k] = max(ends[k], (ends[k - 1] if k else 0) + least[k])
    for k in range(len(ends) - 2, -1, -1):
        ends[k] = min(ends[k], ends[k + 1] - least[k + 1])
    return np.diff(ends, prepend=0)


def token_durations(tokens: list[str], units: list[tuple[int, int, bool]], frames) -> np.ndarray:
    """Spread the frames of each unit over its tokens. Every token gets at least one."""
    durs = np.ones(len(tokens), dtype=np.int64)
    for (first, last, gap), n in zip(units, frames):
        main = last
        if gap:  # the punctuation mark gets the silence, EOS a constant two frames
            main = next((i for i in range(first, last + 1) if tokens[i] in _PUNCT), first)
            if tokens[last] == EOS and last != main and n > last - first + 1:
                durs[last] = 2
        elif tokens[last] in MUTE:
            main = max(i for i in range(first, last + 1) if tokens[i] not in MUTE)
        durs[main] = n - (durs[first : last + 1].sum() - 1)
    return durs


def edit_gaps(ipa: str, marks: dict[int, str]) -> str:
    """Replace all punctuation in the k-th gap between words (0 = after the first) by marks[k]."""
    out: list[str] = []
    gap = -1  # index of the gap that is being read
    for word in ipa.split():
        lead, body, tail = _WORD.match(word).group("lead", "body", "tail")
        if gap in marks and (lead or not body):
            lead = ""
            if not body:
                continue
        if body:
            gap += 1
            tail = marks.get(gap, tail)
        out.append(lead + body + tail)
    return " ".join(out)


# -- dynamic programming ---------------------------------------------------------------------
# e [B, T, N, 3]: log-likelihood of each state; gap [B, N]: the unit is an inner gap, whose first
# state cannot repeat; need [B, N]: least number of frames of the unit (1..3).
@numba.njit(parallel=True, cache=True, fastmath={"contract", "reassoc", "arcp"})
def _posteriors(e, gap, need, n_units, n_frames, gamma):
    for b in numba.prange(e.shape[0]):
        n_t, n_u = n_frames[b], n_units[b]
        p = np.empty((n_t, n_u, 3), np.float32)
        al = np.zeros((n_t, n_u, 3))  # float64: hopeless prefixes may still win
        x = np.zeros((n_u, 3))
        for t in range(n_t):
            top = -np.inf
            for i in range(n_u):
                for s in range(3):
                    top = max(top, e[b, t, i, s])
            for i in range(n_u):
                for s in range(3):
                    p[t, i, s] = np.exp(max(e[b, t, i, s] - top, -FLOOR))
        al[0, 0, 0] = 1.0
        for t in range(1, n_t):
            enter = total = 0.0
            for i in range(n_u):
                a0, a1, a2 = al[t - 1, i, 0], al[t - 1, i, 1], al[t - 1, i, 2]
                v0 = (enter if gap[b, i] else a0 + enter) * p[t, i, 0]
                v1 = (a0 + a1) * p[t, i, 1]
                v2 = ((a0 if need[b, i] < 3 else 0.0) + a1 + a2) * p[t, i, 2]
                al[t, i, 0], al[t, i, 1], al[t, i, 2] = v0, v1, v2
                enter = a2 + (a1 if need[b, i] < 3 else 0.0) + (a0 if need[b, i] < 2 else 0.0)
                total += v0 + v1 + v2
            total = max(total, 1e-300)
            for i in range(n_u):
                for s in range(3):
                    al[t, i, s] /= total
        for s in range(need[b, n_u - 1] - 1, 3):
            x[n_u - 1, s] = 1.0
        for t in range(n_t - 1, -1, -1):
            if t < n_t - 1:
                total = leave = 0.0
                for i in range(n_u - 1, -1, -1):
                    q0 = p[t + 1, i, 0] * x[i, 0]
                    q1 = p[t + 1, i, 1] * x[i, 1]
                    q2 = p[t + 1, i, 2] * x[i, 2]
                    x[i, 2] = q2 + leave
                    x[i, 1] = q1 + q2 + (leave if need[b, i] < 3 else 0.0)
                    x[i, 0] = (
                        (0.0 if gap[b, i] else q0) + q1
                        + (q2 if need[b, i] < 3 else 0.0) + (leave if need[b, i] < 2 else 0.0)
                    )
                    leave = q0
                    total += x[i, 0] + x[i, 1] + x[i, 2]
                total = max(total, 1e-300)
                for i in range(n_u):
                    for s in range(3):
                        x[i, s] /= total
            total = 0.0
            for i in range(n_u):
                for s in range(3):
                    total += al[t, i, s] * x[i, s]
            total = max(total, 1e-300)
            for i in range(n_u):
                for s in range(3):
                    gamma[b, t, i, s] = al[t, i, s] * x[i, s] / total


@numba.njit(parallel=True, cache=True)
def _viterbi(e, gap, need, n_units, n_frames, durs):
    for b in numba.prange(e.shape[0]):
        n_t, n_u = n_frames[b], n_units[b]
        a = np.full((n_u, 3), -np.inf)
        c = np.empty((n_u, 3))
        back = np.zeros((n_t, n_u, 3), np.int8)  # 0..2: state in the same unit, 3..5: in the last
        a[0, 0] = e[b, 0, 0, 0]
        for t in range(1, n_t):
            enter, enter_from = -np.inf, 0
            for i in range(n_u):
                a0, a1, a2 = a[i, 0], a[i, 1], a[i, 2]
                v, k = (-np.inf if gap[b, i] else a0), 0
                if enter > v:
                    v, k = enter, 3 + enter_from
                c[i, 0], back[t, i, 0] = v + e[b, t, i, 0], k
                v, k = (a1, 1) if a1 > a0 else (a0, 0)
                c[i, 1], back[t, i, 1] = v + e[b, t, i, 1], k
                v, k = a2, 2
                if a1 > v:
                    v, k = a1, 1
                if need[b, i] < 3 and a0 > v:
                    v, k = a0, 0
                c[i, 2], back[t, i, 2] = v + e[b, t, i, 2], k
                enter, enter_from = a2, 2
                if need[b, i] < 3 and a1 > enter:
                    enter, enter_from = a1, 1
                if need[b, i] < 2 and a0 > enter:
                    enter, enter_from = a0, 0
            a, c = c, a
        i, s = n_u - 1, 2
        for k in range(need[b, i] - 1, 2):
            if a[i, k] > a[i, s]:
                s = k
        for t in range(n_t - 1, -1, -1):
            durs[b, i] += 1
            k = back[t, i, s]
            i, s = i - k // 3, k % 3


@numba.njit(parallel=True, cache=True)
def _segment_viterbi(first, rest, prior, pause, gap, need, n_units, n_frames, durs):
    """Semi-Markov search. first / rest [B, T, N]: score of a frame as the first / a later frame
    of a unit; prior [B, N, LONGEST + 1]: score of a duration (0 for the silent units); pause
    [B, T, N]: frames that an inner gap may hold besides its first one."""
    for b in numba.prange(first.shape[0]):
        n_t, n_u = n_frames[b], n_units[b]
        back = np.zeros((n_u, n_t + 1), np.int32)
        last = np.full(n_t + 1, -np.inf)
        last[0] = 0.0
        total = np.zeros(n_t + 1)
        start, left = 0, 0  # earliest start of the unit, frames that later units need
        for i in range(n_u):
            left += need[b, i]
        for i in range(n_u):
            left -= need[b, i]
            for t in range(n_t):
                total[t + 1] = total[t] + rest[b, t, i]
            silent = i == 0 or i == n_u - 1 or gap[b, i]
            here = np.full(n_t + 1, -np.inf)
            for end in range(n_t if i == n_u - 1 else start + need[b, i], n_t - left + 1):
                most = end - start if silent else min(LONGEST, end - start)
                for d in range(need[b, i], most + 1):
                    t = end - d
                    if gap[b, i] and d > need[b, i] and not pause[b, t + 1, i]:
                        break
                    v = last[t] + first[b, t, i] + total[end] - total[t + 1]
                    if not silent:
                        v += prior[b, i, d]
                    if v > here[end]:
                        here[end], back[i, end] = v, d
            last = here
            start += need[b, i]
        end = n_t
        for i in range(n_u - 1, -1, -1):
            durs[b, i] = back[i, end]
            end -= back[i, end]


# -- audio -----------------------------------------------------------------------------------
class FrameFeatures:
    """Per frame, centred on sample 300 * t + 150: cepstrum and its slope, and the degree to
    which the frame is quiet / voiced / loud but voiceless / open like a vowel."""

    def __init__(self):
        import torchaudio.functional as AF

        self.mel = AF.melscale_fbanks(N_FFT // 2 + 1, 40.0, FS / 2, N_MEL, FS)
        k = torch.arange(N_MEL) + 0.5
        self.dct = torch.cos(math.pi / N_MEL * k[:, None] * torch.arange(N_CEP))
        self.dct = self.dct * math.sqrt(2 / N_MEL)
        self.window = torch.hann_window(WIN, periodic=False)
        self.middle = slice(700 * N_FFT // FS, 4000 * N_FFT // FS)
        # Voicing: autocorrelation of the band below 1.5 kHz, corrected for the window (Boersma).
        self.long = torch.hann_window(960, periodic=False)
        self.lags = slice(FS // 450, FS // 60)
        self.long_ac = self._autocorr(self.long[None])

    def _autocorr(self, frames: torch.Tensor, band: int = 1025) -> torch.Tensor:
        power = torch.fft.rfft(frames, n=2048).abs().square()
        power[:, band:] = 0
        ac = torch.fft.irfft(power)
        return ac[:, self.lags] / (ac[:, :1] + 1e-6)

    @staticmethod
    def _frames(x: torch.Tensor, n: int, size: int) -> torch.Tensor:
        left = (size - HOP_80HZ) // 2
        x = F.pad(x, (left, (n - 1) * HOP_80HZ + size - left - len(x)))
        return x.unfold(0, size, HOP_80HZ)

    @torch.no_grad()
    def __call__(self, wav: np.ndarray) -> tuple[torch.Tensor, torch.Tensor, np.ndarray]:
        n = n_frames_80hz(len(wav))
        x = torch.from_numpy(wav)
        frames = self._frames(x, n, WIN)
        power = torch.fft.rfft(frames * self.window, n=N_FFT).abs().square()
        cep = torch.log(power @ self.mel + 1e-5) @ self.dct
        wide = F.pad(cep.T[None], (1, 1), mode="replicate")[0].T
        feats = torch.cat([cep, (wide[2:] - wide[:-2]) / 2], dim=1)
        db = 10 * torch.log10(frames.square().mean(1) + 1e-9)
        db = db - torch.quantile(db, 0.9)
        quiet = ((-20.0 - db) / 10.0).clamp(0, 1)
        ac = self._autocorr(self._frames(x, n, 960) * self.long, band=128) / self.long_ac
        voiced = ((ac.amax(1) - 0.6) / 0.2).clamp(0, 1) * (1 - quiet)
        # The mouth is closed in a nasal: between 0.7 and 4 kHz it is much weaker than its vowel.
        level = 10 * torch.log10(power[:, self.middle].sum(1) + 1e-7)
        around = F.max_pool1d(F.pad(level[None], (10, 10), value=-100.0), 21, 1)[0]
        is_open = ((level - around + 12.0) / 6.0).clamp(0, 1) * (1 - quiet)
        kind = torch.stack([quiet, voiced, 1 - quiet - voiced, is_open], dim=1)
        return feats.half(), kind.half(), (db < -PAUSE_DB).numpy()


def run_lengths(mask: np.ndarray) -> np.ndarray:
    """For every frame the length of the run of True it lies in (0 outside)."""
    edges = np.flatnonzero(np.diff(np.concatenate([[0], mask.astype(np.int8), [0]])))
    out = np.zeros(len(mask), dtype=np.int64)
    for a, b in zip(edges[::2], edges[1::2]):
        out[a:b] = b - a
    return out


# -- corpus ----------------------------------------------------------------------------------
def load_vocab(path: str | Path | None = None) -> dict[str, int]:
    """The Vietnamese vocabulary (built from the released English one by default)."""
    from training.hub import get_vocab_path
    from vivut.text.textnorm_vi import build_vi_vocab

    return build_vi_vocab(json.loads(Path(path or get_vocab_path()).read_text(encoding="utf-8")))


def model_tokens(ipa: str, vocab: dict[str, int]) -> list[str]:
    """The token sequence the model sees, BOS and EOS included."""
    return [BOS, *(t for t in tokenize_ipa(ipa) if t in vocab), EOS]


def read_wav(path: Path) -> np.ndarray:
    wav, sr = sf.read(path, dtype="float32")
    if sr != FS or wav.ndim != 1:
        raise ValueError(f"{path}: expected {FS} Hz mono, got {sr} Hz, shape {wav.shape}")
    return wav


def fingerprint(row: dict) -> int:
    """Changes when a clip was read again or got other phonemes."""
    return zlib.crc32(json.dumps([row.get("attempt"), row["duration_s"], row["ipa"]]).encode())


def load_clips(rows: list[dict], root: Path, vocab: dict[str, int], why: Counter,
               threads: int = 4) -> list[dict]:
    """Tokens and frame features of the clips; ``why`` counts those that cannot be aligned."""
    features = FrameFeatures()

    def load(row: dict) -> dict | str:
        tokens = model_tokens(row["ipa"], vocab)
        if all(t in GAP or t in MUTE for t in tokens):
            return "no known phonemes"
        try:
            x, kind, quiet = features(read_wav(root / row["audio_path"]))
        except (OSError, RuntimeError, ValueError) as e:
            return f"unreadable audio ({type(e).__name__})"
        if len(x) < len(tokens):
            return "more tokens than frames"
        if not torch.isfinite(x).all() or not torch.isfinite(kind).all():
            return "broken audio"
        units = plan_units(tokens)
        return dict(
            id=row["id"], voice=row["voice"], ipa=row["ipa"], source=fingerprint(row),
            tokens=tokens, units=units, sounds=unit_sounds(tokens, units),
            need=least_frames(units, len(x)), x=x, kind=kind, quiet=quiet,
        )

    before = torch.get_num_threads()
    torch.set_num_threads(1)  # the pool is the parallel part
    clips = []
    with ThreadPoolExecutor(threads) as pool:
        for c in pool.map(load, rows):
            if isinstance(c, str):
                why[c] += 1
            else:
                clips.append(c)
    torch.set_num_threads(before)
    return clips


def pick_training_rows(rows: list[dict], vocab: dict[str, int], n: int, seed: int) -> list[dict]:
    """A quarter of the picks are the clips with the rarest sounds, the rest is random."""
    if len(rows) <= n:
        return rows
    sounds = [set(model_tokens(r["ipa"], vocab)) for r in rows]
    freq = Counter(t for clip in sounds for t in clip)
    rare = sorted(range(len(rows)), key=lambda i: min(freq[t] for t in sounds[i]))[: n // 4]
    rest = np.random.default_rng(seed).permutation(sorted(set(range(len(rows))) - set(rare)))
    return [rows[i] for i in [*rare, *rest[: n - len(rare)]]]


def voice_scales(clips: list[dict]) -> dict[str, tuple[torch.Tensor, torch.Tensor]]:
    """Mean and standard deviation of the features per voice."""
    out = {}
    for voice in {c["voice"] for c in clips}:
        own = [c["x"].float() for c in clips if c["voice"] == voice]
        n = sum(map(len, own))
        mean = sum(x.sum(0) for x in own) / n
        out[voice] = mean, (sum((x - mean).square().sum(0) for x in own) / n).sqrt()
    return out


def normalize(clips: list[dict], scales: dict) -> None:
    for c in clips:
        mean, std = scales[c["voice"]]
        c["x"] = ((c["x"].float() - mean) / std).half()


def make_batches(clips: list[dict], cells: int = 4_000_000, most: int = 128) -> list[list[int]]:
    """Clips of similar length together, at most ``cells`` frames x units per batch."""
    out: list[list[int]] = []
    cur: list[int] = []
    for i in sorted(range(len(clips)), key=lambda i: len(clips[i]["x"])):
        n_u = max(len(clips[j]["units"]) for j in [*cur, i])
        if cur and (len(cur) == most or (len(cur) + 1) * len(clips[i]["x"]) * n_u > cells):
            out.append(cur)
            cur = []
        cur.append(i)
    return [*out, cur] if cur else out


def collate(clips: list[dict], symbols: dict[str, int], voices: dict[str, int]) -> dict:
    size = len(clips), max(len(c["x"]) for c in clips), max(len(c["units"]) for c in clips)
    x = torch.zeros(size[0], size[1], clips[0]["x"].shape[1])
    kind = torch.zeros(size[0], size[1], 4)
    cost = torch.zeros(size[0], size[2], 4)
    sym = torch.zeros(size[0], size[2], dtype=torch.long)
    gap = np.zeros((size[0], size[2]), dtype=np.bool_)
    need = np.ones((size[0], size[2]), dtype=np.int64)
    pause = torch.zeros(size, dtype=torch.bool)  # an inner gap may hold this frame
    for b, c in enumerate(clips):
        n_t, n_u = len(c["x"]), len(c["units"])
        x[b, :n_t], kind[b, :n_t] = c["x"].float(), c["kind"].float()
        cost[b, :n_u] = torch.tensor([sound_costs(s) for s in c["sounds"]])
        sym[b, :n_u] = torch.tensor([symbols[s] for s in c["sounds"]])
        gap[b, :n_u] = [s == SIL for s in c["sounds"]]
        need[b, :n_u] = np.minimum(c["need"], STATES)
        marked = [
            any(t in _PUNCT for t in c["tokens"][first : last + 1]) for first, last, _ in c["units"]
        ]
        least = [PAUSE_AT_MARK if m else PAUSE_AT_SPACE for m in marked]
        pause[b, :n_t, :n_u] = torch.from_numpy(run_lengths(c["quiet"])[:, None] >= np.array(least))
    return dict(
        x=x, kind=kind, cost=cost, symbols=sym, gap=gap, need=need, pause=pause,
        voice=torch.tensor([voices[c["voice"]] for c in clips]),
        n_units=np.array([len(c["units"]) for c in clips]),
        n_frames=np.array([len(c["x"]) for c in clips]),
    )


def search_scores(e: torch.Tensor, batch: dict, anchor: tuple, floor: float) -> torch.Tensor:
    """Scores [B, T, N, 3] for the search: the phonetic anchor, and gaps with one free frame that
    may only be longer inside a pause."""
    e = e - ((batch["kind"] * torch.tensor(anchor)) @ batch["cost"].transpose(1, 2))[..., None]
    gap = torch.from_numpy(batch["gap"])[:, None]
    real = torch.arange(e.shape[2]) < torch.from_numpy(batch["n_units"])[:, None]
    best = e.masked_fill((~real[:, None] | gap)[..., None], -torch.inf).amax((2, 3))[..., None]
    out = e.clone()
    out[..., 0] = torch.where(gap, best, e[..., 0])
    closed = (gap & ~batch["pause"])[..., None]
    out[..., 1:] = torch.where(closed, best[..., None] - floor, e[..., 1:])
    return out


def search(scores: torch.Tensor, batch: dict) -> np.ndarray:
    """Frames per unit [B, N] on the best path."""
    durs = np.zeros(batch["gap"].shape, dtype=np.int64)
    _viterbi(scores.numpy(), batch["gap"], batch["need"], batch["n_units"], batch["n_frames"], durs)
    return durs


# -- stage 1: HMM ----------------------------------------------------------------------------
class StateNet(nn.Module):
    """Mean and variance of the features in every sub-state, given the sound and the voice."""

    def __init__(self, symbols: dict[str, int], n_voices: int, n_feat: int, dim: int = 128):
        super().__init__()
        shared = [sub_states(tok) for tok in sorted(symbols, key=symbols.get)]
        self.register_buffer("shared", torch.tensor(shared)[..., None].expand(-1, -1, n_feat))
        self.token = nn.Embedding(len(symbols), dim)
        self.voice = nn.Embedding(n_voices, dim)
        self.hidden = nn.Linear(dim, dim)
        self.mean = nn.Linear(dim, STATES * n_feat)
        self.log_var = nn.Embedding(len(symbols), STATES * n_feat)
        for w in (self.mean.weight, self.mean.bias, self.log_var.weight):
            nn.init.zeros_(w)

    def forward(self, symbols: torch.Tensor, voice: torch.Tensor):
        h = F.silu(self.token(symbols) + self.voice(voice)[:, None])
        h = h + F.silu(self.hidden(h))
        pick = self.shared[symbols]
        mean = self.mean(h).view(pick.shape).gather(2, pick)
        log_var = self.log_var(symbols).view(pick.shape).gather(2, pick)
        return mean.flatten(1, 2), log_var.flatten(1, 2).clamp(-4.0, 3.0)


def emissions(x: torch.Tensor, mean: torch.Tensor, log_var: torch.Tensor) -> torch.Tensor:
    """Log-likelihood [B, T, N, 3] of every frame [B, T, D] under every state [B, 3 N, D]."""
    prec = torch.exp(-log_var)
    dist = (
        (x * x) @ prec.transpose(1, 2) - 2 * x @ (mean * prec).transpose(1, 2)
        + (mean * mean * prec + log_var).sum(-1)[:, None]
    )
    return (-0.5 * dist).view(len(x), x.shape[1], -1, STATES)


def expected_loss(x, mean, log_var, gamma) -> torch.Tensor:
    """Negative expected log-likelihood per frame and feature, from sufficient statistics."""
    gamma = gamma.flatten(2).transpose(1, 2)
    n, first, second = gamma.sum(2, keepdim=True), gamma @ x, gamma @ (x * x)
    prec = torch.exp(-log_var)
    cost = (n * (log_var + mean * mean * prec) - 2 * first * mean * prec + second * prec).sum()
    return 0.5 * cost / (n.sum() * x.shape[2])


def diagonal_prior(batch: dict, width: float = 0.07) -> torch.Tensor:
    n_u, n_t = (torch.from_numpy(batch[k])[:, None, None] for k in ("n_units", "n_frames"))
    at = (torch.arange(batch["x"].shape[1])[:, None] + 0.5) / n_t
    unit = (torch.arange(batch["gap"].shape[1]) + 0.5) / n_u
    return -0.5 * ((at - unit) / width).square()


def train_hmm(net: StateNet, batches, get, steps: int, seed: int, lr: float = 3e-3) -> None:
    rng = np.random.default_rng(seed)
    opt = torch.optim.Adam(net.parameters(), lr=lr, betas=(0.9, 0.99))
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, lr, total_steps=steps, pct_start=0.1)
    order: list[int] = []
    for step in range(steps):
        order = order or rng.permutation(len(batches)).tolist()
        batch = get(batches[order.pop()])
        mean, log_var = net(batch["symbols"], batch["voice"])
        with torch.no_grad():
            scores = search_scores(emissions(batch["x"], mean, log_var), batch, HMM_ANCHOR, FLOOR)
            # Flat start: a diagonal prior fades out while the acoustic scores fade in.
            fade = min(1.0, step / (0.4 * steps))
            if fade < 1.0:
                scores = scores * (0.1 + 0.9 * fade)
                scores += 20.0 * (1.0 - fade) * diagonal_prior(batch)[..., None]
            gamma = np.zeros(scores.shape, dtype=np.float32)
            _posteriors(
                scores.numpy(), batch["gap"], batch["need"], batch["n_units"], batch["n_frames"],
                gamma,
            )
            gamma[..., 0] *= ~batch["gap"][:, None]
        loss = expected_loss(batch["x"], mean, log_var, torch.from_numpy(gamma))
        opt.zero_grad()
        loss.backward()
        nn.utils.clip_grad_norm_(net.parameters(), 1.0)
        opt.step()
        sched.step()
        if step % 50 == 0 or step == steps - 1:
            print(f"hmm step {step} loss {loss.item():.4f}", flush=True)


@torch.no_grad()
def align_hmm(net: StateNet, batches, get, clips: list[dict]) -> None:
    for idx in batches:
        batch = get(idx)
        states = net(batch["symbols"], batch["voice"])
        scores = search_scores(emissions(batch["x"], *states), batch, HMM_ANCHOR, FLOOR)
        durs = search(scores, batch)
        for i, d in zip(idx, durs):
            clips[i]["frames"] = d[: len(clips[i]["units"])]


# -- stage 2: hybrid -------------------------------------------------------------------------
class FrameNet(nn.Module):
    """Log-posterior of the sounds for a frame and its neighbours."""

    def __init__(self, n_sounds: int, n_voices: int, n_feat: int, dim: int = 256):
        super().__init__()
        drop = 0.3
        self.n_voices = n_voices
        self.layers = nn.Sequential(
            nn.Linear((2 * CONTEXT + 1) * n_feat + n_voices, dim), nn.ReLU(), nn.Dropout(drop),
            nn.Linear(dim, dim), nn.ReLU(), nn.Dropout(drop), nn.Linear(dim, n_sounds),
        )

    def forward(self, windows: torch.Tensor, voice: torch.Tensor) -> torch.Tensor:
        """windows [..., 2 * CONTEXT + 1, D], voice [...]"""
        voice = F.one_hot(voice, self.n_voices).to(windows.dtype)
        return self.layers(torch.cat([windows.flatten(-2), voice], -1)).log_softmax(-1)


def train_classifier(
    clips: list[dict], symbols: dict[str, int], voices: dict[str, int], steps: int, seed: int
) -> tuple[FrameNet, torch.Tensor]:
    """Returns the classifier and the log-prior of its classes. All silences are class 0."""
    torch.manual_seed(seed)
    x = torch.cat([F.pad(c["x"].float(), (0, 0, CONTEXT, CONTEXT)).half() for c in clips])
    at, labels, voice, off = [], [], [], CONTEXT
    for c in clips:
        sym = np.array([0 if s in (BOS, EOS, SIL) else symbols[s] for s in c["sounds"]])
        keep = np.ones(len(c["x"]), dtype=bool)
        starts = np.cumsum(c["frames"]) - c["frames"]
        keep[[a for a, s in zip(starts, c["sounds"]) if s == SIL]] = False  # the free frames
        at.append(off + np.flatnonzero(keep))
        labels.append(np.repeat(sym, c["frames"])[keep])
        voice.append(np.full(keep.sum(), voices[c["voice"]]))
        off += len(c["x"]) + 2 * CONTEXT
    at, labels, voice = (torch.from_numpy(np.concatenate(v)).long() for v in (at, labels, voice))
    prior = torch.bincount(labels, minlength=len(symbols)) + 20.0
    net = FrameNet(len(symbols), len(voices), x.shape[1])
    opt = torch.optim.Adam(net.parameters(), lr=2e-3, weight_decay=1e-5)
    sched = torch.optim.lr_scheduler.LinearLR(opt, 1.0, 0.01, total_iters=steps)
    near = torch.arange(-CONTEXT, CONTEXT + 1)
    for _ in range(steps):
        pick = torch.randint(len(at), (4096,))
        logp = net(x[at[pick, None] + near].float(), voice[pick])
        loss = F.cross_entropy(logp, labels[pick], label_smoothing=0.05)
        opt.zero_grad()
        loss.backward()
        opt.step()
        sched.step()
    print(f"classifier loss {loss.item():.4f}", flush=True)
    return net.eval(), (prior / prior.sum()).log()


def length_keys(clip: dict) -> list[tuple[str, str, str] | None]:
    """What the usual duration of each unit depends on: the voice, the sound and, for a vowel,
    the kind of coda. None for the silent units."""
    out = []
    for s, after in zip(clip["sounds"], [*clip["sounds"][1:], EOS]):
        coda = ""
        if s in VOWELS and after[0] == "-":
            coda = "glide" if after in ("-w", "-j") else "stop" if after in STOPS else "nasal"
        out.append(None if s in (BOS, EOS, SIL) else (clip["voice"], s, coda))
    return out


def usual_lengths(clips: list[dict]) -> dict[tuple, tuple[float, float]]:
    """Median and spread of the log duration for every key, also without the voice."""
    logs: dict[tuple, list] = defaultdict(list)
    for c in clips:
        for key, n in zip(length_keys(c), c["frames"]):
            if key:
                logs[key].append(math.log(n))
                logs[("", *key[1:])].append(math.log(n))
    out = {}
    for key, v in logs.items():
        if len(v) >= 20:
            middle = float(np.median(v))
            out[key] = middle, max(0.3, 1.4826 * float(np.median(np.abs(np.array(v) - middle))))
    return out


def length_prior(clip: dict, lengths: dict) -> np.ndarray:
    """[units, LONGEST + 1]: log-normal score of each duration at the speaking rate of the clip
    (known from ``frames``). Bounded, so that a drawn-out final syllable stays possible."""
    usual = [
        lengths.get(k) or lengths.get(("", *k[1:])) or (math.log(5.0), 0.6) if k else None
        for k in length_keys(clip)
    ]
    off = [math.log(n) - u[0] for n, u in zip(clip["frames"], usual) if u]
    rate = float(np.clip(np.median(off), -0.7, 0.7))
    log_d = np.log(np.maximum(np.arange(LONGEST + 1), 0.5))
    out = np.zeros((len(usual), LONGEST + 1), dtype=np.float32)
    for i, u in enumerate(usual):
        if u:
            out[i] = -LENGTH_WEIGHT * np.minimum(0.5 * ((log_d - u[0] - rate) / u[1]) ** 2, 5.0)
    return out


@torch.no_grad()
def align_hybrid(net: FrameNet, prior: torch.Tensor, batches, get, clips: list[dict],
                 lengths: dict | None = None) -> None:
    """Viterbi with the classifier; also stores how well each sound was recognized.

    The prior is only partly divided out: a rare sound that swallowed a common one in stage 1
    would otherwise keep it. With ``lengths`` a second search weighs in the usual durations, which
    decide where the sound itself does not: between a short vowel and a glide or nasal.
    """
    for idx in batches:
        batch = get(idx)
        windows = F.pad(batch["x"], (0, 0, CONTEXT, CONTEXT)).unfold(1, 2 * CONTEXT + 1, 1)
        voice = batch["voice"][:, None].expand(windows.shape[:2])
        logp = net(windows.transpose(-1, -2), voice)
        sym = torch.where(batch["symbols"] < 3, 0, batch["symbols"])
        own = logp.gather(2, sym[:, None].expand(-1, logp.shape[1], -1))
        e = (own - 0.3 * prior[sym][:, None])[..., None].expand(-1, -1, -1, STATES)
        scores = search_scores(e, batch, HYBRID_ANCHOR, 12.0)
        durs = search(scores, batch)
        if lengths:
            table = np.zeros((*durs.shape, LONGEST + 1), dtype=np.float32)
            for b, i in enumerate(idx):
                clips[i]["frames"] = durs[b, : len(clips[i]["units"])]
                table[b, : len(clips[i]["units"])] = length_prior(clips[i], lengths)
            scores = scores.numpy()
            durs = np.zeros_like(durs)
            _segment_viterbi(
                scores[..., 0], scores[..., 1], table, batch["pause"].numpy(), batch["gap"],
                batch["need"], batch["n_units"], batch["n_frames"], durs,
            )
        good = (own - logp.amax(2, keepdim=True)).numpy()  # 0 = recognized
        for b, i in enumerate(idx):
            c = clips[i]
            c["frames"] = durs[b, : len(c["units"])]
            ends = np.cumsum(c["frames"])
            c["fit"] = np.array([
                good[b, end - n : end, k].mean()
                for k, (n, end) in enumerate(zip(c["frames"], ends))
            ])


def normal_fits(clips: list[dict]) -> dict[str, tuple[float, float]]:
    """Mean and spread of the fit of every sound; rare sounds lean on the average of all."""
    fits: dict[str, list] = defaultdict(list)
    for c in clips:
        for s, fit in zip(c["sounds"], c["fit"]):
            fits[s].append(fit)
    everything = np.concatenate([v for s, v in fits.items() if s not in (BOS, EOS, SIL)])
    out = {}
    for s, v in fits.items():
        spread = np.square(np.array(v) - np.mean(v)).sum() + 20 * everything.var()
        mean = (np.sum(v) + 20 * everything.mean()) / (len(v) + 20)
        out[s] = float(mean), float(max(spread / (len(v) + 20), 1e-12) ** 0.5)
    return out


def rate_clip(clip: dict, normal: dict[str, tuple[float, float]]) -> float:
    """The fit of the worst syllable, in standard deviations from what is normal for its sounds.
    One misread syllable shows up here but hardly in the mean of the clip."""
    syllables: list[list[float]] = [[]]
    for s, fit in zip(clip["sounds"], clip["fit"]):
        if s in (BOS, EOS, SIL):
            syllables.append([])
        else:
            syllables[-1].append((fit - normal[s][0]) / normal[s][1])
    return float(min(np.mean(z) for z in syllables if z))


# -- pauses ----------------------------------------------------------------------------------
def settle_pauses(sounds: list[str], frames: np.ndarray, quiet: np.ndarray) -> np.ndarray:
    """A stop next to a pause gets a closure of normal length, the gap the rest of the silence:
    nothing in the signal says where one ends and the other begins."""
    frames = frames.copy()
    for i in range(1, len(sounds)):
        if sounds[i] not in (SIL, EOS) or frames[i] < 2:
            continue
        end = int(frames[: i + 1].sum())
        start = end - int(frames[i])
        if sounds[i] == SIL and sounds[i + 1] in STOPS:
            last = end + int(frames[i + 1])
            burst = next((t for t in range(end, last) if not quiet[t]), last - 1)
            move = int(np.clip(burst - CLOSURE, start + 1, last - 2)) - end
            frames[i] += move
            frames[i + 1] -= move
            end += move
        if sounds[i - 1] in FINAL_STOPS:
            first = start - int(frames[i - 1])
            closed = next((t for t in range(first, start) if quiet[t]), start)
            move = int(np.clip(closed + CLOSURE, first + 2, max(end - 2, first + 2))) - start
            frames[i - 1] += move
            frames[i] -= move
    return frames


def follow_audio(clip: dict, vocab: dict[str, int]) -> dict:
    """Make the punctuation match the pauses. Updates the clip, returns what was changed."""
    sounds, frames, quiet = clip["sounds"], clip["frames"], clip["quiet"]
    gaps = [i for i, s in enumerate(sounds) if s == SIL]
    count = dict(marks=0, skipped=0, added=0, stray=False)
    marks: dict[int, str] = {}
    for k, i in enumerate(gaps):
        end = int(frames[: i + 1].sum())
        pause = int(quiet[end - frames[i] : end].sum())
        first, last, _ = clip["units"][i]
        if any(t in _PUNCT for t in clip["tokens"][first : last + 1]):
            count["marks"] += 1
            if pause < PAUSE_AT_MARK:
                count["skipped"] += 1
                marks[k] = ""
                to = i + 1 if sounds[i + 1] in STOPS else i - 1
                frames[to] += frames[i] - 1
                frames[i] = 1
        elif pause >= PAUSE_AT_SPACE:
            count["added"] += 1
            marks[k] = ","
    owner = np.repeat([s in (BOS, EOS, SIL) for s in sounds], frames)
    count["stray"] = bool((run_lengths(quiet & ~owner) >= PAUSE_AT_SPACE).any())
    words = sum(bool(_WORD.match(w)["body"]) for w in clip["ipa"].split())
    if marks and words == len(gaps) + 1:  # not so if a word consists of unknown symbols
        ipa = edit_gaps(clip["ipa"], marks)
        tokens = model_tokens(ipa, vocab)
        clip.update(ipa=ipa, tokens=tokens, units=plan_units(tokens))
    return count


# -- report ----------------------------------------------------------------------------------
def summary(rows: list[dict], vocab: dict[str, int], voices: dict[str, str]) -> str:
    """Implausible durations and what happened to the punctuation. ``voices``: clip id -> voice."""
    nuclei = codas = short_nuclei = short_codas = swallowed = 0
    pauses: dict[str, Counter] = defaultdict(Counter)
    for r in rows:
        tok, d = model_tokens(r["ipa"], vocab), r["durs"]
        pauses[voices[r["id"]]].update({"clips": 1, **r["pauses"]})
        for j in range(1, len(tok) - 1):
            if tok[j - 1] in TONE_TOKENS and tok[j] in VOWELS:
                nuclei += 1
                short_nuclei += d[j] <= 1
                swallowed += d[j] <= 2 and tok[j - 2] not in GAP and d[j - 2] >= 8
            elif tok[j][0] == "-":
                codas += 1
                short_codas += d[j] <= 1
    lines = [
        f"{len(rows)} clips aligned: "
        f"{nuclei} nuclei, one frame {short_nuclei / max(nuclei, 1):.1%}, "
        f"swallowed by their onset {swallowed} ({1000 * swallowed / max(nuclei, 1):.1f} per 1000); "
        f"{codas} codas, one frame {short_codas / max(codas, 1):.1%}"
    ]
    for voice, n in sorted(pauses.items()):
        lines.append(
            f"{voice}: {n['clips']} clips, {n['marks']} marks inside sentences, "
            f"{n['skipped']} of them read without a pause (now spaces), "
            f"{n['added']} pauses at a space (now commas), "
            f"{n['stray']} clips with a pause inside a word"
        )
    return "\n".join(lines)


# -- the aligner as a whole ------------------------------------------------------------------
def train_aligner(clips: list[dict], steps: int, seed: int) -> dict:
    """Everything that ``apply_aligner`` needs, ready for torch.save."""
    torch.manual_seed(seed)
    symbols = {BOS: 0, EOS: 1, SIL: 2}
    for c in clips:
        for s in c["sounds"]:
            symbols.setdefault(s, len(symbols))
    voices = {v: i for i, v in enumerate(sorted({c["voice"] for c in clips}))}
    scales = voice_scales(clips)
    normalize(clips, scales)
    batches = make_batches(clips)

    def get(idx):
        return collate([clips[i] for i in idx], symbols, voices)

    hmm = StateNet(symbols, len(voices), clips[0]["x"].shape[1])
    train_hmm(hmm, batches, get, steps, seed)
    align_hmm(hmm, batches, get, clips)
    one_pass = sum(len(c["x"]) for c in clips) // 4096
    for r in range(2):
        net, prior = train_classifier(
            clips, symbols, voices, max(steps, min(4 * steps, one_pass)), seed + r
        )
        align_hybrid(net, prior, batches, get, clips)
    align_hybrid(net, prior, batches, get, clips, usual_lengths(clips))
    return dict(net=net.state_dict(), prior=prior, symbols=symbols, voices=voices, scales=scales,
                normal=normal_fits(clips), lengths=usual_lengths(clips))


def apply_aligner(state: dict, clips: list[dict], vocab: dict[str, int]) -> list[dict]:
    """Output rows of the clips."""
    normalize(clips, state["scales"])
    net = FrameNet(len(state["symbols"]), len(state["voices"]), clips[0]["x"].shape[1]).eval()
    net.load_state_dict(state["net"])
    align_hybrid(
        net, state["prior"], make_batches(clips),
        lambda idx: collate([clips[i] for i in idx], state["symbols"], state["voices"]), clips,
        state["lengths"],
    )
    rows = []
    for c in clips:
        confidence = rate_clip(c, state["normal"])
        c["frames"] = settle_pauses(c["sounds"], c["frames"], c["quiet"])
        pauses = follow_audio(c, vocab)
        least = [last - first + 1 for first, last, _ in c["units"]]
        durs = token_durations(c["tokens"], c["units"], enforce_least(c["frames"], least))
        rows.append(dict(id=c["id"], ipa=c["ipa"], durs=durs.tolist(), source=c["source"],
                         confidence=round(confidence, 4), pauses=pauses))
    return rows


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--meta", type=Path, required=True, help="metadata.jsonl of the clips")
    ap.add_argument("--out", type=Path, help="default: durations.jsonl next to the metadata")
    ap.add_argument("--vocab", type=Path, help="vocab.json (default: the released English one)")
    ap.add_argument("--steps", type=int, default=300, help="updates of each stage")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--retrain", action="store_true", help="train again and redo all clips")
    ap.add_argument("--threads", type=int, default=8)
    args = ap.parse_args(argv)
    torch.set_num_threads(args.threads)
    numba.set_num_threads(min(args.threads, numba.config.NUMBA_NUM_THREADS))
    out = args.out or args.meta.with_name("durations.jsonl")
    saved = out.with_name("aligner.pt")
    root, vocab, t0 = args.meta.parent, load_vocab(args.vocab), time.time()

    rows, why = read_jsonl(args.meta), Counter()
    # QC may still be running, so a clip without a verdict stays in.
    rejected = {r["id"] for r in read_jsonl(args.meta.with_name("qc.jsonl")) if not r["ok"]}
    why["rejected by QC"] = sum(r["id"] in rejected for r in rows)
    rows = [r for r in rows if r["id"] not in rejected]
    state = torch.load(saved) if saved.exists() and not args.retrain else {}
    if "lengths" not in state or not {r["voice"] for r in rows} <= set(state["voices"]):
        out.unlink(missing_ok=True)
        some = load_clips(pick_training_rows(rows, vocab, TRAIN_CLIPS, args.seed), root, vocab,
                          Counter(), args.threads)
        print(f"training on {len(some)} clips, loaded in {time.time() - t0:.0f}s", flush=True)
        state = train_aligner(some, args.steps, args.seed)
        del some
        torch.save(state, saved)
        print(f"aligner trained after {time.time() - t0:.0f}s", flush=True)

    done = {r["id"]: r for r in read_jsonl(out)}
    todo = [r for r in rows if done.get(r["id"], {}).get("source") != fingerprint(r)]
    print(f"{len(todo)} of {len(rows)} clips to align", flush=True)
    with open_append(out) as f:
        for k in range(0, len(todo), 2048):
            clips = load_clips(todo[k : k + 2048], root, vocab, why, args.threads)
            known = [c for c in clips if set(c["sounds"]) <= set(state["symbols"])]
            why["sound the aligner does not know"] += len(clips) - len(known)
            for r in apply_aligner(state, known, vocab) if known else ():
                f.write(json.dumps(r, ensure_ascii=False) + "\n")
                done[r["id"]] = r
            f.flush()
            print(f"{min(k + 2048, len(todo))}/{len(todo)} ({time.time() - t0:.0f}s)", flush=True)
    current = {r["id"]: fingerprint(r) for r in rows}
    kept = [r for r in done.values() if current.get(r["id"]) == r["source"]]
    write_jsonl(out, kept)
    print(summary(kept, vocab, {r["id"]: r["voice"] for r in rows}))
    print(f"left out: {dict(+why) or 'none'}")
    print(f"wrote {out} in {time.time() - t0:.0f}s")


if __name__ == "__main__":
    main()
