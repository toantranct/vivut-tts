"""The measurements of ``training.vi.evaluate``: plain functions on arrays and strings.

Every error rate is a ratio of sums with a 95% bootstrap interval over sentences; a sentence
that several voices read is one draw. Differences use the same draws, so they are paired.
"""
from __future__ import annotations

import functools
import itertools
import re
import unicodedata
import zlib

import numpy as np

from vivut.text import textnorm_vi
from vivut.text.textnorm_vi import (
    TONE_IDS,
    TONE_TOKENS,
    normalize_vi,
    phonemize_vi,
    tokenize_ipa,
)
from data.vi.asr import _IGNORED, _syllables, score_ipa

FS, HOP = 24000, 300
# A clip has a signal problem when it leaves one of these limits.
LIMITS = {
    "per": 0.30,  # phoneme error rate of the first recognizer
    "length": (0.5, 2.0),  # duration / duration expected from the teacher's speaking rate
    "silence_s": 1.2,  # longest silence inside the utterance (teacher: at most 0.84 s)
    "clip_run": 4,  # samples in a row at full scale
}
TONE_MARKS = "\u0300\u0301\u0303\u0309\u0323"  # grave, acute, tilde, hook, dot below
PAUSE_S = 0.15  # stop closures last up to 0.12 s, real pauses longer
# Groups of phoneme tokens whose errors are counted apart: a defect of one group (dull "s",
# lost final stops) disappears in the average.
CLASSES = {
    "sibilant": ("s", "z", "ʃ", "ʒ", "ɹ"),
    "fricative": ("f", "v", "x", "ɣ", "h", "ð", "θ"),
    "stop": ("b", "d", "ɗ", "p", "t", "t̪", "k", "c", "ɡ", "ʧ", "ʤ"),
    "nasal": ("m", "n", "ŋ", "ɲ"),
    "glide": ("l", "w", "j", "-w", "-j"),
    "final_stop": ("-p", "-t", "-c", "-k"),
    "final_nasal": ("-m", "-n", "-ŋ", "-ɲ"),
    "tone": TONE_TOKENS,
}
_CLASS_OF = {token: name for name, tokens in CLASSES.items() for token in tokens}


# -- statistics ---------------------------------------------------------------------------
@functools.cache
def _draws(n: int) -> np.ndarray:
    """2000 bootstrap samples of n sentences as counts [2000, n], always the same ones."""
    return np.random.default_rng(0).multinomial(n, np.full(n, 1.0 / n), 2000).astype(np.float64)


def _sums(x, sids: list[str], order: list[str]) -> tuple[np.ndarray, np.ndarray]:
    x, at = np.asarray(x, dtype=np.float64).reshape(-1, 2), {s: i for i, s in enumerate(order)}
    k = [at[s] for s in sids]
    return np.bincount(k, x[:, 0], len(order)), np.bincount(k, x[:, 1], len(order))


def estimate(x, sids: list[str], f=lambda r: r) -> dict:
    """f(sum of parts / sum of wholes) for x = [[part, whole], ...], one row per clip."""
    order = sorted(set(sids))
    a, b = _sums(x, sids, order)
    if not b.sum():
        return {"value": None, "lo": None, "hi": None, "n": len(sids), "total": 0}
    w = _draws(len(order))
    lo, hi = np.percentile(f((w @ a) / np.maximum(w @ b, 1e-9)), [2.5, 97.5])
    # Nothing or everything went wrong: the rule of three instead of an empty interval.
    if not a.any():
        hi = f(min(1.0, 3.0 / b.sum()))
    elif np.array_equal(a, b):
        lo = f(max(0.0, 1.0 - 3.0 / b.sum()))
    return {"value": float(f(a.sum() / b.sum())), "lo": float(lo), "hi": float(hi),
            "n": len(sids), "total": float(b.sum())}


def difference(x, sids_x: list[str], y, sids_y: list[str]) -> dict:
    """Rate of x minus rate of y on the sentences that both have."""
    order = sorted(set(sids_x) & set(sids_y))
    if not order:
        return {"value": None, "lo": None, "hi": None, "n": 0}
    keep = set(order)
    w, value, draws = _draws(len(order)), [], []
    for z, sids in ((x, sids_x), (y, sids_y)):
        rows = [i for i, s in enumerate(sids) if s in keep]
        a, b = _sums(np.asarray(z, dtype=np.float64)[rows], [sids[i] for i in rows], order)
        value.append(a.sum() / max(b.sum(), 1e-9))
        draws.append((w @ a) / np.maximum(w @ b, 1e-9))
    lo, hi = np.percentile(draws[0] - draws[1], [2.5, 97.5])
    return {"value": float(value[0] - value[1]), "lo": float(lo), "hi": float(hi), "n": len(order)}


def binomial(right: int, n: int) -> dict:
    """Share of right answers with its 95% interval (Wilson)."""
    z, p = 1.96, right / n
    middle, half = p + z * z / (2 * n), z * np.sqrt(p * (1 - p) / n + z * z / (4 * n * n))
    lo, hi = ((middle + side * half) / (1 + z * z / n) for side in (-1, 1))
    return {"value": p, "lo": float(max(lo, 0)), "hi": float(min(hi, 1)), "n": n}


# -- the signal ---------------------------------------------------------------------------
def frame_db(x: np.ndarray, hop: int = 120) -> np.ndarray:
    """Level of 10 ms windows every 5 ms."""
    f = np.lib.stride_tricks.sliding_window_view(np.pad(x, (0, 2 * hop)), 2 * hop)[::hop]
    return 10 * np.log10((f * f).mean(1) + 1e-10)


def speech_db(x: np.ndarray) -> float:
    """Mean level of the frames within 40 dB of the loudest one."""
    db = frame_db(x)
    return float(10 * np.log10(np.mean(10 ** (db[db > db.max() - 40] / 10))))


def add_noise(x: np.ndarray, snr: float, sid: str) -> np.ndarray:
    """Pink noise ``snr`` dB below the speech level; the same noise for every reading of ``sid``."""
    n = max(len(x), 10 * FS)
    s = np.fft.rfft(np.random.default_rng(zlib.crc32(sid.encode())).standard_normal(n))
    s[1:] /= np.sqrt(np.arange(1, len(s)))
    s[0] = 0
    noise = np.fft.irfft(s, n)[: len(x)]
    y = x + noise / noise.std() * 10 ** ((speech_db(x) - snr) / 20)
    return (y * min(1.0, 0.97 / np.abs(y).max())).astype(np.float32)


def split_long(x: np.ndarray, limit: float = 28.0) -> list[np.ndarray]:
    """Pieces below Whisper's 30 s, cut at the quietest point of the second half."""
    if len(x) <= limit * FS:
        return [x]
    half = int(limit * FS / 2)
    cut = half + int(np.argmin(frame_db(x[half : 2 * half]))) * 120
    return [x[:cut], *split_long(x[cut:], limit)]


def silences(x: np.ndarray) -> np.ndarray:
    """Seconds of every silence inside the utterance (40 dB below its loudest frame)."""
    db = frame_db(x)
    gaps = np.diff(np.flatnonzero(db > db.max() - 40)) - 1
    return gaps[gaps > 0] * 120 / FS


def count_clicks(x: np.ndarray) -> int:
    """Isolated spikes above 9 kHz: four times higher than anything within 15 ms on both sides.

    Stop consonants and creaky voice have such spikes too, but weaker ones. At this limit 0 to
    0.4% of the teacher's clips have a hit, depending on the voice; a wrong sample of 0.2 inside
    the speech is found in 87%, a jump of 0.3 in 80% of the cases, smaller ones are not.
    """
    if len(x) < FS // 10:
        return 0
    s = np.fft.rfft(x)
    s *= np.clip((np.fft.rfftfreq(len(x), 1 / FS) - 8500) / 1000, 0, 1)
    ms = FS // 1000
    y = np.abs(np.fft.irfft(s, len(x)))
    peak = y[: len(y) // ms * ms].reshape(-1, ms).max(1)
    v = np.lib.stride_tricks.sliding_window_view(np.pad(peak, 15, mode="edge"), 31)
    around = np.maximum(v[:, :14].max(1), v[:, 17:].max(1))
    hit = (peak > 0.03) & (peak > 4 * around)
    return int(np.sum(hit & ~np.append(False, hit[:-1])))


def inspect_audio(x: np.ndarray, expected_s: float) -> dict:
    """Signal checks of one clip; ``problems`` names the limits it breaks."""
    out: dict = {"seconds": len(x) / FS, "problems": []}
    if not np.isfinite(x).all():
        out["problems"].append("nan")
        x = np.nan_to_num(x)
    db = frame_db(x) if len(x) else np.array([-100.0])
    if db.max() < -50:
        out["problems"].append("silent")
        return out
    on = np.flatnonzero(db > db.max() - 40)
    out["silence_s"] = float(silences(x).max(initial=0))
    out["speech_s"] = float((on[-1] - on[0] + 1) * 120 / FS)
    out["length_ratio"] = out["speech_s"] / expected_s
    out["level_db"], out["clicks"] = speech_db(x), count_clicks(x)
    full = np.flatnonzero(np.diff(np.r_[0, np.abs(x) >= 0.98, 0]))
    out["clip_run"] = int((full[1::2] - full[::2]).max(initial=0))
    if out["silence_s"] > LIMITS["silence_s"]:
        out["problems"].append("silence")
    if not LIMITS["length"][0] <= out["length_ratio"] <= LIMITS["length"][1]:
        out["problems"].append("length")
    if out["clicks"]:
        out["problems"].append("click")
    if out["clip_run"] >= LIMITS["clip_run"]:
        out["problems"].append("clipping")
    return out


def count_pauses(x: np.ndarray) -> int:
    return int((silences(x) >= PAUSE_S).sum())


def comma_pauses(x: np.ndarray, ipa: str) -> tuple[int, int]:
    """(commas with a pause, commas) inside a sentence.

    Counted per clip, not matched one by one: a pause elsewhere can stand in for a missing one.
    """
    commas = sum(t in ",;:—" for t in tokenize_ipa(ipa)[:-1])
    return min(count_pauses(x), commas), commas


# -- what a recognizer heard --------------------------------------------------------------
def count_errors(ref_ipa: str, heard: str) -> dict[str, tuple[int, int]]:
    """(errors, total) of phoneme tokens, syllables, tones of rightly heard syllables, and of
    every phoneme class.

    A clip counts at most 100% errors: a hallucinated long transcript is not worse than nothing.
    """
    from rapidfuzz.distance import Levenshtein

    hyp_ipa = phonemize_vi(heard)
    score = score_ipa(ref_ipa, hyp_ipa)
    ref = [t for t in tokenize_ipa(ref_ipa) if t not in _IGNORED]
    hyp = [t for t in tokenize_ipa(hyp_ipa) if t not in _IGNORED]
    n = max(len(ref), 1)
    ref_syl, hyp_syl = _syllables(ref_ipa), _syllables(hyp_ipa)
    out = {
        "per": (min(round(score.per * n), n), n),
        "ser": (min(Levenshtein.distance(ref_syl, hyp_syl), len(ref_syl)), len(ref_syl)),
        "ter": (score.tone_errors, score.tone_total),
    }
    wrong = {op.src_pos for op in Levenshtein.editops(ref, hyp) if op.tag != "insert"}
    for name in (*CLASSES, "vowel"):
        at = [i for i, t in enumerate(ref) if _CLASS_OF.get(t, "vowel") == name]
        out[name] = (sum(i in wrong for i in at), len(at))
    return out


def heard_syllable(ref_ipa: str, heard: str, at: int) -> tuple[tuple[str, ...], str] | None:
    """What the recognizer heard in the place of syllable ``at``: (sounds, tone) or None."""
    from rapidfuzz.distance import Levenshtein

    ref, hyp = _syllables(ref_ipa), _syllables(phonemize_vi(heard))
    for op in Levenshtein.opcodes(ref, hyp):
        if op.src_start <= at < op.src_end and op.tag in ("equal", "replace"):
            return hyp[op.dest_start + at - op.src_start]
    return None


def alike(want: str, got: str, region: str | None) -> bool:
    """Heard as intended, or as a sound that the accent of the region does not tell apart from it:
    hỏi and ngã, final n and ng, final t and c in the south, r and d in the north."""
    from data.vi.check_phones import MERGED

    return want == got or any({want, got} <= same for same in MERGED.get(region, ()))


def score_pair(row: dict, heard: str, region: str | None = None) -> tuple[bool, bool]:
    """(the contrast of a minimal-pair sentence was heard, the whole word was heard)."""
    ref = _syllables(row["ipa"])[row["at"]]
    got = heard_syllable(row["ipa"], heard, row["at"])
    if got is None or not got[0]:
        return False, False
    part = {"coda": lambda s: s[0][-1], "onset": lambda s: s[0][0]}.get(row["kind"], lambda s: s[1])
    return alike(part(ref).strip("<>"), part(got).strip("<>"), region), ref == got


def score_pair_published(word: str, heard: str) -> bool:
    """The rule of tiny-voca-vi for its 48 sentences: the last word heard has the right tone."""
    words = re.sub(r"[^\w\s]", " ", heard).split()

    def tone(w: str) -> str:
        return "".join(c for c in unicodedata.normalize("NFD", w) if c in TONE_MARKS)

    return bool(words) and tone(words[-1]) == tone(word)


# -- the judge: a recognizer without a language model -------------------------------------
def align_tokens(logp: np.ndarray, ids: np.ndarray, seg: np.ndarray) -> np.ndarray:
    """Frames per token from the judge's own log-probabilities [T, classes] (Viterbi search).

    ``seg`` are the classes of the tokens. Known sounds last at least one frame; pauses (class
    0) may be missing; symbols of foreign words (class -100) match any sound or none; tone
    tokens take no time.
    """
    states: list[list] = []  # [token, may be missing, log-probability per frame]
    for i, c in enumerate(seg):
        if ids[i] in TONE_IDS:
            continue
        e = logp[:, c] if c >= 0 else logp.max(1) - 1.0
        if c <= 0 and states and states[-1][1]:  # neighbours that may be missing are one state
            states[-1][2] = np.maximum(states[-1][2], e)
        else:
            states.append([i, c <= 0, e])
    n_t, n_s = len(logp), len(states)
    durs = np.zeros(len(ids), dtype=np.int64)
    may_skip = np.array([s[1] for s in states])
    if n_t < n_s - may_skip.sum():  # far too short: nothing to align
        at = np.linspace(0, n_s, n_t, endpoint=False).astype(int)
        np.add.at(durs, [states[i][0] for i in at], 1)
        return durs
    e = np.stack([s[2] for s in states], axis=1)
    skip = np.where(np.append(False, may_skip[:-1]), 0.0, -np.inf)
    score = np.full(n_s, -np.inf)
    score[0] = e[0, 0]
    if may_skip[0]:
        score[1] = e[0, 1]
    back = np.zeros((n_t, n_s), dtype=np.int8)
    ways = np.full((3, n_s), -np.inf)
    for t in range(1, n_t):
        ways[0], ways[1, 1:], ways[2, 2:] = score, score[:-1], score[:-2] + skip[2:]
        back[t] = ways.argmax(0)
        score = ways.max(0) + e[t]
    i = n_s - 1
    if may_skip[i] and score[i - 1] > score[i]:
        i -= 1
    for t in range(n_t - 1, -1, -1):
        durs[states[i][0]] += 1
        i -= back[t, i]
    return durs


def judge_clip(model, wav: np.ndarray, ids: np.ndarray) -> list[list]:
    """[role, intended, heard, syllable, probability of the intended one] of every onset, glide,
    nucleus, coda and tone. The segments are found by the judge itself, the same way for the
    teacher and for us."""
    import torch

    from training.vi.recognizer import score_segments, token_labels

    n = max(len(wav) // HOP, 1)
    x = np.pad(wav, (0, HOP))[: n * HOP]
    with torch.no_grad():
        logp = model(torch.from_numpy(x).to(next(model.parameters()).device)[None])[0][0]
    seg = token_labels(torch.from_numpy(ids)[None])[0][0].numpy()
    durs = align_tokens(logp.float().log_softmax(-1).cpu().numpy(), ids, seg)
    rows = score_segments(model, x, ids, durs)
    keys = ("role", "target", "pred", "syllable")
    return [[*(r[k] for k in keys), round(r["p"], 4)] for r in rows]


# -- closeness to the teacher -------------------------------------------------------------
def warp(a: np.ndarray, b: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Dynamic time warping of two feature sequences [T, D]: frame pairs along the best path."""
    cost = np.sqrt(np.maximum((a * a).sum(1)[:, None] + (b * b).sum(1) - 2 * a @ b.T, 0.0))
    n, m = cost.shape
    total = np.full((n + 1, m + 1), np.inf)
    total[0, 0] = 0.0
    for d in range(n + m - 1):  # one anti-diagonal at a time
        i = np.arange(max(0, d - m + 1), min(n, d + 1))
        j = d - i
        best = np.minimum(np.minimum(total[i, j], total[i, j + 1]), total[i + 1, j])
        total[i + 1, j + 1] = cost[i, j] + best
    i, j, path = n, m, []
    while i and j:
        path.append((i - 1, j - 1))
        step = np.argmin((total[i - 1, j - 1], total[i - 1, j], total[i, j - 1]))
        i, j = i - (step != 2), j - (step != 1)
    return tuple(np.array(path[::-1]).T)


def clip_features(wav: np.ndarray, coarse_f0: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Speech frames [T, 24] of the mel-cepstrum without the level, and their F0 (0 = unvoiced).

    Silence before and after the speech is cut off, pauses inside stay.
    """
    from data.features import compute_log_energy_80hz, extract_80hz_features
    from data.vi.f0 import refine_f0

    n = len(coarse_f0)
    f0, energy = refine_f0(wav, coarse_f0), compute_log_energy_80hz(wav, n)
    on = np.flatnonzero(energy > energy.max() - np.log(100))
    speech = slice(on[0], on[-1] + 1)
    return extract_80hz_features(wav, n, f0=f0)["mcep"][speech, 1:25], f0[speech]


def compare_features(x: tuple, ref: tuple) -> dict[str, tuple[float, float]]:
    """A reading against the teacher's reading of the same sentence (``clip_features`` of both)."""
    (a, f0), (b, ref_f0) = x, ref
    i, j = warp(a, b)
    mcd = 10 / np.log(10) * np.sqrt(2 * ((a[i] - b[j]) ** 2).sum(1))
    out = {"mcd": (mcd.sum(), len(mcd)), "length": (len(a), len(b))}
    voiced = (f0[i] > 0) & (ref_f0[j] > 0)
    p, q = np.log(f0[i][voiced]), np.log(ref_f0[j][voiced])
    if len(p) >= 20:
        out["f0_rmse"] = (((12 / np.log(2) * (p - q)) ** 2).sum(), len(p))
        out["f0_corr"] = (np.corrcoef(p, q)[0, 1], 1)
        # Below 1: the reading is flatter than the teacher's, so its tones are closer together.
        out["f0_spread"] = (p.std(), q.std())
    names = ("mcd", "length", "f0_rmse", "f0_corr", "f0_spread")
    return {k: tuple(map(float, out.get(k, (0, 0)))) for k in names}


def speaker_similarity(rows: list[dict], emb: np.ndarray, ref_rows: list[dict], ref: np.ndarray):
    """Cosine with the mean teacher embedding of the own voice, and of the other voices, from
    the other sentences only."""

    def unit(e: np.ndarray) -> np.ndarray:
        return e / np.linalg.norm(e, axis=-1, keepdims=True)

    ref, emb, own, other = unit(ref), unit(emb), [], []
    for r, e in zip(rows, emb):
        by_voice: dict[str, list] = {}
        for q, u in zip(ref_rows, ref):
            if q["sid"] != r["sid"]:
                by_voice.setdefault(q["voice"], []).append(u)
        sims = {v: float(e @ unit(np.mean(us, axis=0))) for v, us in by_voice.items()}
        own.append([sims.get(r["voice"], 0.0), float(r["voice"] in sims)])
        rest = [s for v, s in sims.items() if v != r["voice"]]
        other.append([float(np.mean(rest)) if rest else 0.0, float(bool(rest))])
    return own, other


# -- text normalization -------------------------------------------------------------------
def expand(pattern: str) -> list[str]:
    """All readings of a pattern: "ba( phút|)" -> ["ba phút", "ba"]."""
    parts = re.split(r"\(([^()]*\|[^()]*)\)", pattern)
    choices = [p.split("|") if i % 2 else [p] for i, p in enumerate(parts)]
    return [" ".join("".join(c).split()) for c in itertools.product(*choices)]


def spoken(ipa: str) -> tuple[str, ...]:
    return tuple(t for t in tokenize_ipa(ipa) if t not in _IGNORED)


def score_normalizer(cases: list[dict]) -> list[dict]:
    """Is the reading one of the expected ones (same phonemes)? For raw sea-g2p and for ours."""
    pipeline = textnorm_vi._pipeline()
    out = []
    for c in cases:
        if "expected" not in c:
            continue
        want = {
            spoken(pipeline.g2p.convert(e.lower(), prefer_vi=True)) if e else ()
            for e in expand(c["expected"])
        }
        out.append({
            **c, "read": normalize_vi(c["text"]),
            "raw_ok": spoken(pipeline.run(c["text"], punc_norm=True)) in want,
            "ok": spoken(phonemize_vi(c["text"])) in want,
        })
    return out
