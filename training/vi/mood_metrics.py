"""The measurements of ``training.vi.evaluate_moods``: plain functions on arrays and lists.

A clip becomes ten numbers (``FEATURES``). What a mood does to a voice is the difference to neutral
speech of the same voice and the same text, so the tones of the words cancel out.
"""
from __future__ import annotations

import zlib
from itertools import combinations

import numpy as np

from vivut.engine.style import MOODS as TAGS
from training.vi.eval_metrics import FS, HOP, frame_db, speech_db

NEUTRAL = "neutral"  # in the corpora
MOODS = {NEUTRAL: "bình thường", **TAGS}  # name in files: how people and the tags write it
# name: (label, unit). Differences between two readings are differences of these numbers.
FEATURES = {
    "pitch": ("Cao độ", "nửa cung"),
    "range": ("Độ rộng cao độ", "nửa cung"),
    "final": ("Cao độ cuối câu so với cả câu", "nửa cung"),
    "motion": ("Giọng lên xuống nhanh", "nửa cung/giây"),
    "pace": ("Tốc độ đọc", "%"),
    "pause": ("Thời gian ngắt", "% của câu"),
    "level": ("Độ to", "dB"),
    "dynamics": ("Chênh lệch to nhỏ trong câu", "dB"),
    "tilt": ("Độ sáng, căng của giọng", "dB"),
    "breath": ("Tiếng hơi trong giọng", "dB"),
}
# The level is left out: the clips of the training data are all set to the same one.
HEARD = tuple(f for f in FEATURES if f != "level")
PAUSE_S = 0.15


# -- one clip -----------------------------------------------------------------------------
def _pauses(x: np.ndarray) -> tuple[float, float]:
    """(seconds from the first to the last sound, seconds of pauses in between)."""
    on = np.flatnonzero((db := frame_db(x)) > db.max() - 40)
    gaps = (np.diff(on) - 1) * 120 / FS
    return (on[-1] - on[0] + 1) * 120 / FS, float(gaps[gaps >= PAUSE_S].sum())


def _voiced_frames(x: np.ndarray, voiced: np.ndarray, size: int = 1024) -> np.ndarray:
    """[voiced frames, size] windowed samples around the centre of every voiced 12.5 ms frame."""
    centre = np.flatnonzero(voiced) * HOP + HOP // 2
    padded = np.pad(x, size)
    return padded[centre[:, None] + size - size // 2 + np.arange(size)] * np.hanning(size)


def harmonics_db(frames: np.ndarray, f0: np.ndarray) -> float:
    """How far the harmonics stand out of the noise between them: mean height (dB) of the ripple
    with the period of the pitch in the spectrum (cepstral peak). Breath fills the gaps."""
    spectrum = 20 * np.log10(np.abs(np.fft.rfft(frames, 2048)) + 1e-7)
    lag = np.arange(FS // 1000, FS // 35)  # samples; lag q is a pitch of FS / q, creak included
    ripple = 2 * np.fft.irfft(spectrum, 2048)[:, lag]
    near = np.abs(lag / (FS / np.maximum(f0, 40.0))[:, None] - 1) < 0.1
    return float((np.where(near, ripple, -np.inf).max(1) - np.median(ripple, 1)).mean())


def profile(x: np.ndarray, f0: np.ndarray, syllables: int) -> dict[str, float] | None:
    """The numbers of ``FEATURES`` for a clip. ``f0``: Hz per 12.5 ms frame, 0 = no pitch.

    None when there is too little voice to say anything.
    """
    f0 = np.asarray(f0, dtype=np.float64)[: len(x) // HOP]
    voiced = f0 > 0
    if voiced.sum() < 12 or not syllables:
        return None
    st = np.where(voiced, 12 * np.log2(np.maximum(f0, 1.0) / 100.0), np.nan)
    pitch = st[voiced]
    step = np.abs(np.diff(st))  # NaN beside unvoiced frames; above 2 semitones: a tracking error
    step = step[step < 2]
    seconds, pause = _pauses(x)
    frames = _voiced_frames(x, voiced)
    power = (np.abs(np.fft.rfft(frames, axis=1)) ** 2).mean(0)
    hz = np.fft.rfftfreq(frames.shape[1], 1 / FS)
    low, high = (power[(hz >= a) & (hz < b)].sum() for a, b in ((50, 1000), (1000, 5000)))
    loud = 10 * np.log10((frames**2).mean(1) + 1e-10)
    return {
        "pitch": float(np.median(pitch)),
        "range": float(np.subtract(*np.percentile(pitch, [90, 10]))),
        "final": float(pitch[-20:].mean() - np.median(pitch)),
        "motion": float(step.mean() * FS / HOP) if len(step) else 0.0,
        "pace": float(100 * np.log(syllables / max(seconds - pause, 0.05))),
        "pause": float(100 * pause / seconds),
        "level": speech_db(x),
        "dynamics": float(np.std(loud)),
        "tilt": float(10 * np.log10(high / low)),
        "breath": -harmonics_db(frames, f0[voiced]),
    }


def move_pitch(x: np.ndarray, f0: np.ndarray, height: float, width: float = 1.0) -> np.ndarray:
    """The clip through WORLD, ``height`` semitones higher and with ``width`` times the range.
    All else stays, and the tones keep their shapes."""
    import pyworld

    y, f0 = np.asarray(x, np.float64), np.asarray(f0, np.float64)
    at = (np.arange(len(f0)) + 0.5) * HOP / FS  # centres of the frames
    envelope, noise = pyworld.cheaptrick(y, f0, at, FS), pyworld.d4c(y, f0, at, FS)
    middle = np.median(f0[f0 > 0]) if (f0 > 0).any() else 1.0
    moved = middle * (np.maximum(f0, 1.0) / middle) ** width * 2 ** (height / 12)
    f0 = np.where(f0 > 0, np.clip(moved, 40.0, 800.0), 0.0)
    out = pyworld.synthesize(f0, envelope, noise, FS, 1000 * HOP / FS)
    out = np.concatenate([np.zeros(HOP // 2), out])[: len(x)]  # WORLD puts frame k at its start
    return np.pad(out, (0, len(x) - len(out))).astype(np.float32)


# -- mood against neutral -----------------------------------------------------------------
def partner(rows: list[dict]) -> dict[tuple, list[int]]:
    """{(voice, sentence): row numbers of the neutral readings}."""
    out: dict[tuple, list[int]] = {}
    for i, r in enumerate(rows):
        if r["mood"] == NEUTRAL:
            out.setdefault((r["voice"], r["sid"]), []).append(i)
    return out


def against_neutral(rows: list[dict], x: np.ndarray) -> tuple[list[int], np.ndarray]:
    """Row numbers of the mood clips whose text was also read neutrally by the same voice, and
    their difference to the mean of those readings."""
    neutral = partner(rows)
    at = [i for i, r in enumerate(rows)
          if r["mood"] != NEUTRAL and (r["voice"], r["sid"]) in neutral]
    ref = [x[neutral[rows[i]["voice"], rows[i]["sid"]]].mean(0) for i in at]
    return at, x[at] - np.array(ref).reshape(len(at), x.shape[1])


def by_voice(rows: list[dict], x: np.ndarray) -> np.ndarray:
    """Numbers relative to the neutral speech of the same voice, like a listener who knows the
    voice. Without neutral clips: relative to all clips of the voice."""
    out = np.array(x, dtype=np.float64)
    for voice in {r["voice"] for r in rows}:
        own = [i for i, r in enumerate(rows) if r["voice"] == voice]
        calm = [i for i in own if rows[i]["mood"] == NEUTRAL] or own
        out[own] -= x[calm].mean(0)
    return out


# -- can the mood be told? ------------------------------------------------------------------
class MoodModel:
    """Linear discriminant analysis: every mood is equally likely beforehand."""

    def __init__(self, x: np.ndarray, moods: list[str], shrink: float = 0.2) -> None:
        y = np.array(moods)
        self.moods = sorted(set(moods), key=list(MOODS).index)
        self.mean = np.array([x[y == m].mean(0) for m in self.moods])
        rest = np.concatenate([x[y == m] - x[y == m].mean(0) for m in self.moods])
        cov = rest.T @ rest / max(len(x) - len(self.moods), 1)
        # Few clips cannot fix the relations between ten numbers: pull them towards none.
        cov = (1 - shrink) * cov + shrink * np.diag(np.diag(cov)) + 1e-6 * np.eye(len(cov))
        self.weight = np.linalg.solve(cov, self.mean.T).T
        self.bias = -0.5 * (self.weight * self.mean).sum(1)

    def __call__(self, x: np.ndarray) -> list[str]:
        return [self.moods[i] for i in (x @ self.weight.T + self.bias).argmax(1)]


def sentence_fold(sid: str, folds: int = 5) -> int:
    return zlib.crc32(sid.encode()) % folds


def tell_moods(rows: list[dict], x: np.ndarray, others: list[dict] | None = None,
               other_x: np.ndarray | None = None, new_voice: bool = True) -> list[str | None]:
    """The mood of every clip as told by a model trained on ``rows`` without its sentence and,
    with ``new_voice``, without its voice. ``others``: clips of another system, told by the very
    same models. None where no model could be trained.

    The numbers must be relative to the neutral speech of each voice (``by_voice``).
    """
    judged, judged_x = (rows, x) if others is None else (others, other_x)
    said: list[str | None] = [None] * len(judged)
    fold = [sentence_fold(r["sid"]) for r in rows]
    places: dict[tuple, list[int]] = {}
    for i, r in enumerate(judged):
        where = (r["voice"] if new_voice else None, sentence_fold(r["sid"]))
        places.setdefault(where, []).append(i)
    moods = {r["mood"] for r in rows}
    for (voice, k), at in places.items():
        train = [i for i, r in enumerate(rows) if fold[i] != k and r["voice"] != voice]
        count = [sum(rows[i]["mood"] == m for i in train) for m in moods]
        if len(moods) < 2 or min(count) < 2:
            continue
        model = MoodModel(x[train], [rows[i]["mood"] for i in train])
        for i, mood in zip(at, model(judged_x[at])):
            said[i] = mood
    return said


def confusion(rows: list[dict], said: list[str | None]) -> dict[str, dict[str, int]]:
    """{mood: {what it was taken for: clips}}."""
    out: dict[str, dict[str, int]] = {}
    for r, s in zip(rows, said):
        if s is not None:
            line = out.setdefault(r["mood"], {})
            line[s] = line.get(s, 0) + 1
    return {m: out[m] for m in MOODS if m in out}


# -- the same person? -----------------------------------------------------------------------
def voice_likeness(rows: list[dict], emb: np.ndarray, ref_rows: list[dict],
                   ref: np.ndarray) -> list[dict | None]:
    """Cosine of every clip with the mean neutral embedding of each voice, taken from other
    sentences: {"own", "others": mean over the other voices, "right": the own voice is nearest}."""

    def unit(e: np.ndarray) -> np.ndarray:
        return e / np.linalg.norm(e, axis=-1, keepdims=True)

    ref, emb, out = unit(np.asarray(ref)), unit(np.asarray(emb)), []
    for r, e in zip(rows, emb):
        groups: dict[str, list] = {}
        for q, u in zip(ref_rows, ref):
            if q["sid"] != r["sid"]:
                groups.setdefault(q["voice"], []).append(u)
        like = {v: float(e @ unit(np.mean(us, 0))) for v, us in groups.items()}
        rest = [s for v, s in like.items() if v != r["voice"]]
        if r["voice"] not in like or not rest:
            out.append(None)
            continue
        own = like[r["voice"]]
        out.append({"own": own, "others": float(np.mean(rest)), "right": own > max(rest)})
    return out


# -- repeated readings ----------------------------------------------------------------------
def repeats(rows: list[dict], most: int = 3) -> list[tuple[int, int]]:
    """Pairs of row numbers that are two takes of one sentence in one voice and mood."""
    groups: dict[tuple, list[int]] = {}
    for i, r in enumerate(rows):
        groups.setdefault((r["voice"], r["mood"], r["sid"]), []).append(i)
    return [pair for at in groups.values() for pair in list(combinations(at, 2))[:most]]
