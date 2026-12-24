"""Quality control of the teacher clips: do two recognizers hear the text, and is the signal sane?

    python -m data.vi.qc_asr --audio runs/vi/audio

Appends one row per clip to qc.jsonl. Clips that have a row are skipped, so a run can be stopped
and started again, and what synthesize_vieneu --retry-failed replaced is scored again.

PhoWhisper listens to every clip. It hears Vietnamese tones better than Whisper large-v3, but it
cannot write foreign words. Whisper large-v3 listens to the clips in which PhoWhisper missed
something, and a word counts as heard if either transcript has it. Foreign words only need
something in their place, because recognizers spell names in their own way.

If exactly the words that were missed in an earlier try of the sentence are missed again, the clip
is kept: the recognizers do not know these words, or the voice has no clearer way to say them.
Two takes with the same slip of the tongue are unlikely.
"""
from __future__ import annotations

import argparse
import json
import random
import sys
import time
from collections import Counter, defaultdict, deque
from collections.abc import Iterator
from concurrent.futures import ThreadPoolExecutor
from functools import lru_cache
from itertools import islice
from pathlib import Path
from typing import NamedTuple

import numpy as np

from vivut.text.textnorm_vi import _PUNCT, TONE_TOKENS, phonemize_vi, tokenize_ipa
from data.vi.asr import GAP_S, WINDOW_S, Transcriber, score_ipa
from data.vi.synthesize_vieneu import frame_db, open_append, read_jsonl

# Phonemes that sound the same in an accent: a recognizer can only guess which one was meant.
SAME_SOUND = {"Bắc": {"ɹ": "z"}, "Nam": {"<nga>": "<hoi>"}}
MAX_PAUSE_S = 0.8  # the slowest voice pauses 0.4 s at a comma and 0.75 s once in 100 clips
MIN_LEVEL_DB = -35.0  # clips are written at -20 dB, only a silent one stays far below


# --------------------------------------------------------------------------- words


@lru_cache(maxsize=1 << 17)
def words(ipa: str) -> tuple[tuple[str, ...], ...]:
    """Phoneme tokens of each word, without punctuation and English stress marks."""
    out: list[tuple[str, ...]] = []
    cur: list[str] = []
    for tok in [*tokenize_ipa(ipa), " "]:
        if tok == " " or tok in _PUNCT:
            if cur:
                out.append(tuple(cur))
                cur = []
        elif tok not in "ˈˌ":
            cur.append(tok)
    return tuple(out)


def is_vietnamese(word: tuple[str, ...]) -> bool:
    return any(t in TONE_TOKENS for t in word)


class Look(NamedTuple):
    """What one transcript says about a clip."""

    hyp: str
    missed: frozenset[int]  # words of the reference that were not heard
    extra: int  # words that are not in the reference
    skipped: bool  # somewhere fewer words were heard than were written

    @property
    def clean(self) -> bool:
        return not self.missed and not self.extra


def look(ref_ipa: str, hyp: str, region: str = "") -> Look:
    from rapidfuzz.distance import Levenshtein

    same = SAME_SOUND.get(region, {})
    ref, heard = (
        [tuple(same.get(t, t) for t in w) for w in words(ipa)]
        for ipa in (ref_ipa, phonemize_vi(hyp))
    )
    blocks: list[list[int]] = []  # neighbouring edits: [ref start, ref end, hyp start, hyp end]
    for op in Levenshtein.opcodes(ref, heard):
        if op.tag == "equal":
            continue
        if blocks and blocks[-1][1] == op.src_start and blocks[-1][3] == op.dest_start:
            blocks[-1][1], blocks[-1][3] = op.src_end, op.dest_end
        else:
            blocks.append([op.src_start, op.src_end, op.dest_start, op.dest_end])
    missed: set[int] = set()
    extra, skipped = 0, False
    for a, b, c, d in blocks:
        vietnamese = {i for i in range(a, b) if is_vietnamese(ref[i])}
        foreign = b - a - len(vietnamese)
        missed |= vietnamese if d > c else set(range(a, b))
        extra += max(0, (d - c) - (b - a) - 2 * foreign)  # one name may be heard as three words
        skipped |= d - c < b - a
    return Look(hyp, frozenset(missed), extra, skipped)


def judge(looks: list[Look], before: list[frozenset[int]]) -> tuple[bool, frozenset[int]]:
    """(the text was read, words that no look heard); ``before``: the same from earlier tries."""
    missed = frozenset.intersection(*(x.missed for x in looks))
    if min(x.extra for x in looks):
        return False, missed
    known = len(missed) <= 2 and missed <= frozenset().union(*before)
    return not missed or (known and not any(x.skipped for x in looks)), missed


# --------------------------------------------------------------------------- signal


def measure(x: np.ndarray) -> tuple[float, float, float]:
    """(level in dB, longest inner pause in s, speech time without pauses in s)."""
    db = frame_db(x)
    loud = np.nonzero(db > np.percentile(db, 98) - 35)[0]
    gaps = (np.diff(loud) - 1) * 0.005
    pauses = gaps[gaps >= 0.15]
    speech = (loud[-1] - loud[0] + 1) * 0.005 - pauses.sum()
    return float(np.percentile(db, 90)), float(pauses.max(initial=0.0)), float(speech)


def text_size(ipa: str) -> tuple[int, int]:
    """(syllables, phrases) of a sentence."""
    vowels = set("aəɛeioɔuyæɑɜɪʊʌɐᵻAIOWY")
    syllables = 0
    for w in words(ipa):
        if is_vietnamese(w):
            syllables += sum(t in TONE_TOKENS for t in w)
        else:
            syllables += max(1, sum(t[0] in vowels for t in w))
    return syllables, 1 + sum(ipa.rstrip(".?!…").count(c) for c in ",;:.!?…—")


class Rate:
    """How long a voice normally speaks for a text."""

    def __init__(self, sizes: list[tuple[int, int]], speech: list[float]):
        x, y = np.asarray(sizes, float), np.asarray(speech)
        keep = np.ones(len(y), bool)
        for _ in range(5):  # refit without the clips that are far off
            self.coef = np.linalg.lstsq(x[keep], y[keep], rcond=None)[0]
            pred = x @ self.coef
            keep = np.abs(y - pred) <= 0.2 * np.abs(pred) + 0.1
            if keep.sum() < 2:
                break

    def outlier(self, size: tuple[int, int], speech: float) -> bool:
        """99% of good clips stay within 60% of this tolerance; every phrase adds to it, because
        the words of a list are read slowly."""
        pred = float(np.dot(size, self.coef))
        return abs(speech - pred) > 0.15 * (pred + size[1])


def signal_faults(x: np.ndarray, ipa: str, rate: Rate) -> list[str]:
    level, pause, speech = measure(x)
    faults = {
        "silence": level < MIN_LEVEL_DB,
        "clipping": np.mean(np.abs(x) > 0.99) > 1e-4,
        "pause": pause > MAX_PAUSE_S,
        "rate": rate.outlier(text_size(ipa), speech),
    }
    return [name for name, bad in faults.items() if bad]


# --------------------------------------------------------------------------- run


def read_clip(audio: Path, row: dict) -> np.ndarray:
    import soundfile as sf

    return sf.read(str(audio / row["audio_path"]), dtype="float32")[0]


def fit_rates(audio: Path, rows: list[dict], per_voice: int = 300) -> dict[str, Rate]:
    by_voice = defaultdict(list)
    for r in rows:
        by_voice[r["voice"]].append(r)
    rates = {}
    with ThreadPoolExecutor(4) as pool:
        for voice, clips in by_voice.items():
            some = random.Random(0).sample(clips, min(per_voice, len(clips)))
            speech = pool.map(lambda r: measure(read_clip(audio, r))[2], some)
            rates[voice] = Rate([text_size(r["ipa"]) for r in some], list(speech))
    return rates


def rounds_of(todo: list[dict], seconds: float) -> Iterator[list[dict]]:
    """Clips of one voice and of all lengths, about ``seconds`` of audio per round."""
    todo = sorted(todo, key=lambda r: (r["voice"], r["id"][::-1]))
    part, room = [], seconds
    for i, r in enumerate(todo):
        part.append(r)
        room -= r["duration_s"] + GAP_S
        if room <= 0 or i + 1 == len(todo) or todo[i + 1]["voice"] != r["voice"]:
            yield part
            part, room = [], seconds


def listen(audio: Path, todo: list[dict], transcribe: Transcriber,
           batch_size: int) -> Iterator[tuple]:
    """(row, samples, transcript) of every clip, several clips per window."""

    def one_round(part: list[dict]) -> list[tuple]:
        wavs = [read_clip(audio, r) for r in part]
        hyps = transcribe.packed(wavs, [r["ipa"] for r in part], batch_size=batch_size)
        return list(zip(part, wavs, hyps))

    t0, n = time.time(), 0
    with ThreadPoolExecutor(2) as pool:  # one round is prepared while the GPU works on the other
        # Two full batches; a little less than fits, because no window can be filled completely.
        rounds = rounds_of(todo, 2 * batch_size * (WINDOW_S - 1))
        pending = deque(pool.submit(one_round, part) for part in islice(rounds, 2))
        while pending:
            part = pending.popleft().result()
            pending.extend(pool.submit(one_round, p) for p in islice(rounds, 1))
            yield from part
            n, dt = n + len(part), max(time.time() - t0, 1e-3)
            print(f"  {n}/{len(todo)} clips, {n / dt:.1f} clips/s, "
                  f"{(len(todo) - n) / n * dt / 60:.0f} min left", flush=True)


def main(argv: list[str] | None = None) -> int:
    sys.stdout.reconfigure(encoding="utf-8")
    ap = argparse.ArgumentParser(description="Check the teacher clips with two recognizers")
    ap.add_argument("--audio", required=True, help="Directory with metadata.jsonl")
    ap.add_argument("--voices", default="data/vi/voices.json")
    ap.add_argument("--first", default="runs/vi/asr/phowhisper-medium-ct2",
                    help="Recognizer for every clip: vinai/PhoWhisper-medium for CTranslate2")
    ap.add_argument("--second", default="large-v3",
                    help='Recognizer for clips with missed words; "none": the first one decides alone')
    ap.add_argument("--limit", type=int, default=0, help="Score only the first N clips")
    ap.add_argument("--device", default="cuda")
    args = ap.parse_args(argv)
    on_cpu = {"device": "cpu", "compute_type": "int8"} if args.device == "cpu" else {}

    audio = Path(args.audio)
    rows = read_jsonl(audio / "metadata.jsonl")
    voices = json.loads(Path(args.voices).read_text(encoding="utf-8"))
    region = {v["name"]: v["region"] for v in voices}
    done = {r["id"] for r in read_jsonl(audio / "qc.jsonl")}
    before = defaultdict(list)
    for r in read_jsonl(audio / "qc_failed.jsonl"):
        before[r["id"]].append(frozenset(r["missed"]))
    todo = [r for r in rows if r["id"] not in done][: args.limit or None]
    print(f"{len(rows)} clips, {len(done)} scored, {len(todo)} to do", flush=True)
    if not todo:
        return 0
    rates = fit_rates(audio, rows)
    kept, reasons = Counter(), Counter()

    def finish(out, row: dict, x: np.ndarray, looks: list[Look]) -> None:
        read, missed = judge(looks, before[row["id"]])
        faults = ([] if read else ["words"]) + signal_faults(x, row["ipa"], rates[row["voice"]])
        scores = [score_ipa(row["ipa"], phonemize_vi(k.hyp)) for k in looks]
        best = min(range(len(looks)), key=lambda i: scores[i].per)
        out.write(json.dumps({
            "id": row["id"], "hyp": looks[best].hyp, "per": round(scores[best].per, 4),
            "tone_errors": scores[best].tone_errors, "tone_total": scores[best].tone_total,
            "ok": not faults, "reason": ",".join(faults), "missed": sorted(missed),
            "extra": min(k.extra for k in looks),
        }, ensure_ascii=False) + "\n")
        out.flush()
        kept[row["voice"]] += not faults
        reasons.update(faults)

    # The first transcripts of clips that wait for the second recognizer, kept for a restart.
    waiting = audio / "qc_first.jsonl"
    first = {(r["id"], r["attempt"]): r["hyp"] for r in read_jsonl(waiting)}

    def take(row: dict) -> tuple[str, int]:
        return row["id"], row.get("attempt", 0)

    t0 = time.time()
    with open_append(audio / "qc.jsonl") as out:
        new = [r for r in todo if take(r) not in first]
        if new:
            print(f"first look at {len(new)} clips: {args.first}", flush=True)
            recognizer = Transcriber(args.first, **{"compute_type": "float16", **on_cpu})
            with open_append(waiting) as wait:
                for row, x, hyp in listen(audio, new, recognizer, 16):
                    seen = look(row["ipa"], hyp, region[row["voice"]])
                    if seen.clean or args.second == "none":
                        finish(out, row, x, [seen])
                    else:
                        first[take(row)] = hyp
                        kept_row = {"id": row["id"], "attempt": take(row)[1], "hyp": hyp}
                        wait.write(json.dumps(kept_row, ensure_ascii=False) + "\n")
                        wait.flush()
        again = [r for r in todo if take(r) in first]
        if again:
            print(f"second look at {len(again)} clips: {args.second}", flush=True)
            recognizer = None  # one model in memory at a time
            recognizer = Transcriber(args.second, **on_cpu)
            for row, x, hyp in listen(audio, again, recognizer, 10):
                looks = [look(row["ipa"], h, region[row["voice"]]) for h in (first[take(row)], hyp)]
                finish(out, row, x, looks)
    waiting.unlink(missing_ok=True)

    dt = max(time.time() - t0, 1e-3)
    print(f"{len(todo)} clips in {dt / 60:.1f} min, {len(todo) / dt:.1f} clips/s")
    total = Counter(r["voice"] for r in todo)
    print("kept", {v: f"{kept[v]}/{n} ({kept[v] / n:.1%})" for v, n in total.items()})
    print("rejected for", dict(reasons.most_common()))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
