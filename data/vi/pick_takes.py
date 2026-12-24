"""Keep the best take of every line that the teacher read several times.

    python -m data.vi.pick_takes score --takes runs/vi/round2/takes --ears runs/vi/recognizer/loss.pt
    python -m data.vi.pick_takes pick --takes runs/vi/round2/takes
    python -m data.vi.pick_takes check --pack runs/vi/round2/pack --ears runs/vi/recognizer/loss.pt

``score`` needs the alignment and the coarse F0 of the takes (data.vi.align, data.vi.f0). One or two
recognizers judge every take; they have not heard any of them. judge.pt must not be one of them: it
evaluates the student, and it would no longer be independent if it had chosen what the student learns.
What they hear is stored in scores.jsonl, so the rule below can be changed without listening again.

The rule
  1. A take is out if a sound or tone is heard as another one (the odds of the likeliest rival
     against the intended sound, averaged over the recognizers, are above WRONG), if a syllable
     cannot be heard, if there is clipping, noise, silence, a long pause, a pause inside a word, a
     sound before or after the text, or an unusual length for this voice, or if the transcript of
     qc_asr has other words (only real sentences are transcribed, a recognizer with a language
     model cannot judge "mả, mã, mạ").
  2. The others get points: how clearly the worst and the average sound are heard, minus the
     distance from the usual length. A take is clear if no odds are above DOUBTFUL.
  3. The teacher changes its voice only a little for "?" and "!": the last syllable ends 1.1 and 0.5
     semitones higher, while two takes of the same line differ by 1.8 (standard deviation). So in a
     short line with a mark the melody decides among the clear takes: the highest end for "?", the
     highest voice for "!", and a low end for the same words with ".".
  4. A line without a clear take goes to again.jsonl, for more takes. After MOST_TAKES the best
     of the others is good enough for a sentence. A single word, a compound or a list is dropped:
     these are there to teach clear sounds.
  5. A word or two that the transcripts miss in every take of a line are words that the transcriber
     does not know. They do not count.

PhoWhisper has no part in the choice of single words, and it agrees with it: in a test of 396 takes it
wrote the right word for 74% of the clear ones and for 36% of those with a wrong sound.

``check`` listens once more to the new clips in the finished pack, with the durations and offsets
that the training will use, and changes the split of clips with a wrong sound to "rejected".
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from collections import Counter, defaultdict
from collections.abc import Iterator
from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor
from contextlib import nullcontext
from pathlib import Path

import numpy as np

from vivut.text.textnorm_vi import _PUNCT, TONE_TOKENS
from data.vi.qc_asr import Rate, is_vietnamese, measure, text_size, words
from data.vi.synthesize_vieneu import frame_db, open_append, read_jsonl, write_jsonl

ROLES = ("onset", "nucleus", "coda", "tone")
# Natural logarithms of the odds, for the average of loss.pt and loss_b.pt. Among 1,206 sounds and tones
# that were changed on purpose in clips of the first round, 97% are above WRONG. Of the others 0.3% of
# the onsets and codas are, 0.7% of the vowels and 3.2% of the tones, some of them real slips of the
# teacher. loss.pt alone is as strict with WRONG = 2.2 and DOUBTFUL = 0.95, and 0.75 for tones.
DOUBTFUL = {"onset": 0.8, "nucleus": 0.8, "coda": 0.8, "tone": 0.6}
WRONG = 1.65
MISSING = 0.2  # a syllable was not said if none of its sounds is this likely
USUAL = 0.25  # another sound is heard this often instead: the accent of the voice, not a slip
MAX_PAUSE_S, MIN_LEVEL_DB, MAX_CLIPPED = 0.8, -35.0, 1e-4
MAX_NOISE_DB = -40.0  # the quietest frames against the speech; in 99% of the clips below -50
EDGE = 20  # frames of 12.5 ms before the first and after the last sound; the clips are cut to 4 and 8
LENGTH_LIMIT = 0.35  # of the logarithm of the length against the usual one
MARKED_UP_TO = 8  # syllables: up to here the melody helps to choose the take for "?" and "!"
# Points for one standard deviation of the pitch, and the same for the low end of a statement that also
# exists as a question. In a test with three takes this put the end of the questions 2.1 semitones
# above that of the statements, instead of 0.65 without it, and the sounds stayed about as clear.
MELODY, LOW_END = 2.0, 1.0
# "Ừm", "hừm", "ờm" are often only hummed, and the recognizers know no hum.
HUMS = {("<huyen>", "y", "-m"), ("h", "<huyen>", "y", "-m"), ("<huyen>", "əː", "-m")}
SENTENCES = ("talk", "ending")
TRANSCRIBED = (*SENTENCES, "word", "series")
MOST_TAKES = 9


# --- listening ---------------------------------------------------------------------------------


def pitch(f0: np.ndarray, tokens: list[str], durs: list[int]) -> dict:
    """Pitch in semitones: the mean of the clip, and mean and last third of its last syllable."""
    ends = np.cumsum(durs)
    st = np.where(f0 > 0, 12 * np.log2(np.maximum(f0, 1.0) / 100.0), np.nan)
    tones = [i for i, t in enumerate(tokens) if t in TONE_TOKENS]
    if not tones or np.isfinite(st).sum() < 3:
        return {}
    first = tones[-1]
    last = first + 1 + (first + 2 < len(tokens) and tokens[first + 2].startswith("-"))
    x = st[ends[first] - 1 : ends[last]]
    x = x[np.isfinite(x)]
    if len(x) < 3:
        return {}
    return {"voice_mean": round(float(np.nanmean(st)), 2), "end_mean": round(float(x.mean()), 2),
            "end": round(float(x[-(len(x) // 3 or 1) :].mean()), 2), "end_tone": tokens[first]}


def heard(model, clips: Iterator[tuple], regions: list[str]) -> Iterator[list[tuple]]:
    """Per clip [(syllable, role, target, likeliest rival, margin, probability)] of its sounds."""
    from data.vi.check_phones import strongest_rival
    from training.vi.recognizer import score_clips

    for region, rows in zip(regions, score_clips(model, clips)):
        yield [(r["syllable"], r["role"], r["target"], *strongest_rival(r, region), r["p"])
               for r in rows if r["role"] in ROLES]


def lowered(task: tuple) -> np.ndarray:
    """(clip, coarse F0, semitones) -> the clip with its pitch that much lower."""
    from data.vi.f0 import refine_f0
    from data.vi.psola import shift_pitch

    x, contour, semitones = task
    return shift_pitch(x, refine_f0(x, contour), -semitones)


def signal(x: np.ndarray) -> dict:
    level, pause, speech = measure(x)
    return {"level_db": round(level, 1), "pause": round(pause, 2), "speech": round(speech, 3),
            "clipped": round(float(np.mean(np.abs(x) > 0.99)), 5),
            "noise_db": round(float(np.percentile(frame_db(x), 3)) - level, 1)}


def score(args: argparse.Namespace) -> None:
    from vivut.text.textnorm_vi import tokens_to_ids
    from data.vi.align import fingerprint, load_vocab, model_tokens, read_wav
    from training.vi.recognizer import load_recognizer

    takes, vocab, t0 = args.takes, load_vocab(args.vocab), time.time()
    voices = json.loads(args.voices.read_text(encoding="utf-8"))
    region = {v["name"]: v["region"] for v in voices}
    aligned = {r["id"]: r for r in read_jsonl(takes / "durations.jsonl")}
    contours = np.load(takes / "f0.npz")
    known = set(contours.files)
    raised = json.loads(args.raised.read_text(encoding="utf-8")) if args.raised else {}
    done = {r["id"] for r in read_jsonl(takes / "scores.jsonl")}
    todo, lost = [], []
    for r in read_jsonl(takes / "metadata.jsonl"):
        a = aligned.get(r["id"])
        ok = a is not None and a["source"] == fingerprint(r) and r["id"] in known
        if r["id"] not in done:
            (todo if ok else lost).append(r)
    todo.sort(key=lambda r: r["duration_s"])
    models = [load_recognizer(path, args.device) for path in args.ears]
    print(f"{len(done)} takes scored, {len(todo)} to do, {len(lost)} not aligned", flush=True)

    with (open_append(takes / "scores.jsonl") as f, ThreadPoolExecutor(8) as pool,
          ProcessPoolExecutor(8) if raised else nullcontext() as others):
        for r in lost:
            f.write(json.dumps({"id": r["id"], "clip": r["clip"], "faults": ["not aligned"]}) + "\n")
        for k in range(0, len(todo), 2048):
            part = todo[k : k + 2048]
            wavs = list(pool.map(lambda r: read_wav(takes / r["audio_path"]), part))
            signals = pool.map(signal, wavs)
            tokens = [model_tokens(aligned[r["id"]]["ipa"], vocab) for r in part]
            durs = [aligned[r["id"]]["durs"] for r in part]
            ids = [np.array(tokens_to_ids(t[1:-1], vocab)[0]) for t in tokens]
            clips = list(zip(wavs, ids, map(np.array, durs)))
            regions = [region[r["voice"]] for r in part]
            ears = [list(heard(m, iter(clips), regions)) for m in models]
            if high := [i for i, r in enumerate(part) if r["id"] in raised]:
                tasks = [(wavs[i], contours[part[i]["id"]], raised[part[i]["id"]]) for i in high]
                low = [(x, *clips[i][1:]) for i, x in zip(high, others.map(lowered, tasks, chunksize=16))]
                for ear, m in zip(ears, models):
                    for i, again in zip(high, heard(m, iter(low), [regions[i] for i in high])):
                        ear[i] = [min(a, b, key=lambda x: x[4]) for a, b in zip(ear[i], again)]
            for r, measured, tok, d, one, two in zip(part, signals, tokens, durs, ears[0], ears[-1]):
                first = next(i for i, t in enumerate(tok[1:], 1) if t not in _PUNCT and t != " ")
                last = next(i for i in range(len(tok) - 2, 0, -1) if tok[i] not in _PUNCT and tok[i] != " ")
                segments = [
                    [s, ROLES.index(role), target, a[3] if a[4] >= b[4] else b[3],
                     round((a[4] + b[4]) / 2, 2), round((a[5] + b[5]) / 2, 2)]
                    for a, b in zip(one, two) for s, role, target in [a[:3]]
                ]
                f.write(json.dumps({
                    "id": r["id"], "clip": r["clip"], **measured,
                    "edges": [int(sum(d[:first])), int(sum(d[last + 1 :]))],
                    "stray": aligned[r["id"]]["pauses"]["stray"], "said": aligned[r["id"]]["ipa"],
                    "segments": segments,
                    **pitch(contours[r["id"]], tok, d),
                }, ensure_ascii=False) + "\n")
            f.flush()
            print(f"{k + len(part)}/{len(todo)} takes ({time.time() - t0:.0f} s)", flush=True)


# --- the rule ----------------------------------------------------------------------------------


def usual_confusions(scores: list[dict], voice: dict[str, str]) -> set[tuple]:
    """(voice, role, target, heard) that is likelier in many of the syllables with this sound.
    Tones are left out: a voice that often misses a tone is just what we want to notice."""
    said, other = Counter(), Counter()
    for r in scores:
        for _, role, target, rival, margin, _ in r.get("segments", ()):
            said[voice[r["clip"]], role, target] += 1
            other[voice[r["clip"]], role, target, rival] += margin > 0
    tone = ROLES.index("tone")
    return {k for k, n in other.items() if k[1] != tone and n >= 10 and n > USUAL * said[k[:3]]}


def size(ipa: str) -> list[int]:
    """What the length of a clip depends on: syllables that end open, in a nasal and in a stop,
    phrases, and whether the last syllable, which is drawn out, ends in a stop."""
    kinds = [2 if any("_nhap" in t for t in w) else int(w[-1] in ("-m", "-n", "-ŋ", "-ɲ")) for w in words(ipa)]
    return [kinds.count(0), kinds.count(1), kinds.count(2), text_size(ipa)[1], int(kinds[-1:] == [2])]


def judge(r: dict, voice: str, usual: set[tuple], expected: float) -> tuple[list[str], bool, float]:
    """(faults, whether every sound is clear, points without the melody) of a take."""
    if "segments" not in r:
        return r["faults"], False, -99.0
    faults, margins, sounds, clear = [], [], defaultdict(list), True
    hummed = {k for k, w in enumerate(filter(is_vietnamese, words(r["said"]))) if w in HUMS}
    for syllable, role, target, rival, margin, p in r["segments"]:
        if syllable in hummed:
            continue
        if ROLES[role] != "tone":
            sounds[syllable].append(p)
        if (voice, role, target, rival) in usual:
            continue
        margins.append(float(min(max(margin, -4.0), 4.0)))
        clear &= margin <= DOUBTFUL[ROLES[role]]
        if margin > WRONG:
            faults.append(f"{ROLES[role]} {target} as {rival}")
    if any(len(p) > 1 and max(p) < MISSING for p in sounds.values()):
        faults.append("syllable missing")
    length = float(np.log(max(r["speech"], 0.02) / max(expected, 0.05)))
    faults += [name for name, bad in {
        "silence": r["level_db"] < MIN_LEVEL_DB, "clipping": r["clipped"] > MAX_CLIPPED,
        "noise": r["noise_db"] > MAX_NOISE_DB,
        "pause": r["pause"] > MAX_PAUSE_S, "pause inside a word": r["stray"],
        "sound outside the text": max(r["edges"]) > EDGE, "length": abs(length) > LENGTH_LIMIT,
    }.items() if bad]
    if not margins:  # only foreign words
        return faults, clear, 0.0
    return faults, clear, -0.5 * max(margins) - 0.5 * float(np.mean(margins)) - (length / 0.2) ** 2


def usual_pitch(rows: list[dict], scores: dict[str, dict]) -> dict:
    """(middle, spread) of the pitch of the statements for every voice: of the whole clip, and of the
    end for each last tone."""
    values = defaultdict(list)
    for r in rows:
        s = scores.get(r["id"], {})
        if "end" in s and r["ipa"][-1] == "." and r["source"] in SENTENCES:
            values[r["voice"], "voice_mean"].append(s["voice_mean"])
            values[r["voice"], "end", s["end_tone"]].append(s["end"])
    return {k: (float(np.median(v)), max(1.0, 1.4826 * float(np.median(np.abs(v - np.median(v))))))
            for k, v in values.items() if len(v) >= 5}


def melody(row: dict, s: dict, normal: dict, has_question: bool) -> float:
    """Points for a melody that fits the mark, only for short lines."""
    if "end" not in s or row["n_syll"] > MARKED_UP_TO:
        return 0.0

    def z(key: tuple, value: float) -> float:
        middle, spread = normal.get(key, (value, 1.0))
        return float(np.clip((value - middle) / spread, -2.5, 2.5))

    end = z((row["voice"], "end", s["end_tone"]), s["end"])
    if row["ipa"][-1] == "?":
        return MELODY * end
    if row["ipa"][-1] == "!":
        return MELODY * z((row["voice"], "voice_mean"), s["voice_mean"])
    return -LOW_END * end if has_question else 0.0


def accepted(verdict: dict | None, others: list[dict | None]) -> bool:
    """The transcript has the words of the line, except for one or two that it has in no take."""
    if verdict is None or verdict["ok"]:
        return True
    heard = [set(v["missed"]) for v in others if v]
    unknown = set.intersection(*heard) if len(heard) > 1 else set()
    return (verdict["reason"] == "words" and not verdict["extra"]
            and 0 < len(verdict["missed"]) <= 2 and set(verdict["missed"]) == unknown)


def choose(rows: list[dict], scores: dict[str, dict], verdicts: dict[str, dict],
           usual: set[tuple] = frozenset()) -> tuple[list, list, Counter]:
    """(the best take of each clip, clips that need more takes, why takes were left out)."""
    normal = usual_pitch(rows, scores)
    spoken = defaultdict(list)  # single words and lists are spoken more slowly than sentences
    for r in rows:
        if "speech" in scores.get(r["id"], {}):
            spoken[r["voice"], r["source"] in SENTENCES].append(scores[r["id"]])
    rates = {k: Rate([size(s["said"]) for s in own], [s["speech"] for s in own]) for k, own in spoken.items()}
    by_clip = defaultdict(list)
    for r in rows:
        if r["id"] in scores:
            by_clip[r["clip"]].append(r)
    questions = {(r["voice"], r["ipa"][:-1]) for r in rows if r["ipa"][-1] == "?"}
    best, again, why = [], [], Counter()
    for clip, takes in by_clip.items():
        left = []  # (clear, points, id, row, transcript)
        for r in takes:
            s = scores[r["id"]]
            rate = rates.get((r["voice"], r["source"] in SENTENCES))
            expected = float(np.dot(size(s["said"]), rate.coef)) if "said" in s else 0.0
            faults, clear, points = judge(s, r["voice"], usual, expected)
            why["takes"] += 1
            why.update({f.split()[0] if f.split()[0] in ROLES else f for f in faults})
            why["has a fault"] += bool(faults)
            why["has a doubtful sound"] += not faults and not clear
            if not faults:
                points += melody(r, s, normal, (r["voice"], r["ipa"][:-1]) in questions)
                left.append((clear, points, r["id"], r, verdicts.get(r["id"])))
        left.sort(key=lambda x: (-x[0], -x[1], x[2]))
        fine = [x for x in left if accepted(x[4], [x[4] for x in left])]
        clear = bool(fine) and fine[0][0]
        if clear or (fine and takes[0]["source"] in SENTENCES):
            _, points, _, r, verdict = fine[0]
            why["clips with a word that the transcriber does not know"] += bool(verdict and not verdict["ok"])
            best.append({**r, "points": round(points, 2), "clear": clear, "n_takes": len(takes)})
        if not clear and len(takes) < MOST_TAKES:
            again.append({"clip": clip, "takes": len(takes)})
        elif not clear and (not fine or takes[0]["source"] not in SENTENCES):
            why["clips dropped"] += 1
    return best, again, why


def pick(args: argparse.Namespace) -> None:
    takes, asr = args.takes, args.takes.with_name("asr")
    rows = read_jsonl(takes / "metadata.jsonl")
    scores = {r["id"]: r for r in read_jsonl(takes / "scores.jsonl")}
    verdicts = {r["id"]: r for r in read_jsonl(asr / "qc.jsonl")}
    usual = usual_confusions(list(scores.values()), {r["clip"]: r["voice"] for r in rows})
    (takes / "usual.json").write_text(json.dumps(sorted(usual), ensure_ascii=False), encoding="utf-8")
    best, again, why = choose(rows, scores, verdicts, usual)
    write_jsonl(takes / "picked.jsonl", best)
    write_jsonl(takes / "again.jsonl", again)
    # qc_asr reads metadata.jsonl of a directory and skips the clips that it has judged before.
    asr.mkdir(exist_ok=True)
    listen = [{**r, "audio_path": f"../{takes.name}/{r['audio_path']}"} for r in best
              if r["source"] in TRANSCRIBED]
    write_jsonl(asr / "metadata.jsonl", listen)
    clips = Counter((r["source"], r["voice"]) for r in {r["clip"]: r for r in rows}.values())
    kept = Counter((r["source"], r["voice"]) for r in best)
    print(f"{len(best)} clips have a take, {sum(r['clear'] for r in best)} a clear one; "
          f"{len(again)} clips should get more takes")
    for (source, voice), n in sorted(clips.items()):
        print(f"  {source:8s}{voice:14s}{kept[source, voice]:6d} of {n:6d} ({kept[source, voice] / n:.1%})")
    print("takes left out for: " + ", ".join(f"{k} {n}" for k, n in why.most_common()))
    print("accent, not counted: " + ", ".join(f"{v} {b} for {a}" for v, _, a, b in sorted(usual)))
    waiting = sum(r["id"] not in verdicts for r in listen)
    print(f"{waiting} picked takes were not transcribed yet")


# --- the finished pack -------------------------------------------------------------------------


def check(args: argparse.Namespace) -> None:
    from data.vi.check_phones import read_clips
    from training.vi.recognizer import load_recognizer

    voices = json.loads(args.voices.read_text(encoding="utf-8"))
    region = {v["name"]: v["region"] for v in voices}
    clips = read_jsonl(args.pack / "clips.jsonl")
    new = [c for c in clips if c.get("round") == 2]
    ears = [list(heard(load_recognizer(path, args.device), read_clips(args.pack, new),
                       [region[c["voice"]] for c in new])) for path in args.ears]
    usual = {tuple(x) for x in json.loads((args.takes / "usual.json").read_text(encoding="utf-8"))}
    bad, lines = set(), []
    right: dict[tuple, list[bool]] = defaultdict(list)
    for c, one, two in zip(new, ears[0], ears[-1]):
        hummed = {k for k, w in enumerate(filter(is_vietnamese, words(c["ipa"]))) if w in HUMS}
        for a, b in zip(one, two):
            if a[0] in hummed:
                continue
            margin, rival = (a[4] + b[4]) / 2, a[3] if a[4] >= b[4] else b[3]
            right[c["source"], c["voice"], a[1]].append(margin < 0)
            if margin > WRONG and (c["voice"], ROLES.index(a[1]), a[2], rival) not in usual:
                bad.add(c["id"])
                lines.append(f"{c['id']}  {a[1]} {a[2]} heard as {rival} ({margin:.2f}): {c['text']}")
    write_jsonl(args.pack / "clips.jsonl", [
        {**c, "split": "rejected"} if c["id"] in bad and c["split"] == "train" else c for c in clips])
    table = [f"{len(bad)} of {len(new)} new clips rejected", "", "Share of the sounds heard as intended"]
    for source, v in dict.fromkeys(k[:2] for k in right):
        shares = "  ".join(f"{role} {np.mean(right[source, v, role]):.1%}" for role in ROLES
                           if (source, v, role) in right)
        table.append(f"  {source:8s}{v:14s}{shares}")
    text = "\n".join([*table, "", *lines]) + "\n"
    (args.pack / "check_round2.txt").write_text(text, encoding="utf-8")
    print("\n".join([*table, "", *lines[:30]]))


def main(argv: list[str] | None = None) -> int:
    sys.stdout.reconfigure(encoding="utf-8")
    ap = argparse.ArgumentParser(description="Keep the best take of every line")
    ap.add_argument("step", choices=["score", "pick", "check"])
    ap.add_argument("--takes", type=Path, default=Path("runs/vi/round2/takes"))
    ap.add_argument("--pack", type=Path, default=Path("runs/vi/round2/pack"), help="for check")
    ap.add_argument("--ears", type=Path, nargs="+", default=[Path("runs/vi/recognizer/loss.pt")],
                    help="One or two recognizers, never judge.pt")
    ap.add_argument("--vocab", type=Path, default=Path("runs/vi/vocab.json"))
    ap.add_argument("--voices", type=Path, default=Path("data/vi/voices.json"))
    ap.add_argument("--raised", type=Path, metavar="JSON",
                    help="score: {take: semitones} by which a voice is higher than usual. A sound of these takes "
                         "only counts as wrong if it is also heard wrong at the usual height, see data.vi.psola")
    ap.add_argument("--device", default=None, help="default: cuda if there is one")
    args = ap.parse_args(argv)
    if len(args.ears) > 2 or any(path.name == "judge.pt" for path in args.ears):
        ap.error("--ears: one or two recognizers, and not judge.pt, which evaluates the student")
    if args.device is None and args.step != "pick":
        import torch

        args.device = "cuda" if torch.cuda.is_available() else "cpu"
    {"score": score, "pick": pick, "check": check}[args.step](args)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
