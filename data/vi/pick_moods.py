"""Keep the take of every line in which its mood is clearest.

    python -m data.vi.pick_moods measure --takes runs/vi/moods/takes
    python -m data.vi.pick_moods raised --takes runs/vi/moods/takes
    python -m data.vi.pick_takes score --takes runs/vi/moods/takes --raised runs/vi/moods/takes/raised.json \
        --ears runs/vi/recognizer/loss.pt runs/vi/recognizer/loss_b.pt
    python -m data.vi.pick_moods pick --takes runs/vi/moods/takes

Speech that is chosen for the lowest recognition error is flat, and people like it least (see
EMOTION_RESEARCH.md). So what the recognizers hear, who speaks and the signal only pass or fail a take.
Of the takes that pass, the one is kept that is furthest from the neutral reading of the same words by
the same voice, in the direction of the mood.

``measure`` adds measures.jsonl: the numbers of training.vi.mood_metrics and the WeSpeaker embedding of
every take. It needs the coarse F0 of the takes (data.vi.f0). ``raised`` finds out by how much a mood
raises a voice: the recognizers would take that for wrong tones, see data.vi.psola.

The rule of ``pick``
  1. A take fails if a sound or tone is heard as another one, a syllable is missing, there is something
     before or after the text, a long pause or a bad signal, or the length is unusual for the voice in
     this mood (as in pick_takes); if the transcript of qc_asr has other words; if another voice is
     nearer than the own one, or the take is far from the others of its voice and mood. The recognizers
     of sounds have learned from the voices of VieNeu and hear mistakes in nine of ten clips of VoxCPM2 in
     which PhoWhisper or a zipformer find none. So for that teacher only the transcripts count, and all of
     its takes are transcribed.
  2. Every number of a take is compared with the mean of the neutral readings of the line, in units of
     the difference between two neutral readings of one line. WANTED says which way each mood goes; the
     sum is the score of the take. A neutral reading with a wrong sound is not kept, but it still tells
     how high and how fast the voice reads the line, so it counts in this mean. Most lines have only one.
  3. A line counts as neutral if its best take scores no higher than 95% of the neutral takes do
     against each other. A flat clip with the name of a mood would teach that the mood is flat, so such a
     line goes to again.jsonl, and after MOST_TAKES it is dropped.
  4. Neutral lines keep the take nearest to the middle of the voice.
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

from data.vi.mood_takes import MOODS, NEUTRAL
from data.vi.pick_takes import ROLES, judge, size, usual_confusions
from data.vi.qc_asr import Rate
from data.vi.synthesize_vieneu import open_append, read_jsonl, write_jsonl

# Which way a mood goes, from studies of acted speech (Vietnamese: glad and angry are higher and louder than
# neutral, sad is lowest and slowest; tone languages lean on timbre, loudness and pace more than on
# pitch). The numbers are those of mood_metrics. "level" is how loud the teacher was before all clips were
# set to one level: it tells how well VoxCPM2 acted (mood_refs study), but VieNeu is equally loud in all
# moods, so it has no say in the choice of takes. The melody (range, motion) counts most in the lively
# moods, because only half of it arrives in our small model, which cannot tell from the text where it goes up.
WANTED = {
    "vui": {"range": 1.5, "pitch": 1.0, "motion": 0.8, "tilt": 0.7, "pace": 0.4, "level": 0.4, "breath": -0.3},
    "an_can": {"pace": -1.0, "pitch": -0.8, "tilt": -0.7, "motion": -0.4, "final": -0.4, "breath": 0.4, "level": -0.3},
    "buon": {"pace": -1.0, "range": -0.7, "level": -0.7, "tilt": -0.7, "breath": 0.7, "pitch": -0.5},
    "ngac_nhien": {"range": 1.5, "pitch": 1.0, "motion": 1.0, "final": 0.7, "level": 0.3},
    "gap": {"pace": 1.2, "pause": -0.5, "pitch": 0.5, "level": 0.5, "tilt": 0.5},
    "buc": {"tilt": 1.0, "range": 0.8, "motion": 0.8, "level": 0.8, "pace": 0.5, "dynamics": 0.5, "final": -0.3},
}
# Two neutral readings of a line never count as closer than this.
LEAST = {"pitch": 0.3, "range": 0.5, "final": 0.8, "motion": 2.0, "pace": 2.0, "pause": 1.0, "level": 0.3,
         "dynamics": 0.2, "tilt": 0.5, "breath": 0.2}
MOST = 4.0  # differences count up to here, in one number
# Gentle speech is only a little slower, lower and softer than neutral speech (about 10% and one semitone);
# further on it is sad.
ENOUGH = {"an_can": 2.5}
# A number this far from the usual one of the mood: the measurement or the take is broken. Not so for pauses:
# most takes have none, so any natural pause would be "strange"; MAX_PAUSE_S is their limit.
STRANGE = 6.0
FLAT = 95  # percent of the neutral takes that a take in a mood must beat
MAX_PAUSE_S = 1.2  # sad and gentle speech pauses longer than the 0.8 s of pick_takes
FAR = 4.0  # robust deviations of the likeness to the own group
RAISED = 0.8  # semitones from which on the recognizers also listen to a mood at the usual height
MOST_TAKES = 16
UNHEARD = "voxcpm2"  # the system whose sounds our recognizers cannot judge


# --- measuring ---------------------------------------------------------------------------------


def _profile(task: tuple) -> dict | None:
    """The numbers of one clip. (path, coarse F0, syllables)"""
    from data.vi.align import read_wav
    from data.vi.f0 import refine_f0
    from training.vi.mood_metrics import profile

    path, contour, syllables = task
    x = read_wav(path)
    p = profile(x, refine_f0(x, contour), syllables)
    return p and {k: round(v, 3) for k, v in p.items()}


def embed(rows: list[dict], root: Path, device: str, batch: int = 32) -> list[list[float]]:
    """Unit WeSpeaker vectors. Clips of about the same length are cut to the shortest of a batch."""
    import torch

    from data.features import FS
    from data.vi.align import read_wav
    from training.perceptual import SpeakerEmbedding

    model = SpeakerEmbedding().to(device).eval()
    order = sorted(range(len(rows)), key=lambda i: rows[i]["duration_s"])
    out: list = [None] * len(rows)
    for k in range(0, len(order), batch):
        part = order[k : k + batch]
        wavs = [read_wav(root / rows[i]["audio_path"]) for i in part]
        n = min(map(len, wavs))
        with torch.no_grad():
            y = model(torch.from_numpy(np.stack([w[:n] for w in wavs])).to(device), FS)
        for i, e in zip(part, torch.nn.functional.normalize(y, dim=-1).cpu().numpy()):
            out[i] = [round(float(v), 4) for v in e]
    return out


def measure(args: argparse.Namespace) -> None:
    takes, t0 = args.takes, time.time()
    done = {r["id"] for r in read_jsonl(takes / "measures.jsonl")}
    contours = np.load(takes / "f0.npz")
    known = set(contours.files)
    rows = [r for r in read_jsonl(takes / "metadata.jsonl") if r["id"] not in done and r["id"] in known]
    print(f"{len(done)} takes measured, {len(rows)} to do", flush=True)
    with open_append(takes / "measures.jsonl") as f, ProcessPoolExecutor(args.workers) as pool:
        for k in range(0, len(rows), 4096):
            part = rows[k : k + 4096]
            tasks = [(takes / r["audio_path"], contours[r["id"]], r["n_syll"]) for r in part]
            profiles = pool.map(_profile, tasks, chunksize=16)
            for r, p, e in zip(part, profiles, embed(part, takes, args.device)):
                f.write(json.dumps({"id": r["id"], "profile": p, "voice": e}) + "\n")
            f.flush()
            print(f"{k + len(part)}/{len(rows)} takes ({time.time() - t0:.0f} s)", flush=True)


def raise_of_moods(rows: list[dict], measures: dict[str, dict], least: float = RAISED) -> dict[str, float]:
    """{take: semitones} for the takes of a voice, mood and reference that are higher or lower than the
    neutral readings of the same lines. One number for all of them, so that a wrong tone stays wrong."""
    pitch = {i: m["profile"]["pitch"] for i, m in measures.items() if m["profile"]}
    calm = defaultdict(list)
    for r in rows:
        if r["mood"] == NEUTRAL and r["id"] in pitch:
            calm[r["voice"], r["text"]].append(pitch[r["id"]])
    groups = defaultdict(list)
    for r in rows:
        if r["mood"] != NEUTRAL:
            groups[r["voice"], r["mood"], r.get("ref")].append(r)
    out = {}
    for own in groups.values():
        away = [pitch[r["id"]] - np.mean(calm[r["voice"], r["text"]]) for r in own
                if r["id"] in pitch and (r["voice"], r["text"]) in calm]
        if away and abs(np.median(away)) >= least:
            out |= {r["id"]: round(float(np.median(away)), 2) for r in own}
    return out


def raised(args: argparse.Namespace) -> None:
    rows = read_jsonl(args.takes / "metadata.jsonl")
    found = raise_of_moods(rows, {r["id"]: r for r in read_jsonl(args.takes / "measures.jsonl")})
    (args.takes / "raised.json").write_text(json.dumps(found), encoding="utf-8")
    groups = {f"{r['voice']} {r['mood']} {r.get('ref')}": found[r["id"]] for r in rows if r["id"] in found}
    print(f"{len(found)} of {len(rows)} takes belong to a mood that raises or lowers the voice")
    for name, semitones in sorted(groups.items()):
        print(f"  {name}: {semitones:+.1f} semitones")


# --- the rule ----------------------------------------------------------------------------------


def spread(x: np.ndarray) -> np.ndarray:
    """Robust standard deviation of the columns."""
    return 1.4826 * np.median(np.abs(x - np.median(x, 0)), 0)


class Directions:
    """How far a take is from the neutral readings of its line, for one voice."""

    def __init__(self, neutral: dict[str, np.ndarray], names: list[str]) -> None:
        """``neutral``: numbers of the neutral takes [n, names] of every line."""
        self.names, self.mean = names, {line: x.mean(0) for line, x in neutral.items()}
        pairs = [(x - x.mean(0)) * np.sqrt(len(x) / (len(x) - 1)) for x in neutral.values() if len(x) > 1]
        rest = np.concatenate(pairs) if pairs else np.zeros((0, len(names)))
        if len(rest) < 10:  # too few lines were read twice: use the difference between lines
            rest = np.array(list(self.mean.values()))
        self.unit = np.maximum(spread(rest), [LEAST[n] for n in names])
        self.neutral = neutral
        self.limits: dict[str, float] = {}  # of flat, which goes through all neutral takes

    def weights(self, mood: str) -> np.ndarray:
        w = np.array([WANTED[mood].get(n, 0.0) for n in self.names])
        return w / np.linalg.norm(w)

    def steps(self, line: str, x: np.ndarray) -> np.ndarray:
        """Differences to the neutral readings, 1 = as much as two neutral readings differ."""
        return (x - self.mean[line]) / self.unit

    def score(self, mood: str, steps: np.ndarray) -> float:
        most = ENOUGH.get(mood, MOST)
        return float(np.clip(steps, -most, most) @ self.weights(mood))

    def flat(self, mood: str) -> float:
        """The score that FLAT percent of the neutral takes stay below, each against the others."""
        if mood not in self.limits:
            scores = [self.score(mood, (x[i] - np.delete(x, i, 0).mean(0)) / self.unit)
                      for x in self.neutral.values() if len(x) > 1 for i in range(len(x))]
            self.limits[mood] = float(np.percentile(scores, FLAT)) if len(scores) >= 20 else 1.5
        return self.limits[mood]


def voice_faults(rows: list[dict], voice: dict[str, np.ndarray]) -> dict[str, str]:
    """{take: fault} of the takes that sound like somebody else."""
    centre, out = {}, {}
    for v in {r["voice"] for r in rows}:
        own = [voice[r["id"]] for r in rows if r["voice"] == v and r["mood"] == NEUTRAL and r["id"] in voice]
        if own:
            centre[v] = np.mean(own, 0) / np.linalg.norm(np.mean(own, 0))
    groups = defaultdict(list)
    for r in rows:
        if r["id"] in voice:
            groups[r["voice"], r["mood"]].append(r["id"])
    for (v, _), ids in groups.items():
        e = np.array([voice[i] for i in ids])
        middle = e.mean(0) / np.linalg.norm(e.mean(0))
        near = e @ middle
        limit = np.median(near) - FAR * max(float(spread(near)), 0.02)
        for i, x, own in zip(ids, e, near):
            others = [float(x @ c) for name, c in centre.items() if name != v]
            if v in centre and others and max(others) > float(x @ centre[v]):
                out[i] = "another voice"
            elif own < limit:
                out[i] = "voice changed"
    return out


def right_words(verdict: dict | None, others: list[dict]) -> bool:
    """Has the transcript the words of the line? Up to two words that it has in no take of the line are words
    that the transcriber does not know. What qc_asr thinks of the pace does not count: it compares with
    neutral speech, and sad speech is slow."""
    if verdict is None:
        return True
    missed = set(verdict["missed"])
    unknown = set.intersection(*(set(v["missed"]) for v in others)) if len(others) > 1 else set()
    return not verdict["extra"] and (not missed or (len(missed) <= 2 and missed == unknown))


def choose(rows: list[dict], scores: dict[str, dict], measures: dict[str, dict], verdicts: dict[str, dict],
           usual: set[tuple] = frozenset()) -> tuple[list[dict], list[dict], Counter, dict, list[dict]]:
    """(the best take of each clip, clips that need more takes, why takes failed, numbers per group, what
    was found out about every take)"""
    names = sorted({k for w in WANTED.values() for k in w} - {"level"})
    known = {r["id"] for r in rows}
    x = {i: np.array([m["profile"][n] for n in names]) for i, m in measures.items() if m["profile"] and i in known}
    strangers = voice_faults(rows, {i: np.array(m["voice"]) for i, m in measures.items()})
    spoken = defaultdict(list)
    for r in rows:
        if "speech" in scores.get(r["id"], {}):
            spoken[r["voice"], r["mood"]].append(scores[r["id"]])
    sizes = {said: size(said) for said in {s["said"] for own in spoken.values() for s in own}}
    rates = {k: Rate([sizes[s["said"]] for s in own], [s["speech"] for s in own]) for k, own in spoken.items()}

    transcripts = defaultdict(list)
    for r in rows:
        if r["id"] in verdicts:
            transcripts[r["clip"]].append(verdicts[r["id"]])
    why: Counter = Counter()
    good: dict[str, bool] = {}
    tells: dict[str, bool] = {}  # its melody and pace can be trusted, whatever the sounds are
    judged = {r["id"]: {"id": r["id"], "faults": []} for r in rows}
    for r in rows:
        s, i = scores.get(r["id"]), r["id"]
        if s is None or i not in x:
            faults = ["not measured"]
        elif "segments" not in s:
            faults = s["faults"]
        else:
            rate = rates[r["voice"], r["mood"]]
            faults, _, _ = judge(s, r["voice"], usual, float(np.dot(sizes[s["said"]], rate.coef)))
            faults = [f for f in faults if f != "pause"] + ["pause"] * (s["pause"] > MAX_PAUSE_S)
            if r.get("system") == UNHEARD:
                faults = [f for f in faults if f.split()[0] not in (*ROLES, "syllable")]
        if i in strangers:
            faults = [*faults, strangers[i]]
        if not right_words(verdicts.get(i), transcripts[r["clip"]]):
            faults = [*faults, "other words"]
        good[i], judged[i]["faults"] = not faults, faults
        tells[i] = i in x and all(f.split()[0] in ROLES for f in faults)
        why["takes"] += 1
        why["failed"] += bool(faults)
        why.update({f.split()[0] if f.split()[0] in ROLES else f for f in faults})

    neutral: dict[str, dict[str, list]] = defaultdict(lambda: defaultdict(list))
    for r in rows:
        if r["mood"] == NEUTRAL and tells[r["id"]]:
            neutral[r["voice"]][r["text"]].append(x[r["id"]])
    ways = {v: Directions({t: np.array(a) for t, a in lines.items()}, names) for v, lines in neutral.items()}

    by_clip = defaultdict(list)
    for r in rows:
        by_clip[r["clip"]].append(r)
    steps = {r["id"]: ways[r["voice"]].steps(r["text"], x[r["id"]]) for r in rows
             if good[r["id"]] and r["voice"] in ways and r["text"] in ways[r["voice"]].mean}
    usual_steps = {}
    for key in {(r["voice"], r["mood"]) for r in rows}:
        if own := [steps[r["id"]] for r in rows if (r["voice"], r["mood"]) == key and r["id"] in steps]:
            usual_steps[key] = np.median(own, 0), np.maximum(spread(np.array(own)), 1.0)

    best, again, kept = [], [], defaultdict(list)
    sober = np.array([n != "pause" for n in names])
    for clip, takes in by_clip.items():
        voice, mood = takes[0]["voice"], takes[0]["mood"]
        left = []
        for r in takes:
            if r["id"] in steps:
                middle, width = usual_steps[voice, mood]
                away = np.abs(steps[r["id"]] - middle) / width
                if away[sober].max() > STRANGE:
                    why["strange numbers"] += 1
                    judged[r["id"]]["faults"] = ["strange numbers"]
                    continue
                score = -float(away.mean()) if mood == NEUTRAL else ways[voice].score(mood, steps[r["id"]])
                judged[r["id"]] |= {"mood_score": round(score, 2),
                                    "clear": bool(mood == NEUTRAL or score > ways[voice].flat(mood))}
                left.append((score, r["id"], r))
        left.sort(key=lambda t: (-t[0], t[1]))
        if left and judged[left[0][1]]["clear"]:
            score, i, r = left[0]
            best.append({**r, "mood_score": round(score, 2), "n_takes": len(takes),
                         "steps": {n: round(float(v), 2) for n, v in zip(names, steps[i])}})
            kept[voice, mood].append(steps[i])
            continue
        why["clips that stay neutral" if left else "clips without a good take"] += 1
        if len(takes) < MOST_TAKES and takes[0]["kind"] != "partner":
            again.append({"clip": clip, "takes": len(takes)})
    table = {k: dict(zip(names, np.mean(v, 0).round(2).tolist())) for k, v in kept.items()}
    return best, again, why, table, list(judged.values())


def pick(args: argparse.Namespace) -> None:
    takes = args.takes
    rows = read_jsonl(takes / "metadata.jsonl")
    scores, measures = ({r["id"]: r for r in read_jsonl(takes / f"{n}.jsonl")} for n in ("scores", "measures"))
    verdicts = {r["id"]: r for r in read_jsonl(takes.with_name("asr") / "qc.jsonl")}
    # What a voice often says instead of a sound is its accent, but only if it does so in neutral speech.
    calm = {r["id"] for r in rows if r["mood"] == NEUTRAL}
    usual = usual_confusions([s for i, s in scores.items() if i in calm], {r["clip"]: r["voice"] for r in rows})
    (takes / "usual.json").write_text(json.dumps(sorted(usual), ensure_ascii=False), encoding="utf-8")
    best, again, why, table, judged = choose(rows, scores, measures, verdicts, usual)
    write_jsonl(takes / "judged.jsonl", judged)
    write_jsonl(takes / "picked.jsonl", best)
    write_jsonl(takes / "again.jsonl", again)
    asr = takes.with_name("asr")  # qc_asr reads metadata.jsonl of a directory
    asr.mkdir(exist_ok=True)
    fine = {r["id"] for r in judged if not r["faults"]}
    listen = {r["id"]: r for r in [*best, *(r for r in rows if r.get("system") == UNHEARD and r["id"] in fine)]}
    write_jsonl(asr / "metadata.jsonl", [{**r, "audio_path": f"../{takes.name}/{r['audio_path']}"}
                                         for r in listen.values()])
    clips = Counter((r["mood"], r["voice"]) for r in {r["clip"]: r for r in rows}.values())
    kept = Counter((r["mood"], r["voice"]) for r in best)
    print(f"{len(best)} of {sum(clips.values())} clips have a take, {len(again)} should get more")
    print("mean difference to the neutral reading of the same line, 1 = as much as two neutral readings differ")
    for (mood, voice), n in sorted(clips.items(), key=lambda t: (MOODS.index(t[0][0]), t[0][1])):
        numbers = "  ".join(f"{k} {v:+.1f}" for k, v in table.get((voice, mood), {}).items())
        print(f"  {mood:11s}{voice:14s}{kept[mood, voice]:5d} of {n:5d} ({kept[mood, voice] / n:4.0%})  {numbers}")
    print("why takes failed: " + ", ".join(f"{k} {n}" for k, n in why.most_common()))
    print(f"{sum(i not in verdicts for i in listen)} takes wait for qc_asr")


def main(argv: list[str] | None = None) -> int:
    sys.stdout.reconfigure(encoding="utf-8")
    ap = argparse.ArgumentParser(description="Keep the take of every line in which its mood is clearest")
    ap.add_argument("step", choices=["measure", "raised", "pick"])
    ap.add_argument("--takes", type=Path, default=Path("runs/vi/moods/takes"))
    ap.add_argument("--device", default=None, help="default: cuda if there is one")
    ap.add_argument("--workers", type=int, default=8)
    args = ap.parse_args(argv)
    if args.device is None and args.step == "measure":
        import torch

        args.device = "cuda" if torch.cuda.is_available() else "cpu"
    {"measure": measure, "raised": raised, "pick": pick}[args.step](args)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
