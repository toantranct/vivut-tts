"""How VieNeu gets its moods: VoxCPM2 acts them, and what it does to a voice becomes a direction.

VieNeu takes the voice, its height, brightness and breath from a speaker vector, and hardly anything from
the clip behind it. A single acted clip of VoxCPM2 often changes the voice and even the accent: cloned from
one glad clip, the northern Mai Anh read with southern finals. So many clips are averaged. The mean speaker
vector of the acted clips minus that of neutral clips of the same teacher, over many lines and all voices,
is the direction of a mood. Added to the vector of a preset voice it brings the mood and leaves the voice
alone.

    lines       work/acting/corpus.jsonl: for every mood ACTED lines whose words fit it, because VoxCPM2 takes
                most of a mood from the words, and as many neutral lines. Every voice reads each of them once.
                work/calm/corpus.jsonl: the same lines, to be read neutrally by VieNeu.
                (then mood_takes for both, align, f0, pick_moods measure)
    study       how pace, melody, timbre and level of the acted clips differ from neutral speech, and how
                clearly each clip has its mood -> work/refs/prosody.json, work/acting/clear.json
    candidates  the directions, and for every voice and mood vectors that go different distances along them:
                work/tuning/refs.json, and the lines to try them, work/tuning/corpus.jsonl
                (then mood_takes --system vieneu, align, f0, pick_takes score, pick_moods)
    settle      for every voice and mood the candidate whose best take of a line has the clearest mood
                -> work/refs/refs.json, for the whole corpus. Who has listened to them knows better than the
                numbers: --prefer names the candidates to take

    python -m data.vi.mood_refs lines --work runs/vi/moods
"""
from __future__ import annotations

import argparse
import json
import math
import sys
import zlib
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np

from data.vi.mood_takes import INSTRUCTIONS, MOODS, NEUTRAL, PARTNER
from data.vi.pick_moods import ENOUGH, LEAST, MOST, WANTED, spread
from data.vi.synthesize_vieneu import read_jsonl, write_jsonl

SYLLABLES = (6, 18)  # of the lines: clips of about 2 to 6 seconds
ACTED = {NEUTRAL: 40, "vui": 40, "an_can": 40, "buon": 40, "ngac_nhien": 40, "gap": 20, "buc": 20}
TRIED = 20  # acted lines, and as many plain ones, that the candidates of a mood read
TRIM = 0.2  # share of the clips that are left out of a mean, those furthest from it: other voices, noise
# Variants of a direction, how far to go along it (the speaker vector has the length 1), and how far to go
# towards the accent of the voice: glad, surprised, hurried or annoyed, Mai Anh became a southerner.
#   shared   the mean of all voices
#   clear    the same, from the half of the clips that have most of their mood. "Warm, caring" was hardly
#            acted at all in the other half, and the mean of all of them was no gentle voice.
#   special  "clear" without what the moods have in common, and with some of the moods in BLEND
# What tells our voices and the regions of the presets apart is taken out of all of them. Still, between the
# steps 0.25 and 0.4 Mai Anh becomes a southerner all at once (wrong sounds 1% -> 8%: -n as -ng, hoi as nga,
# -nh as -n); a hold of 0.15 keeps her northern and most of the mood, more of it flattens the melody. For Adam a
# hold does harm: he then says "v" as "d", which southerners do.
GRID = [(kind, step, hold) for kind in ("shared", "clear", "special")
        for step, hold in ((0.25, 0.0), (0.4, 0.0), (0.4, 0.15), (0.6, 0.0), (0.6, 0.35))]
# Gentle speech is slow and dark like sad speech, only less so, and VoxCPM2 hardly acts it.
BLEND = {"an_can": {"buon": 0.5}}
READ = 8  # takes of a line that the choice counts on: a candidate that often fails can still be the best
SURE = 0.85  # share of the lines that must have a clear take without a fault then
KEEP_LIKENESS = 0.9  # of the likeness of the neutral takes to the speaker
CLOSE = 0.7  # scores that differ by less are equally good, with some 15 takes behind each: then the voice counts
# Mean of the highest of k numbers from a normal distribution
HIGHEST = (0.0, 0.0, 0.564, 0.846, 1.029, 1.163, 1.267, 1.352, 1.424, 1.485, 1.539, 1.586, 1.629)


# --- lines -------------------------------------------------------------------------------------


def order(row: dict) -> int:
    """A fixed order of the lines that has nothing to do with their place in the file."""
    return zlib.crc32(row["norm"].encode())


def acting_lines(corpus: list[dict], voices: int) -> list[dict]:
    """Lines that every voice reads: for a mood as many of an assistant as of daily life."""
    rows = [r for r in corpus if len(r["voices"]) == voices and SYLLABLES[0] <= r["n_syll"] <= SYLLABLES[1]]
    out = []
    for mood in dict.fromkeys(r["mood"] for r in rows):
        kinds = defaultdict(list)
        for r in sorted((r for r in rows if r["mood"] == mood), key=order):
            if mood == NEUTRAL or r["kind"] != "shared":
                kinds[r["kind"]].append(r)
        longest = max(map(len, kinds.values()), default=0)
        turns = [r for i in range(longest) for k in kinds.values() for r in k[i : i + 1]]
        out += [{**r, "takes": 1} for r in turns[: ACTED[mood]]]
    return out


def calm_lines(acting: list[dict]) -> list[dict]:
    """The acted lines without their mood, each once."""
    lines = {r["norm"]: {**r, "id": f"{r['id']}_n", "mood": NEUTRAL, "kind": PARTNER, "takes": 2} for r in acting}
    return list(lines.values())


def tuning_lines(acting: list[dict], corpus: list[dict], moods: list[str]) -> list[dict]:
    """TRIED acted and TRIED plain lines for the candidates of every mood."""
    plain = [r["norm"] for r in acting if r["mood"] == NEUTRAL][:TRIED]
    out = [{**r, "takes": 3} for r in acting if r["norm"] in plain and r["mood"] == NEUTRAL]
    for mood in moods:
        mine = [r for r in acting if r["mood"] == mood]
        n = min(TRIED, ACTED[mood] // 2)
        shared = {r["norm"]: r for r in corpus if r["mood"] == mood and r["kind"] == "shared"}
        out += [{**r, "takes": len(GRID)} for r in (*mine[:n], *(shared[t] for t in plain[:n] if t in shared))]
    return out


# --- directions --------------------------------------------------------------------------------


def unit(x: np.ndarray) -> np.ndarray:
    return x / np.maximum(np.linalg.norm(x, axis=-1, keepdims=True), 1e-9)


def trimmed_mean(x: np.ndarray) -> np.ndarray:
    """Mean of unit vectors without the TRIM of them that agree least with it."""
    x = unit(np.asarray(x, dtype=np.float64))
    for _ in range(3):
        near = x @ unit(x.mean(0))
        x = x[near >= np.quantile(near, TRIM / 3)]
    return x.mean(0)


def directions(felt: dict[tuple[str, str], np.ndarray], neutral: dict[str, np.ndarray]) -> tuple[dict, dict]:
    """What a mood adds to a unit speaker vector: ({(voice, mood): of this voice}, {mood: mean of all})."""
    calm = {v: trimmed_mean(x) for v, x in neutral.items()}
    own = {(v, m): trimmed_mean(x) - calm[v] for (v, m), x in felt.items()}
    moods = dict.fromkeys(m for _, m in own)
    return own, {m: np.mean([d for (_, k), d in own.items() if k == m], 0) for m in moods}


def telling_apart(presets: dict[str, np.ndarray], ours: list[str], regions: dict[str, str]) -> np.ndarray:
    """Orthonormal rows that span what differs between our voices, and between the presets of the regions."""
    voices = unit(np.array([presets[v] for v in ours]))
    rows = list(voices - voices.mean(0))
    north, south = (unit(np.array([x for v, x in presets.items() if regions.get(v) == r])) if
                    r in regions.values() else np.zeros((0, voices.shape[1])) for r in ("Bắc", "Nam"))
    if len(north) > 1 and len(south) > 1:
        rows.append(north.mean(0) - south.mean(0))
    _, size, basis = np.linalg.svd(np.array(rows), full_matrices=False)
    return basis[size > 1e-6 * size[0]]


def without(way: np.ndarray, basis: np.ndarray) -> np.ndarray:
    return way - (way @ basis.T) @ basis


def moved(preset: np.ndarray, way: np.ndarray, step: float, *more: np.ndarray) -> np.ndarray:
    """The vector of a voice after a step along a direction, in parts of its own length. ``more``: further
    steps, as they are."""
    return (unit(preset) + step * unit(way) + sum(more)) * np.linalg.norm(preset)


def accent(presets: dict[str, np.ndarray], regions: dict[str, str], own: str) -> np.ndarray:
    """The direction from the presets of the other region to those of ``own``."""
    here, there = (unit(np.array([x for v, x in presets.items() if regions.get(v) == r])).mean(0)
                   for r in (own, {"Bắc": "Nam", "Nam": "Bắc"}[own]))
    return unit(here - there)


def special(acted: dict[str, np.ndarray]) -> dict[str, np.ndarray]:
    """The directions without what they have in common, blended as BLEND says."""
    common = np.mean(list(acted.values()), 0) * (len(acted) > 2)
    out = {m: unit(way - common) for m, way in acted.items()}
    return {m: way + sum((part * out[k] for k, part in BLEND.get(m, {}).items() if k in out), np.zeros(len(way)))
            for m, way in out.items()}


def agreement(own: dict[tuple[str, str], np.ndarray]) -> dict[str, dict[str, float]]:
    """{mood: {voice: cosine of its direction with the mean of the other voices}}. By chance: 0 +- 0.07."""
    out: dict[str, dict[str, float]] = defaultdict(dict)
    for (v, m), d in own.items():
        rest = [x for (w, k), x in own.items() if k == m and w != v]
        if rest:
            out[m][v] = round(float(unit(d) @ unit(np.mean(rest, 0))), 2)
    return dict(out)


def candidates(args: argparse.Namespace) -> None:
    from vieneu import Vieneu

    root, out = args.work / "acting/takes", args.work / args.tuning[0]
    takes = read_jsonl(root / "metadata.jsonl")
    # What qc found wrong, if it has listened already. The means do without the worst clips anyway.
    wrong = {r["id"] for r in read_jsonl(root / "judged.jsonl") if r["faults"]}
    voices = json.loads(args.voices.read_text(encoding="utf-8"))
    tts = Vieneu(device="cpu", precision="int8", threads=2)
    tts.engine.extract_speaker_emb(str(root / takes[0]["audio_path"]))  # loads the encoder, before the threads

    def enrol(t: dict) -> np.ndarray:
        return np.ravel(tts.engine.extract_speaker_emb(str(root / t["audio_path"])))

    kept = [t for t in takes if t["id"] not in wrong and t["duration_s"] >= 1.0]
    with ThreadPoolExecutor(args.threads) as pool:
        found = list(pool.map(enrol, kept))
    np.savez(root.with_name("vectors.npz"), ids=np.array([t["id"] for t in kept]), x=np.array(found, np.float32))
    groups = defaultdict(list)
    for t, x in zip(kept, found):
        groups[t["voice"], t["mood"]].append(x)
    neutral = {v["name"]: np.array(groups.pop((v["name"], NEUTRAL))) for v in voices}
    own, shared = directions({k: np.array(x) for k, x in groups.items()}, neutral)
    clear = json.loads((args.work / "acting/clear.json").read_text(encoding="utf-8"))
    best = defaultdict(list)  # the upper half of the clips of each voice and mood
    for t, x in sorted(zip(kept, found), key=lambda tx: (-clear.get(tx[0]["id"], -9.0), tx[0]["id"])):
        if t["mood"] != NEUTRAL and len(best[t["voice"], t["mood"]]) < len(groups[t["voice"], t["mood"]]) / 2:
            best[t["voice"], t["mood"]].append(x)
    _, acted = directions({k: np.array(x) for k, x in best.items()}, neutral)

    presets = {v["name"]: np.ravel(tts._resolve_ref(v["teacher"], None, True, True)[0]) for v in voices}
    regions = {}
    for name, p in tts._preset_voices.items():
        presets[name] = np.ravel(p["speaker_emb"])
        regions[name] = next((r for r in ("Bắc", "Nam") if f"· {r} ·" in p["description"]), "")
    basis = telling_apart(presets, [v["name"] for v in voices], regions)
    ways = {"shared": shared, "clear": acted, "special": special(acted)}
    rows = []
    for v in voices:
        rows.append({"voice": v["name"], "mood": NEUTRAL, "n": 0, "for": "vieneu", "how": {"preset": v["teacher"]}})
        for mood in shared:
            for n, (kind, step, hold) in enumerate(GRID):
                vector = moved(presets[v["name"]], without(ways[kind][mood], basis), step,
                               hold * accent(presets, regions, v["region"]))
                rows.append({"voice": v["name"], "mood": mood, "n": n, "for": "vieneu",
                             "vector": [round(float(x), 5) for x in vector],
                             "how": {"preset": v["teacher"], "direction": kind, "step": step, "hold": hold,
                                     "clips": len(groups[v["name"], mood])}})
    write_refs(out / "refs.json", rows)
    write_jsonl(out / "corpus.jsonl", tuning_lines(
        read_jsonl(args.work / "acting/corpus.jsonl"), read_jsonl(args.work / "corpus/corpus.jsonl"), list(shared)))
    alike = agreement(own)
    for mood, way in shared.items():
        left = np.linalg.norm(without(way, basis)) / np.linalg.norm(way)
        print(f"{mood:11s}length {np.linalg.norm(way):.2f}, {left:.0%} of it does not tell voices apart; each voice "
              f"against the others: {alike.get(mood)}; clips {[len(groups[v['name'], mood]) for v in voices]}; "
              f"cosine with {', '.join(f'{m} {unit(way) @ unit(w):.2f}' for m, w in shared.items() if m != mood)}")


# --- which candidate ---------------------------------------------------------------------------


def compare_candidates(takes: list[dict], judged: dict[str, dict], voice: dict[str, np.ndarray],
                       numbers: dict[str, dict]) -> dict[str, dict]:
    """{reference: {"score": mean score of the takes that passed, "passed": their share, "clear": the share
    of takes that passed and are not taken for neutral (one more of each kind is counted, because there are
    only 15 to 40 takes), "likeness": to the neutral voice, "effect": median difference of the passed takes
    to the neutral readings of the lines}}"""
    centre, calm = {}, defaultdict(list)
    for v in {t["voice"] for t in takes}:
        centre[v] = unit(np.mean([voice[t["id"]] for t in takes
                                  if t["voice"] == v and t["mood"] == NEUTRAL and t["id"] in voice], 0))
    names = sorted(next((n for n in numbers.values() if n), {}))
    for t in takes:
        if t["mood"] == NEUTRAL and numbers.get(t["id"]):
            calm[t["voice"], t["text"]].append([numbers[t["id"]][n] for n in names])
    groups = defaultdict(list)
    for t in takes:
        groups[t["ref"]].append(t)
    out = {}
    for name, own in groups.items():
        good = [t for t in own if not judged[t["id"]]["faults"] and "mood_score" in judged[t["id"]]]
        near = [float(voice[t["id"]] @ centre[t["voice"]]) for t in own if t["id"] in voice]
        away = [np.array([numbers[t["id"]][n] for n in names]) - np.mean(calm[t["voice"], t["text"]], 0)
                for t in good if numbers.get(t["id"]) and (t["voice"], t["text"]) in calm]
        out[name] = {"score": float(np.mean([judged[t["id"]]["mood_score"] for t in good])) if good else -9.0,
                     "passed": len(good) / len(own),
                     "clear": (sum(judged[t["id"]]["clear"] for t in good) + 1) / (len(own) + 2),
                     "likeness": float(np.mean(near)) if near else 0.0,
                     "effect": dict(zip(names, np.median(away, 0).round(2).tolist())) if away else {}}
    return out


def best_of(n: int, passed: float, score: float) -> tuple[float, float]:
    """(score to expect of the best of n takes of a line, share of the lines that have a take at all). Two
    takes of a line differ by about 1 (standard deviation)."""
    chance = [math.comb(n, k) * passed**k * (1 - passed) ** (n - k) for k in range(n + 1)]
    some = 1 - chance[0]
    return score + sum(c * HIGHEST[k] for k, c in enumerate(chance)) / max(some, 1e-9), some


def choose_candidates(table: dict[str, dict], n: int = READ) -> dict[tuple[str, str], str]:
    """{(voice, mood): reference} whose best of n takes has the clearest mood, among those with which
    nearly every line gets a clear take and the speaker stays the same; of several that are about as good
    the one most like the speaker. If there are none: the one that is closest to it."""
    groups = defaultdict(list)
    for name in table:
        voice, mood = name.split("/")[-1].rsplit("_", 1)[0].split("-")
        groups[voice, mood].append(name)
    out = {}
    for (voice, mood), names in groups.items():
        if mood == NEUTRAL:
            continue
        plain = max(table[k]["likeness"] for k in groups[voice, NEUTRAL])

        def lost(name: str, plain: float = plain) -> float:
            """0 = within both limits"""
            t = table[name]
            return (max(0.0, SURE - best_of(n, t["clear"], 0.0)[1])
                    + max(0.0, KEEP_LIKENESS - t["likeness"] / max(plain, 0.01)))

        least = min(map(lost, names))
        best = {k: best_of(n, table[k]["passed"], table[k]["score"])[0] for k in names if lost(k) <= least + 1e-9}
        good = [k for k in best if best[k] > max(best.values()) - CLOSE]
        out[voice, mood] = max(good, key=lambda k: (table[k]["likeness"], best[k]))
    return out


def settle(args: argparse.Namespace) -> None:
    rows, table = {}, {}
    for folder in args.tuning:
        work = args.work / folder
        takes = read_jsonl(work / "takes/metadata.jsonl")
        judged = {r["id"]: r for r in read_jsonl(work / "takes/judged.jsonl")}
        measures = read_jsonl(work / "takes/measures.jsonl")
        found = compare_candidates(takes, judged, {r["id"]: np.array(r["voice"]) for r in measures},
                                   {r["id"]: r["profile"] for r in measures})
        table |= {f"{folder}/{k}": v for k, v in found.items()}
        for r in json.loads((work / "refs.json").read_text(encoding="utf-8")):
            rows[f"{folder}/{r['voice']}-{r['mood']}_{r['n']}"] = r
    chosen = choose_candidates(table)
    for name in args.prefer:
        if name not in table or rows[name]["mood"] == NEUTRAL:
            raise SystemExit(f"there is no candidate {name}, only {', '.join(sorted(table))}")
        chosen[rows[name]["voice"], rows[name]["mood"]] = name
    first = {r["voice"]: k for k, r in reversed(rows.items()) if r["mood"] == NEUTRAL}
    keep = []
    for name in (*first.values(), *chosen.values()):
        r, t = rows[name], table[name]
        numbers = {k: round(t[k], 2) for k in ("score", "passed", "clear", "likeness")}
        how = {"candidate": name, **r["how"], **numbers, "effect": t["effect"]}
        if name in args.prefer:
            how["preferred"] = True
        if r["mood"] != NEUTRAL:
            how |= {"acted_by": "VoxCPM2, told: " + " / ".join(INSTRUCTIONS[r["mood"]])}
        keep.append({**r, "n": 0, "how": how})
    write_refs(args.work / "refs/refs.json", keep)
    order_of = {m: i for i, m in enumerate(MOODS)}
    for name in sorted(table, key=lambda k: (order_of[rows[k]["mood"]], rows[k]["voice"], -table[k]["score"])):
        t, h, r = table[name], rows[name]["how"], rows[name]
        best, some = best_of(READ, t["passed"], t["score"])[0], best_of(READ, t["clear"], 0.0)[1]
        print(f"{'*' if name in chosen.values() else ' '} {name:36s}{h.get('direction', ''):8s}"
              f"{h.get('step', 0):5.2f}{h.get('hold', 0):5.2f}  passed {t['passed']:4.0%}  clear {t['clear']:4.0%}  "
              f"likeness {t['likeness']:.2f}  best of {READ}: {best:+.1f}, a clear one for {some:4.0%} of the lines  "
              + "  ".join(f"{k} {v:+.1f}" for k, v in t["effect"].items()))


# --- what the acting did ------------------------------------------------------------------------


def from_calm(acted: list[dict], plain: list[dict], numbers: dict[str, dict]) -> tuple[list[str], dict]:
    """(names of the numbers, {(voice, mood): {id: differences of an acted clip to the neutral readings of
    its line by VieNeu}}). What the two teachers differ in on neutral lines is taken off."""
    names, calm, away = sorted(next(iter(numbers.values()))), defaultdict(list), defaultdict(dict)
    for r in plain:
        if r["mood"] == NEUTRAL and numbers.get(r["id"]):
            calm[r["voice"], r["text"]].append([numbers[r["id"]][n] for n in names])
    for r in acted:
        if (r["voice"], r["text"]) in calm and numbers.get(r["id"]):
            usual = np.mean(calm[r["voice"], r["text"]], 0)
            away[r["voice"], r["mood"]][r["id"]] = np.array([numbers[r["id"]][n] for n in names]) - usual
    offset = {v: np.median(list(clips.values()), 0) for (v, m), clips in away.items() if m == NEUTRAL}
    return names, {(v, m): {i: d - offset[v] for i, d in clips.items()} for (v, m), clips in away.items() if v in offset}


def clear_clips(names: list[str], away: dict) -> dict[str, float]:
    """{id: how far an acted clip is from neutral speech in the direction of its mood}, see pick_moods.WANTED.
    1 = as much as neutral lines differ from what is expected of them."""
    out = {}
    for (voice, mood), clips in away.items():
        if mood != NEUTRAL:
            calm = np.array(list(away[voice, NEUTRAL].values()))
            unit_of = np.maximum(spread(calm), [LEAST[n] for n in names])
            way = np.array([WANTED[mood].get(n, 0.0) for n in names])
            most = ENOUGH.get(mood, MOST)
            for i, d in clips.items():
                out[i] = round(float(np.clip(d / unit_of, -most, most) @ way / np.linalg.norm(way)), 2)
    return out


def summary(names: list[str], away: dict) -> dict[str, dict[str, dict]]:
    """{voice or "all": {mood: {number: [median, low, high]}}}; low and high: 95% of 500 resamplings."""
    rng, out = np.random.default_rng(0), defaultdict(dict)
    voices = list(dict.fromkeys(v for v, _ in away))
    for who in (*voices, "all"):
        for mood in MOODS:
            x = [list(away[v, mood].values()) for v in voices if who in (v, "all") and away.get((v, mood))]
            if x:
                y = np.concatenate(x)
                some = np.median(y[rng.integers(0, len(y), (500, len(y)))], 1)
                low, high = np.percentile(some, [2.5, 97.5], axis=0)
                out[who][mood] = {n: [round(float(v), 2) for v in t] for n, *t in
                                  zip(names, np.median(y, 0), low, high)} | {"clips": len(y)}
    return dict(out)


def study(args: argparse.Namespace) -> None:
    rows, numbers = {}, {}
    for name in ("acting", args.calm):
        folder = args.work / name / "takes"
        rows[name] = read_jsonl(folder / "metadata.jsonl")
        level = {r["id"]: r["level_db"] for r in rows[name]}
        for r in read_jsonl(folder / "measures.jsonl"):
            if r["profile"]:  # the clips are all set to one level: take the one that the teacher made
                numbers[r["id"]] = {**r["profile"], "level": level[r["id"]]}
    names, away = from_calm(rows["acting"], rows[args.calm], numbers)
    table, clear = summary(names, away), clear_clips(names, away)
    (args.work / "refs").mkdir(parents=True, exist_ok=True)
    (args.work / "refs/prosody.json").write_text(json.dumps(table, ensure_ascii=False, indent=1), encoding="utf-8")
    (args.work / "acting/clear.json").write_text(json.dumps(clear), encoding="utf-8")
    for who, moods in table.items():
        for mood, t in moods.items():
            print(f"{who:14s}{mood:11s}{t['clips']:4d}  " + "  ".join(
                f"{n} {v[0]:+.1f} ({v[1]:+.1f}, {v[2]:+.1f})" for n, v in t.items() if n != "clips"))
    said, scores = {r["id"]: r.get("instruction") for r in rows["acting"]}, defaultdict(list)
    for (_, mood), clips in away.items():
        for i in clips:
            if mood != NEUTRAL:
                scores[mood, said[i]].append(clear[i])
    print("how clear the mood is by what VoxCPM2 was told")
    for (mood, words), x in sorted(scores.items(), key=lambda t: (MOODS.index(t[0][0]), -np.mean(t[1]))):
        print(f"  {mood:11s}{np.mean(x):+.2f}  {words}")


def write_refs(path: Path, rows: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    rows = sorted(rows, key=lambda r: (r["voice"], MOODS.index(r["mood"]), r["n"]))
    path.write_text(json.dumps(rows, ensure_ascii=False, indent=1), encoding="utf-8")


def main(argv: list[str] | None = None) -> int:
    sys.stdout.reconfigure(encoding="utf-8")
    ap = argparse.ArgumentParser(description="From acted clips to the moods of VieNeu")
    ap.add_argument("step", choices=["lines", "study", "candidates", "settle"])
    ap.add_argument("--work", type=Path, default=Path("runs/vi/moods"))
    ap.add_argument("--voices", type=Path, default=Path("data/vi/voices.json"))
    ap.add_argument("--moods", nargs="+", choices=MOODS, default=list(MOODS), help="for lines")
    ap.add_argument("--threads", type=int, default=8, help="clips at once (candidates)")
    ap.add_argument("--calm", default="calm", help="study: folder below --work with the neutral readings")
    ap.add_argument("--tuning", nargs="+", default=["tuning"],
                    help="folder below --work for the candidates; settle: one or more")
    ap.add_argument("--prefer", nargs="+", default=[], metavar="FOLDER/VOICE-MOOD_N",
                    help="settle: these candidates, whatever the numbers say")
    args = ap.parse_args(argv)
    if args.step == "lines":
        voices = json.loads(args.voices.read_text(encoding="utf-8"))
        corpus = [r for r in read_jsonl(args.work / "corpus/corpus.jsonl") if r["mood"] in {NEUTRAL, *args.moods}]
        rows = acting_lines(corpus, len(voices))
        (args.work / "acting").mkdir(parents=True, exist_ok=True)
        (args.work / "calm").mkdir(exist_ok=True)
        write_jsonl(args.work / "acting/corpus.jsonl", rows)
        write_jsonl(args.work / "calm/corpus.jsonl", calm_lines(rows))
        print(f"{len(rows)} lines, {len(rows) * len(voices)} clips")
    else:
        {"study": study, "candidates": candidates, "settle": settle}[args.step](args)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
