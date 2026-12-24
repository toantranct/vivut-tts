"""Listen to the invented speakers: which clips are right, which speakers are clear and always the same person.

    python -m data.vi.clone_qc listen --work runs/vi/clone/work      # GPU: words, sounds, speaker
    python -m data.vi.clone_qc pick --work runs/vi/clone/work        # the rule, a few seconds, no GPU
    python -m data.vi.clone_qc vectors --work runs/vi/clone/work     # CPU: the speaker vector of each picked clip

``listen`` needs the alignment and the coarse F0 (data.vi.clone_align, data.vi.f0) and stores what is heard, so the
rule can be changed without listening again:

    takes/words.jsonl   what PhoWhisper writes. Several clips of a speaker share its window of 30 seconds
    takes/heard/*.npz   for every sound and tone the four likeliest classes of loss.pt and loss_b.pt, the WeSpeaker
                        vector and the numbers of the signal

judge.pt evaluates the student and must not choose what the student learns, so it has no part in this.

The accent of a speaker is not known, it is heard: a southerner says hỏi for ngã, -ng for -n and keeps r apart from
d and gi. ``accents`` measures these three for every speaker, and what the accent merges is no fault.
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np

from data.vi.asr import GAP_S, WINDOW_S, cut_transcript
from data.vi.qc_asr import look
from data.vi.synthesize_vieneu import open_append, read_jsonl, write_jsonl

ROLES = ("onset", "nucleus", "coda", "tone")
TOP = 4  # classes that are kept for each sound
SIGNAL = ("level_db", "pause", "speech", "clipped", "noise_db")


# --- words -------------------------------------------------------------------------------------


def windows_of(seconds: list[float], room: float = WINDOW_S, gap: float = GAP_S) -> list[list[int]]:
    """Clips of one speaker that are heard together, the long ones first."""
    windows: list[list[int]] = []
    left: list[float] = []
    for i in sorted(range(len(seconds)), key=lambda i: -seconds[i]):
        k = next((k for k, free in enumerate(left) if free >= seconds[i] + gap), len(left))
        if k == len(left):
            windows.append([])
            left.append(room)
        windows[k].append(i)
        left[k] -= seconds[i] + gap
    return windows


def transcribe(rows: list[dict], root: Path, model: str, device: str, batch: int = 16) -> None:
    """Add a row to words.jsonl for every take that has none."""
    from data.vi.align import read_wav
    from data.vi.asr import Transcriber

    done = {r["id"] for r in read_jsonl(root / "words.jsonl")}
    by_voice = defaultdict(list)
    for r in rows:
        if r["id"] not in done:
            by_voice[r["voice"]].append(r)
    groups = [[own[i] for i in w] for own in by_voice.values() for w in windows_of([r["duration_s"] for r in own])]
    total, n, t0 = sum(map(len, groups)), 0, time.time()
    print(f"{len(done)} takes transcribed, {total} to do in {len(groups)} windows", flush=True)
    if not groups:
        return
    listen = Transcriber(model, device=device, compute_type="float16" if device == "cuda" else "int8")
    gap = np.zeros(int(GAP_S * 24000), np.float32)

    def load(part: list[list[dict]]) -> list[np.ndarray]:
        return [np.concatenate([x for r in g for x in (read_wav(root / r["audio_path"]), gap)]) for g in part]

    size = 4 * batch
    parts = [groups[k : k + size] for k in range(0, len(groups), size)]
    with open_append(root / "words.jsonl") as f, ThreadPoolExecutor(2) as pool:
        ahead = [pool.submit(load, p) for p in parts[:2]]
        for k, part in enumerate(parts):
            wavs = ahead.pop(0).result()
            if k + 2 < len(parts):
                ahead.append(pool.submit(load, parts[k + 2]))
            for g, text in zip(part, listen(wavs, 24000, batch)):
                for r, hyp in zip(g, cut_transcript([r["ipa"] for r in g], text)):
                    f.write(json.dumps({"id": r["id"], "hyp": hyp}, ensure_ascii=False) + "\n")
                    n += 1
            f.flush()
            if k % 5 == 4 or k + 1 == len(parts):
                dt = time.time() - t0
                print(f"  {n}/{total} takes, {n / dt:.0f} a second, {(total - n) / n * dt / 60:.1f} min left", flush=True)


# --- sounds, speaker, signal -------------------------------------------------------------------


def top_classes(rows: list[dict]) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """(syllable, role, target class) [n, 3], the likeliest classes [n, TOP] and [n, 1 + TOP] probabilities, that of
    the target first."""
    from training.vi.recognizer import SEG_CLASSES, TONE_CLASSES

    rows = [r for r in rows if r["role"] in ROLES]
    what, best, p = np.zeros((len(rows), 3), np.int16), np.zeros((len(rows), TOP), np.int8), np.zeros((len(rows), 1 + TOP), np.float16)
    for k, r in enumerate(rows):
        names = TONE_CLASSES if r["role"] == "tone" else SEG_CLASSES
        what[k] = r["syllable"], ROLES.index(r["role"]), names.index(r["target"])
        best[k] = np.argsort(-r["post"])[:TOP]
        p[k] = r["p"], *r["post"][best[k]]
    return what, best, p


def hear(rows: list[dict], root: Path, ears: list[Path], vocab_path: Path, device: str) -> None:
    from vivut.text.textnorm_vi import tokens_to_ids
    from data.vi.align import fingerprint, load_vocab, model_tokens, read_wav
    from data.vi.pick_moods import embed
    from data.vi.pick_takes import signal
    from training.vi.recognizer import load_recognizer, score_clips

    folder, vocab, t0 = root / "heard", load_vocab(vocab_path), time.time()
    folder.mkdir(exist_ok=True)
    done = {i for p in folder.glob("*.npz") for i in np.load(p)["ids"]}
    aligned = {r["id"]: r for r in read_jsonl(root / "durations.jsonl")}
    todo = sorted((r for r in rows if r["id"] not in done and aligned.get(r["id"], {}).get("source") == fingerprint(r)),
                  key=lambda r: r["duration_s"])
    print(f"{len(done)} takes heard, {len(todo)} to do, {len(rows) - len(done) - len(todo)} not aligned", flush=True)
    models = [load_recognizer(p, device) for p in ears] if todo else []
    first = 1 + max((int(p.stem) for p in folder.glob("*.npz")), default=-1)
    with ThreadPoolExecutor(8) as pool:
        for n, k in enumerate(range(0, len(todo), 2048), first):
            part = todo[k : k + 2048]
            wavs = list(pool.map(lambda r: read_wav(root / r["audio_path"]), part))
            clips = [(x, np.array(tokens_to_ids(model_tokens(aligned[r["id"]]["ipa"], vocab)[1:-1], vocab)[0]),
                      np.array(aligned[r["id"]]["durs"])) for r, x in zip(part, wavs)]
            found = [[top_classes(s) for s in score_clips(m, iter(clips))] for m in models]
            numbers = [[s[key] for key in SIGNAL] for s in pool.map(signal, wavs)]
            store = {"ids": np.array([r["id"] for r in part]), "size": np.array([len(w) for w, _, _ in found[0]]),
                     "what": np.concatenate([w for w, _, _ in found[0]]), "signal": np.array(numbers, np.float32),
                     "voice": np.array(embed(part, root, device), np.float32)}
            for m, one in enumerate(found):
                store |= {f"best{m}": np.concatenate([b for _, b, _ in one]), f"p{m}": np.concatenate([p for *_, p in one])}
            np.savez(folder / f"{n:04d}.part.npz", **store)
            (folder / f"{n:04d}.part.npz").replace(folder / f"{n:04d}.npz")
            print(f"  {k + len(part)}/{len(todo)} takes ({time.time() - t0:.0f} s)", flush=True)


def listen(args: argparse.Namespace) -> None:
    root = args.work / "takes"
    rows = read_jsonl(root / "metadata.jsonl")
    if "sounds" in args.what:
        hear(rows, root, args.ears, args.vocab, args.device)
    if "words" in args.what:
        transcribe(rows, root, args.asr, args.device)


# --- accents -----------------------------------------------------------------------------------
# What an accent may merge: name -> (role, what is written, what is said instead).
MERGERS = {"nga_as_hoi": ("tone", "nga", "hoi"), "n_as_ng": ("coda", "-n", "-ŋ"), "r_as_z": ("onset", "ɹ", "z")}
MERGED_FROM = 0.3  # share of the syllables from which on a merger belongs to the accent
SOUTH = 0.5


def heard(root: Path) -> dict[str, dict]:
    """{take: {"what" [n, 3], "p" [n, ears, 53]..., "voice", signal numbers}} of all takes."""
    from training.vi.recognizer import N_SEG

    out = {}
    for path in sorted((root / "heard").glob("[0-9]*.npz")):
        if path.name.endswith(".part.npz"):
            continue
        z = dict(np.load(path))
        ears = [k[4:] for k in z if k.startswith("best")]
        ends = np.cumsum(z["size"])
        # The probabilities as a table over all classes; what is not among the likeliest is below them.
        tables = []
        for m in ears:
            t = np.full((len(z["what"]), N_SEG), 1e-6, np.float32)
            np.put_along_axis(t, z[f"best{m}"].astype(np.int64), np.maximum(z[f"p{m}"][:, 1:], 1e-6).astype(np.float32), 1)
            at = z["what"][:, 2:3].astype(np.int64)
            np.put_along_axis(t, at, np.maximum(z[f"p{m}"][:, :1], 1e-6).astype(np.float32), 1)
            tables.append(t)
        for i, end in enumerate(ends):
            part = slice(end - z["size"][i], end)
            out[str(z["ids"][i])] = {"what": z["what"][part], "p": [t[part] for t in tables], "voice": z["voice"][i],
                                     **dict(zip(SIGNAL, map(float, z["signal"][i])))}
    return out


def class_id(role: str, name: str) -> int:
    from training.vi.recognizer import SEG_CLASSES, TONE_CLASSES

    return (TONE_CLASSES if role == "tone" else SEG_CLASSES).index(name)


def accents(takes: list[dict]) -> dict[str, float]:
    """How often a speaker says the second sound where the first is written, for each of MERGERS; -1 if it never
    came up. ``takes``: what was heard in the clips of the speaker."""
    out = {}
    for name, (role, written, said) in MERGERS.items():
        a, b, share = class_id(role, written), class_id(role, said), []
        for t in takes:
            rows = (t["what"][:, 1] == ROLES.index(role)) & (t["what"][:, 2] == a)
            if rows.any():
                share.append(np.mean([p[rows, b] / (p[rows, a] + p[rows, b]) for p in t["p"]], 0))
        out[name] = round(float(np.concatenate(share).mean()), 3) if share else -1.0
    return out


# --- the rule ----------------------------------------------------------------------------------
# What an accent makes of the classes, for data.vi.check_phones.MERGED. In a coda the same sounds as elsewhere count too.
ACCENT = {"nga_as_hoi": [{"hoi", "nga"}], "n_as_ng": [{"-n", "-ŋ", "-ɲ"}, {"-t", "-c", "-k"}], "r_as_z": [{"ɹ", "z"}]}
WRONG = 1.65  # as in pick_takes: natural logarithm of the odds of another sound, the mean of both recognizers
MISSING = 0.2  # a syllable was not said if none of its sounds is this likely
STRANGER = 0.55  # share of the usual likeness to the own voice below which a clip is another voice
LENGTH_LIMIT = 0.45  # of the logarithm of the length against the usual one of this speaker
LIMITS = {"level_db": -35.0, "clipped": 1e-4, "noise_db": -30.0, "pause": 1.0}
EDGE = 20  # frames before the first and after the last sound
LEAST_RIGHT, LEAST_CLIPS = 0.6, 8  # share and number of right clips that a speaker needs
LEAST_STEADY = 0.45  # likeness of nearly all clips (all but a tenth) to the other clips of the speaker
COPY = 0.9  # likeness of two speakers, each the mean of all clips, from which on they are one


def same_sounds(accent: dict[str, float]) -> tuple[np.ndarray, np.ndarray]:
    """Two tables [target, heard] of what counts as right with this accent, for the sounds and for the tones."""
    from data.vi.check_phones import ALIKE
    from training.vi.recognizer import SEG_CLASSES, TONE_CLASSES

    groups = [s for name, sets in ACCENT.items() if accent.get(name, -1) >= MERGED_FROM for s in sets]
    out = []
    for classes in (SEG_CLASSES, TONE_CLASSES):
        table = np.eye(len(classes), len(SEG_CLASSES), dtype=bool)
        for a, name in enumerate(classes):
            good = {name}.union(*(g for g in groups if name in g))
            good |= {s for coda in good for s in ALIKE.get(coda, ())}
            for b in good & set(classes):
                table[a, classes.index(b)] = True
        out.append(table)
    return out[0], out[1]


def margins(take: dict, tables: tuple[np.ndarray, np.ndarray]) -> np.ndarray:
    """For every sound of a take the odds (natural logarithm) of the likeliest other sound, mean of the recognizers."""
    what = take["what"].astype(int)
    tone = what[:, 1] == ROLES.index("tone")
    good = np.where(tone[:, None], tables[1][np.minimum(what[:, 2], len(tables[1]) - 1)], tables[0][what[:, 2]])
    return np.mean([np.log(np.where(good, 0, p).max(1).clip(1e-6) / (p * good).sum(1).clip(1e-6)) for p in take["p"]], 0)


def unit(x: np.ndarray) -> np.ndarray:
    return x / np.maximum(np.linalg.norm(x, axis=-1, keepdims=True), 1e-9)


def likeness(voices: np.ndarray) -> np.ndarray:
    """Cosine of every clip with the mean of the others."""
    v = unit(np.asarray(voices, float))
    if len(v) < 2:
        return np.ones(len(v))
    return np.sum(v * unit(v.sum(0) - v), 1)


def lengths(rows: list[dict], takes: list[dict]) -> np.ndarray:
    """Logarithm of the length of the speech against what is usual for this speaker: so much time for a syllable, and
    some for the beginning and the end."""
    size = np.array([[r["n_syll"], 1.0 + r["ipa"].rstrip(".?!…").count(",")] for r in rows])
    speech = np.array([max(t["speech"], 0.05) for t in takes])
    keep = np.ones(len(rows), bool)
    for _ in range(4):
        coef, *_ = np.linalg.lstsq(size[keep], speech[keep], rcond=None)
        usual = np.maximum(size @ coef, 0.1)
        away = np.log(speech / usual)
        keep = np.abs(away) < max(0.25, 2 * float(np.median(np.abs(away))))
        if keep.sum() < 4:
            break
    return away


def judge_speaker(rows: list[dict], takes: list[dict], said: dict[str, str], aligned: dict[str, dict]) -> tuple[list[list[str]], dict]:
    """(the faults of each take, what is known about the speaker)"""
    accent = accents(takes)
    tables, near, away = same_sounds(accent), likeness([t["voice"] for t in takes]), lengths(rows, takes)
    south = np.mean([accent[k] for k in ("nga_as_hoi", "n_as_ng") if accent[k] >= 0] or [0.0]) > SOUTH
    region, usual = "Nam" if south else "Bắc", float(np.median(near))
    out, wrong, counted, missed, syllables = [], Counter(), Counter(), 0, 0
    for r, t, like, off in zip(rows, takes, near, away):
        faults = []
        odds = margins(t, tables)
        for role, name in enumerate(ROLES):
            mine = t["what"][:, 1] == role
            wrong[name] += int((odds[mine] > 0).sum())
            counted[name] += int(mine.sum())
            faults += [name] * int((odds[mine] > WRONG).sum() > 0)
        best = defaultdict(float)
        p_target = np.mean([p[np.arange(len(p)), t["what"][:, 2]] for p in t["p"]], 0)
        for s, role, p in zip(t["what"][:, 0], t["what"][:, 1], p_target):
            if ROLES[role] != "tone":
                best[int(s)] = max(best[int(s)], float(p))
        faults += ["syllable missing"] * any(p < MISSING for p in best.values())
        if r["id"] in said:
            seen = look(r["ipa"], said[r["id"]], region)
            missed += len(seen.missed) + seen.extra
            syllables += r["n_syll"]
            faults += ["words"] * (not seen.clean)
        a = aligned[r["id"]]
        faults += [k for k, bad in {
            "silence": t["level_db"] < LIMITS["level_db"], "clipping": t["clipped"] > LIMITS["clipped"],
            "noise": t["noise_db"] > LIMITS["noise_db"], "pause": t["pause"] > LIMITS["pause"],
            "pause inside a word": a["pauses"]["stray"], "sound outside the text": a["durs"][0] > EDGE or sum(a["durs"][-2:]) > 2 * EDGE,
            "length": abs(off) > LENGTH_LIMIT, "another voice": like < STRANGER * usual}.items() if bad]
        out.append(faults)
    about = {"accent": accent, "heard_region": region, "likeness": round(usual, 3), "steady": round(float(np.percentile(near, 10)), 3),
             "words_missed": round(missed / max(syllables, 1), 4), "right": round(float(np.mean([not f for f in out])), 3),
             **{f"wrong_{k}": round(wrong[k] / max(counted[k], 1), 4) for k in ROLES},
             "syllables_per_s": round(sum(r["n_syll"] for r in rows) / sum(t["speech"] for t in takes), 2)}
    return out, about


def pitch(contours: list[np.ndarray]) -> dict[str, float]:
    """Height of the voice in semitones above 100 Hz, its range, and how much the height differs between the clips."""
    st = [12 * np.log2(f[f > 0] / 100) for f in contours if (f > 0).sum() > 5]
    if not st:
        return {"pitch": 0.0, "pitch_range": 0.0, "pitch_moves": 0.0}
    low, high = np.percentile(np.concatenate(st), [10, 90])
    middles = [np.median(x) for x in st]
    return {"pitch": round(float(np.median(np.concatenate(st))), 2), "pitch_range": round(float(high - low), 2),
            "pitch_moves": round(float(np.std(middles)), 2)}


def too_bad(about: dict, clips: int) -> str:
    """Why a speaker cannot be learned from, or ""."""
    if about["right"] < LEAST_RIGHT:
        return "unclear"
    if about["steady"] < LEAST_STEADY:
        return "not always the same person"
    return "too few clips" if clips < LEAST_CLIPS else ""


def copies(names: list[str], centres: np.ndarray, keep: set[str]) -> dict[str, str]:
    """{speaker: the one that it sounds like} for the later one of every pair of near copies. Those in ``keep`` (held
    out for the test) stay, and the other one goes."""
    near = unit(centres) @ unit(centres).T
    out: dict[str, str] = {}
    for a, b in np.argwhere(np.triu(near > COPY, 1)):
        a, b = names[a], names[b]
        if a in out or b in out:
            continue
        if b in keep and a not in keep:
            a, b = b, a
        out[b] = a
    return out


def pick(args: argparse.Namespace) -> None:
    root = args.work / "takes"
    found, said = heard(root), {r["id"]: r["hyp"] for r in read_jsonl(root / "words.jsonl")}
    aligned = {r["id"]: r for r in read_jsonl(root / "durations.jsonl")}
    speakers = {r["name"]: r for r in read_jsonl(args.work / "speakers.jsonl")}
    by_voice = defaultdict(list)
    for r in read_jsonl(root / "metadata.jsonl"):
        if r["id"] in found:
            by_voice[r["voice"]].append(r)
    right, judged, about, why, centre = defaultdict(list), [], {}, Counter(), {}
    with np.load(root / "f0.npz") as contours:
        for voice, rows in by_voice.items():
            takes = [found[r["id"]] for r in rows]
            faults, about[voice] = judge_speaker(rows, takes, said, aligned)
            about[voice] |= pitch([contours[r["id"]] for r in rows])
            near, centre[voice] = likeness([t["voice"] for t in takes]), unit(np.sum([unit(t["voice"]) for t in takes], 0))
            taken = set()
            for r, f, like in zip(rows, faults, near):
                judged.append({"id": r["id"], "faults": f})
                why.update(f or ["right"])
                if not f and r["clip"] not in taken:
                    taken.add(r["clip"])
                    right[voice].append({**r, "likeness": round(float(like), 3)})
            about[voice]["clips"] = len(taken)
            if reason := too_bad(about[voice], len(taken)):
                about[voice]["dropped"] = reason
    left = [v for v in by_voice if "dropped" not in about[v]]
    held = {v for v in left if speakers.get(v, {}).get("held_out")}
    for v, like in copies(left, np.array([centre[v] for v in left]), held).items():
        about[v]["dropped"] = f"sounds like {like}"
    left = [v for v in left if "dropped" not in about[v]]
    C = np.array([centre[v] for v in left])
    near = C @ C.T - 2 * np.eye(len(C))
    for k, v in enumerate(left):
        others = [j for j, w in enumerate(left) if w not in held or v not in held]
        others = [j for j in others if left[j] not in held] if v in held else others
        j = max(others, key=lambda j: near[k, j])
        about[v] |= {"nearest": left[j], "nearest_likeness": round(float(near[k, j]), 3)}
    write_jsonl(root / "judged.jsonl", judged)
    write_jsonl(root / "picked.jsonl", [r for v in left for r in right[v]])
    (args.work / "about.json").write_text(json.dumps(about, ensure_ascii=False, indent=1), encoding="utf-8")
    np.savez(args.work / "centres.npz", **centre)
    print(f"{sum(not j['faults'] for j in judged)} of {len(judged)} takes are right; " + ", ".join(f"{k} {n}" for k, n in why.most_common()))
    lost = Counter((speakers.get(v, {}).get("origin", "?"), a["dropped"].split(" s0")[0]) for v, a in about.items() if "dropped" in a)
    print(f"{len(left)} of {len(by_voice)} speakers stay with {sum(len(right[v]) for v in left)} clips; dropped: "
          + (", ".join(f"{o}: {k} {n}" for (o, k), n in lost.most_common()) or "nobody"))


def vectors(args: argparse.Namespace) -> None:
    """takes/vectors.npz: what the speaker encoder of VieNeu makes of every picked take (CPU)."""
    from data.vi.speakers import enroll_files

    root = args.work / "takes"
    rows, path = read_jsonl(root / "picked.jsonl"), root / "vectors.npz"
    known = {}
    if path.exists():
        with np.load(path) as z:
            known = dict(zip(z["ids"].tolist(), z["x"]))
    new, t0 = [r for r in rows if r["id"] not in known], time.time()
    for k in range(0, len(new), 4096):
        part = new[k : k + 4096]
        known |= dict(zip([r["id"] for r in part], enroll_files([root / r["audio_path"] for r in part], args.workers)))
        np.savez(root / "vectors.part.npz", ids=np.array(list(known)), x=np.array(list(known.values()), np.float32))
        (root / "vectors.part.npz").replace(path)
        print(f"{k + len(part)}/{len(new)} clips ({time.time() - t0:.0f} s)", flush=True)


def main(argv: list[str] | None = None) -> int:
    sys.stdout.reconfigure(encoding="utf-8")
    ap = argparse.ArgumentParser(description="Which clips of the invented speakers are right")
    ap.add_argument("step", choices=["listen", "pick", "vectors"])
    ap.add_argument("--work", type=Path, required=True)
    ap.add_argument("--what", nargs="+", choices=["words", "sounds"], default=["words", "sounds"], help="for listen")
    ap.add_argument("--ears", type=Path, nargs="+",
                    default=[Path("runs/vi/recognizer/loss.pt"), Path("runs/vi/recognizer/loss_b.pt")])
    ap.add_argument("--asr", default="runs/vi/asr/phowhisper-medium-ct2")
    ap.add_argument("--vocab", type=Path, default=Path("runs/vi/vocab.json"))
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--workers", type=int, default=8, help="for vectors")
    args = ap.parse_args(argv)
    if any(p.name == "judge.pt" for p in args.ears):
        ap.error("--ears: judge.pt evaluates the student and must not choose what it learns")
    {"listen": listen, "pick": pick, "vectors": vectors}[args.step](args)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
