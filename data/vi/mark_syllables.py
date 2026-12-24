"""Find the syllables of the first round that the teacher did not say as written, for the second round.

    python -m data.vi.mark_syllables marks --pack runs/vi/pack --recognizers runs/vi/recognizer \
        --transcripts runs/vi/audio/qc.jsonl --out runs/vi/round2

makes three files and leaves alone those that exist:

    <recognizers>/loss_b.pt       a second pair of ears
    <out>/wrong_syllables.jsonl   {"id", "first_frame", "end_frame", "wrong"}: no loss uses these frames
    <out>/clips_to_return.jsonl   {"id"} of rejected clips to learn from after all

``check_phones`` rejects whole clips, so it takes only the clearest cases. Here a mistake costs one
syllable, so the list is looser: 2.9% of all syllables. About two thirds of them are really wrong and
the others unclear. That is an estimate from two independent classifiers, nobody has listened.

The ears
  judge.pt evaluates the student, so it must not choose what the student learns. loss.pt judges the
  half of the sentences that it was not trained on. The labels of its own half it knows by heart, the
  wrong ones too: there it marks 8 times fewer syllables. That half is judged by loss_b.pt. It has the
  input stage of loss.pt, which sees one or two frames and can remember no clip, and new upper layers
  that are trained on the other half only. After 1,000 steps it heard another tone in 7.6% of the
  syllables that loss.pt knows and in 7.4% of those that no recognizer knows, so nothing is left of the
  memory. With two or three blocks of loss.pt kept above the input stage, a third of it was.

The rule
  1. A sound or tone is marked if another one is likelier by more than MARGIN. These are about the
     strictest margins that find 95% of the sounds that were changed on purpose in 1,456 sentences: 97%
     of the onsets, 96% of the nuclei, 98% of the codas, 95% of the tones, and 92% of dropped codas.
  2. If PhoWhisper did not hear the word either, any margin above 0 is enough. It guesses from the
     context, so it misses only 5 to 18% of the wrong sounds in clips that passed qc_asr, but less than
     2% of the right ones: its silence means nothing.
  3. In the half of loss_b.pt, OWN times the margin of loss.pt is added. The memory pushes that margin
     down, but its order still tells something: PhoWhisper misses 7.7% instead of 5.5% of the nuclei
     that are marked then. The halves are random, so the same share must be wrong in both, and each
     role gets the margin that marks the same share as in the first half.
  4. A syllable of which no sound can be heard is marked as a whole.
  5. The teacher says the first syllable of a clip worse than others (88% of the tones are right, 94%
     after a pause inside a clip). first_syllables.jsonl of the first round has those with any margin
     above 0. They stay marked, but for those that only judge.pt heard as wrong (926 of 5,062).

A rejected clip returns if the list covers everything that it was rejected for: 1,089 of 1,470. The
other syllables of these clips are almost as clean as those of the kept ones (3.0% marked against
2.2%). A clip with a missing syllable stays out, because its neighbours are misaligned.

    python -m data.vi.mark_syllables first --pack runs/vi/pack --recognizers runs/vi/recognizer

makes first_syllables.jsonl in the pack of the first round, after check_phones and before the training.
Here each half is judged by the recognizer that does not know it, so judge.pt chose half of that list.

Only on the CPU, so that a second run gives the same files: about 85 minutes on 8 slow cores.

The files of the second round were made by the scripts that this module replaces. From nothing it makes
the same loss_b.pt, bit for bit, and a list in which 75 of 15,149 rows differ, 73 of them in the last
0.64 s of a clip: ``score_clips`` puts silence behind a clip only if its batch has a longer one, and
the scripts read the clips in another order. 8 more clips return (1,081 before), because the scripts
did not find what these had been rejected for.
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time
from collections import defaultdict
from collections.abc import Iterable, Iterator
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from data.vi.check_phones import MISSING, ROLES, hear, read_clips, select, strongest_rival
from data.vi.qc_asr import is_vietnamese, look, words
from data.vi.synthesize_vieneu import read_jsonl, write_jsonl
from training.vi import recognizer as R

MARGIN = {"onset": 4.0, "nucleus": 3.0, "coda": 2.0, "tone": 3.0}  # natural logarithms of the odds
OWN = 0.5
STEPS, BATCH, CROP, LR = 1400, 64, 128, 2e-3
THREADS = 8  # with another number the sums are rounded differently


# --- loss_b.pt ---------------------------------------------------------------------------------


def upper_layers(model: R.PhoneRecognizer) -> tuple[nn.Module, nn.Module]:
    """What loss_b.pt does not share with loss.pt, for the sounds and for the tones."""
    return tuple(nn.Sequential(part.blocks, part.head) for part in (model.segments, model.tones))


@torch.no_grad()
def input_stage(model: R.PhoneRecognizer, root: Path, clips: list[dict]) -> Iterator[tuple]:
    """(clip, features for the sounds, features for the tones), the longest clips first."""
    audio = np.load(root / "audio.npy", mmap_mode="r")
    left = sorted(clips, key=lambda c: c["n_frames"], reverse=True)
    segments, tones = model.segments, model.tones
    while left:
        longest = left[0]["n_frames"]
        batch, left = left[: max(1, 8000 // longest)], left[max(1, 8000 // longest) :]
        wav = np.zeros((len(batch), longest * R.HOP), dtype=np.float32)
        for x, c in zip(wav, batch):
            at, n = c["frame_off"] * R.HOP, c["n_frames"] * R.HOP
            x[:n] = audio[at : at + n].astype(np.float32) / 32768
        wav = torch.from_numpy(wav)
        x = segments.stem(segments.features(wav).transpose(1, 2)).transpose(1, 2).flatten(2)
        x, y = segments.proj(x), tones.proj(tones.features(wav))
        for c, one, two in zip(batch, x.numpy().astype(np.float16), y.numpy().astype(np.float16)):
            yield c, one[: c["n_frames"]].copy(), two[: c["n_frames"]].copy()


def train_upper(root: Path, loss: Path, steps: int = STEPS) -> R.PhoneRecognizer:
    """loss.pt with new upper layers that know only the half of the sentences it has not heard."""
    torch.manual_seed(11)
    model = R.load_recognizer(loss)  # draws random numbers too, so it stays before the next line
    fresh = R.PhoneRecognizer("loss")
    clips = [c for c in read_jsonl(root / "clips.jsonl")
             if c["split"] == "train" and R.half_of(c["id"]) == "judge"]
    t0 = time.time()
    stage = {c["id"]: (x, y) for c, x, y in input_stage(model, root, clips)}
    x_all, y_all = (np.concatenate([stage[c["id"]][k] for c in clips]) for k in (0, 1))
    del stage
    print(f"loss_b.pt: {len(clips)} clips read in {time.time() - t0:.0f} s", flush=True)

    tokens, durs = np.load(root / "tokens.npy"), np.load(root / "durs.npy")
    at = [slice(c["tok_off"], c["tok_off"] + c["n_tok"]) for c in clips]
    labels = np.concatenate(
        [np.repeat(np.stack(R._labels(tokens[s])), durs[s], axis=1) for s in at], axis=1
    ).astype(np.int64)
    count = np.bincount(labels[1][labels[1] >= 0], minlength=R.N_TONES) + 1
    tone_offsets = torch.log(torch.tensor(count / count.sum() * R.N_TONES)).float()

    upper = upper_layers(fresh)
    params = [p for part in upper for p in part.parameters()]
    opt = torch.optim.AdamW(params, lr=LR, betas=(0.9, 0.98), weight_decay=0.02)
    size = np.array([c["n_frames"] for c in clips])
    ends = np.cumsum(size)
    rng = np.random.default_rng(4)
    for step in range(steps):
        i = np.searchsorted(ends, rng.random(BATCH) * ends[-1], side="right")
        start = ends[i] - size[i] + (rng.random(BATCH) * np.maximum(size[i] - CROP + 1, 1)).astype(int)
        x, y = (np.zeros((BATCH, CROP, a.shape[1]), dtype=np.float32) for a in (x_all, y_all))
        lab = np.full((2, BATCH, CROP), R.IGNORE)
        for b, (a, end) in enumerate(zip(start, ends[i])):
            n = min(CROP, end - a)
            x[b, :n], y[b, :n], lab[:, b, :n] = x_all[a : a + n], y_all[a : a + n], labels[:, a : a + n]
        for group in opt.param_groups:
            group["lr"] = LR * min(1, (step + 1) / 100) * (
                0.01 + 0.99 * 0.5 * (1 + np.cos(np.pi * step / steps)))
        seg, tone = (torch.from_numpy(a) for a in lab)
        seg_loss = R._frame_loss(upper[0](torch.from_numpy(x)), seg, True, 0.05)
        tone_loss = R._frame_loss(upper[1](torch.from_numpy(y)) + tone_offsets, tone, False, 0.0)
        opt.zero_grad(set_to_none=True)
        (seg_loss + tone_loss).backward()
        nn.utils.clip_grad_norm_(params, 1.0)
        opt.step()
        if (step + 1) % max(1, steps // 10) == 0:
            print(f"step {step + 1} of {steps}: loss {seg_loss.item():.3f} {tone_loss.item():.3f} "
                  f"({time.time() - t0:.0f} s)", flush=True)
    for part, new in ((model.segments, fresh.segments), (model.tones, fresh.tones)):
        part.blocks, part.head = new.blocks, new.head
    return model.eval()


@torch.no_grad()
def score_upper(model: R.PhoneRecognizer, root: Path, clips: list[dict]) -> Iterator[tuple]:
    """(clip, rows of ``score_clips``), the longest clips first. Nothing stands behind the end of a clip:
    the upper layers were trained like this, while ``score_clips`` lets them see silence there."""
    tokens, durs = np.load(root / "tokens.npy"), np.load(root / "durs.npy")
    upper = upper_layers(model)
    for c, *stage in input_stage(model, root, clips):
        sums = [
            F.pad(part(torch.from_numpy(x.astype(np.float32))[None]).double().softmax(-1).cumsum(1),
                  (0, 0, 1, 0))[0].numpy()
            for part, x in zip(upper, stage)
        ]
        tok = slice(c["tok_off"], c["tok_off"] + c["n_tok"])
        yield c, R._segment_rows(tokens[tok], durs[tok], *sums)


# --- the rule ----------------------------------------------------------------------------------


def syllables(clip: dict, rows: list[dict], ids: np.ndarray, durs: np.ndarray, region: str,
              transcript: str | None) -> list[dict]:
    """The Vietnamese syllables of a clip: where they are and what the ears hear there."""
    by: dict[int, dict[str, dict]] = defaultdict(dict)
    for r in rows:
        by[r["syllable"]][r["role"]] = r
    gap, ends = np.isin(ids, R._PAUSE_IDS), np.cumsum(durs, dtype=np.int64)
    spoken = [i for i, w in enumerate(words(clip["ipa"])) if is_vietnamese(w)]
    missed = None
    # qc.jsonl has the better one of two transcripts. PhoWhisper writes in lower case, large-v3 does not,
    # and where that one was better, it is not known what PhoWhisper heard.
    if transcript is not None and transcript == transcript.lower() and len(spoken) == len(by):
        missed = look(clip["ipa"], transcript, region).missed
    out = []
    for k, parts in by.items():
        a, b = min(r["token"] for r in parts.values()), max(r["token"] for r in parts.values())
        while a > 0 and not gap[a - 1]:
            a -= 1
        while b + 1 < len(ids) and not gap[b + 1]:
            b += 1
        sounds = [parts[q]["p"] for q in ("onset", "nucleus", "coda") if q in parts]
        heard = {q: strongest_rival(parts[q], region)[1] for q in ROLES if q in parts}
        out.append({
            "id": clip["id"], "syllable": k, "tokens": (a, b),
            "first_frame": int(ends[a - 1]), "end_frame": int(ends[b]),
            "heard": heard,  # margins of the ears that do not know the clip
            "margin": heard,  # the same, plus the share of loss.pt where it knows the clip
            "missing": len(sounds) > 1 and max(sounds) < MISSING,
            "missed": missed is not None and spoken[k] in missed,
        })
    return out


def same_share(new: list[dict], known: list[dict]) -> dict[str, float]:
    """The margins that mark the same share of the second half as MARGIN marks of the first."""
    limit = {}
    for role in ROLES:
        x, y = (np.array([s["margin"][role] for s in half if role in s["margin"]]) for half in (new, known))
        limit[role] = float(np.quantile(y, 1 - np.mean(x > MARGIN[role]))) if len(y) else MARGIN[role]
    return limit


def wrong_roles(s: dict, limit: dict[str, float], before: list[str] | None = None) -> list[str]:
    """What is wrong in a syllable. ``before``: its entry in first_syllables.jsonl."""
    if s["missing"]:
        return list(s["margin"])
    wrong = [q for q, m in s["margin"].items() if m > limit[q] or (s["missed"] and s["heard"][q] > 0)]
    if before is None:
        return wrong
    # A first syllable: any margin above 0 counts, also that of loss.pt alone in a clip that it knows.
    doubt = [q for q, m in s["margin"].items() if q in wrong or s["heard"][q] > 0 or m > s["heard"][q]]
    return doubt or (before if s["missed"] else [])


def returning(marked: list[dict], faults: list[dict], rejected: set[str]) -> list[str]:
    """Rejected clips in which every fault lies in a marked syllable and no syllable is missing."""
    tokens, why = defaultdict(set), defaultdict(list)
    for s in marked:
        tokens[s["id"]].update(range(s["tokens"][0], s["tokens"][1] + 1))
    for w in faults:
        why[w["id"]].append(w)
    missing = {s["id"] for s in marked if s["missing"]} | {w["id"] for w in faults if w["role"] == "syllable"}
    return sorted(i for i in rejected - missing if i in why and all(w["token"] in tokens[i] for w in why[i]))


# --- the files ---------------------------------------------------------------------------------


def check_again(root: Path, recognizers: Path, clips: list[dict], region: dict) -> tuple[list, list]:
    """What ``check_phones`` heard: (all places where another sound is likelier, the faults it chose)."""
    others, faults = [], []
    clips = [{**c, "split": "train"} if c["split"] == "rejected" else c for c in clips]
    for role in ("loss", "judge"):
        new = [c for c in clips if c["split"] != "train" or R.half_of(c["id"]) != role]
        said, other = hear(R.load_recognizer(recognizers / f"{role}.pt"), root, new, region)
        others += other
        faults += select(said, other, region)
    return others, faults


def first_syllables(clips: list[dict], others: list[dict], ids: np.ndarray, durs: np.ndarray) -> list[dict]:
    """The first syllables of the kept training clips in which another sound is likelier."""
    by = defaultdict(list)
    for w in others:
        if w["role"] in ROLES:
            by[w["id"]].append(w)
    rows = []
    for c in clips:
        tok = slice(c["tok_off"], c["tok_off"] + c["n_tok"])
        gap, ends = np.isin(ids[tok], R._PAUSE_IDS), np.cumsum(durs[tok], dtype=np.int64)
        a = int(np.argmin(gap))
        b = a + int(np.argmax(gap[a:]))
        wrong = [w["role"] for w in by[c["id"]] if a <= w["token"] < b]
        if c["split"] == "train" and wrong:
            rows.append({"id": c["id"], "first_frame": int(ends[a - 1]), "end_frame": int(ends[b - 1]),
                         "wrong": [q for q in ROLES if q in wrong]})
    return rows


def make_first(args: argparse.Namespace, region: dict) -> None:
    out = args.pack / "first_syllables.jsonl"
    if out.exists():
        print(f"nothing to do: {out} exists")
        return
    clips = read_jsonl(args.pack / "clips.jsonl")
    others, _ = check_again(args.pack, args.recognizers, clips, region)
    rows = first_syllables(clips, others, np.load(args.pack / "tokens.npy"), np.load(args.pack / "durs.npy"))
    write_jsonl(out, rows)
    print(f"{out}: {len(rows)} first syllables")


def make_marks(args: argparse.Namespace, region: dict) -> None:
    ears = args.recognizers / "loss_b.pt"
    lists = {name: args.out / name for name in ("wrong_syllables.jsonl", "clips_to_return.jsonl")}
    if ears.exists() and all(p.exists() for p in lists.values()):
        print("nothing to do: " + ", ".join(map(str, (ears, *lists.values()))) + " exist")
        return
    if not ears.exists():
        model = train_upper(args.pack, args.recognizers / "loss.pt")
        part = ears.with_suffix(".part")
        torch.save({"format": 1, "role": "loss", "steps": STEPS, "state_dict": model.state_dict()}, part)
        os.replace(part, ears)
    if all(p.exists() for p in lists.values()):
        return

    opening = args.pack / "first_syllables.jsonl"
    if missing := [str(p) for p in (args.transcripts, opening) if not p.exists()]:
        raise SystemExit(f"missing: {', '.join(missing)}")  # without them the list would be another one
    clips = read_jsonl(args.pack / "clips.jsonl")
    ids, durs = np.load(args.pack / "tokens.npy"), np.load(args.pack / "durs.npy")
    transcripts = {r["id"]: r["hyp"] for r in read_jsonl(args.transcripts)}
    halves = {half: [c for c in clips if c["split"] in ("train", "rejected") and R.half_of(c["id"]) == half]
              for half in ("loss", "judge")}

    def listen(scored: Iterable[tuple]) -> list[dict]:
        found = []
        for c, rows in scored:
            tok = slice(c["tok_off"], c["tok_off"] + c["n_tok"])
            found += syllables(c, rows, ids[tok], durs[tok], region[c["voice"]], transcripts.get(c["id"]))
        return found

    def by_loss(half: str) -> Iterator[tuple]:
        return zip(halves[half], R.score_clips(loss, read_clips(args.pack, halves[half])))

    loss = R.load_recognizer(args.recognizers / "loss.pt")
    new = listen(by_loss("judge"))
    print(f"loss.pt judged {len(new)} syllables that it does not know", flush=True)
    own = {(s["id"], s["syllable"]): s["heard"] for s in listen(by_loss("loss"))}
    known = listen(score_upper(R.load_recognizer(ears), args.pack, halves["loss"]))
    for s in known:
        s["margin"] = {q: m + OWN * own[s["id"], s["syllable"]][q] for q, m in s["heard"].items()}
    limit = same_share(new, known)
    print(f"loss_b.pt judged {len(known)} that loss.pt knows; margins "
          + ", ".join(f"{q} {m:.2f}" for q, m in limit.items()), flush=True)

    before = {(r["id"], r["first_frame"]): r["wrong"] for r in read_jsonl(opening)}
    marked = []
    for half, limits in ((new, MARGIN), (known, limit)):
        for s in half:
            s["wrong"] = wrong_roles(s, limits, before.get((s["id"], s["first_frame"])))
            if s["wrong"]:
                marked.append(s)
    order = {c["id"]: i for i, c in enumerate(clips)}
    marked.sort(key=lambda s: (order[s["id"]], s["first_frame"]))
    print(f"{len(marked)} of {len(new) + len(known)} syllables marked "
          f"({len(marked) / (len(new) + len(known)):.2%})", flush=True)

    _, faults = check_again(args.pack, args.recognizers, clips, region)
    rejected = {c["id"] for c in clips if c["split"] == "rejected"}
    back = returning(marked, faults, rejected)
    print(f"{len(back)} of {len(rejected)} rejected clips return")
    keys = ("id", "first_frame", "end_frame", "wrong")
    rows = {"wrong_syllables.jsonl": [{k: s[k] for k in keys} for s in marked],
            "clips_to_return.jsonl": [{"id": i} for i in back]}
    args.out.mkdir(parents=True, exist_ok=True)
    for name, path in lists.items():
        if not path.exists():
            write_jsonl(path, rows[name])


def main(argv: list[str] | None = None) -> int:
    sys.stdout.reconfigure(encoding="utf-8")
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("step", choices=["marks", "first"])
    ap.add_argument("--pack", type=Path, default=Path("runs/vi/pack"), help="pack of the first round")
    ap.add_argument("--recognizers", type=Path, default=Path("runs/vi/recognizer"),
                    help="directory with loss.pt and judge.pt")
    ap.add_argument("--transcripts", type=Path, default=Path("runs/vi/audio/qc.jsonl"))
    ap.add_argument("--out", type=Path, default=Path("runs/vi/round2"))
    ap.add_argument("--voices", type=Path, default=Path("data/vi/voices.json"))
    args = ap.parse_args(argv)
    torch.set_num_threads(THREADS)
    region = {v["name"]: v["region"] for v in json.loads(args.voices.read_text(encoding="utf-8"))}
    {"marks": make_marks, "first": make_first}[args.step](args, region)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
