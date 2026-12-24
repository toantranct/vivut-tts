"""Find training clips in which the teacher said another sound or tone than the text has.

    python -m data.vi.check_phones --pack runs/vi/pack --recognizers runs/vi/recognizer

``qc_asr`` cannot do this. Whisper writes the word that fits the sentence, even if the voice said
another tone: of 1,456 sentences that the teacher read with one changed phoneme, it let 61% of
the wrong tones and 39% of the wrong final consonants pass. The frame-level recognizers of
``training.vi.recognizer`` know no words. They were trained on different halves of the sentences,
and each of them judges the half that it has never heard.

A clip is rejected if another sound is much likelier in one of its syllables. The recognizers are
not equally sure of everything, so there is no fixed margin: ``SHARE`` says how many of the
clearest cases are taken for each model, region and role. With these shares the check finds 96% of
the onsets, 88% of the nuclei, 89% of the codas and 77% of the tones that were changed in the
sentences above, but only 41% of the dropped codas. A syllable of which no sound can be heard is
always rejected: the teacher says "ba mốt" for "ba mươi mốt", and Whisper writes "31" for both.

Sounds that the accent of the voice merges do not count (``MERGED``), and neither does a sound
that the recognizer hears often for this phoneme and voice (``USUAL``).

Rejected clips stay in the pack, because its arrays have no gaps, but their split changes from
"train" to "rejected". The old list is kept as clips.before_check.jsonl, and a second run starts
from there. Clips of the other splits are only listed. The report is written to check_phones.txt.
"""
from __future__ import annotations

import argparse
import json
import shutil
import sys
import time
from collections import Counter
from collections.abc import Iterator
from pathlib import Path

import numpy as np
import torch

from vivut.text.textnorm_vi import _PUNCT, tokenize_ipa
from data.vi.synthesize_vieneu import read_jsonl, write_jsonl
from training.vi.recognizer import (
    HOP,
    SEG_CLASSES,
    TONE_CLASSES,
    half_of,
    load_recognizer,
    score_clips,
)

ROLES = ("onset", "nucleus", "coda", "tone")
# Share of all segments of a role that is rejected, the clearest cases first.
SHARE = {"onset": 0.0004, "nucleus": 0.0008, "coda": 0.0004, "tone": 0.0015}
RARE = 0.2  # of that share for the "coverage" sentences, the only ones with some rare syllables
MISSING = 0.2  # a syllable was not said if none of its sounds is this likely
USUAL = 0.1  # share of the syllables with a phoneme in which another one is likelier
MERGED = {
    "Bắc": [{"ɹ", "z"}],
    "Nam": [{"hoi", "nga"}, {"-n", "-ŋ", "-ɲ"}, {"-t", "-c", "-k"}],
}
# The same sounds outside of a coda. "chính như" has one long ɲ, and a final glide is a vowel.
ALIKE = {"-p": ("p",), "-t": ("t̪",), "-k": ("k",), "-m": ("m",), "-n": ("n",), "-ŋ": ("ŋ",),
         "-ɲ": ("ɲ",), "-w": ("u", "o"), "-j": ("i", "e")}


def read_clips(root: Path, clips: list[dict]) -> Iterator[tuple]:
    """(audio, ids, durations) of clips of a pack."""
    audio = np.load(root / "audio.npy", mmap_mode="r")
    tokens, durs = np.load(root / "tokens.npy"), np.load(root / "durs.npy")
    for c in clips:
        at, tok = c["frame_off"] * HOP, slice(c["tok_off"], c["tok_off"] + c["n_tok"])
        wav = audio[at : at + c["n_frames"] * HOP].astype(np.float32) / 32768.0
        yield wav, tokens[tok], durs[tok]


def strongest_rival(row: dict, region: str) -> tuple[str, float]:
    """The likeliest other sound in this place, and its margin (a natural logarithm)."""
    same = {row["target"]}.union(*(s for s in MERGED[region] if row["target"] in s))
    same |= {s for coda in same for s in ALIKE.get(coda, ())}
    classes = TONE_CLASSES if row["role"] == "tone" else SEG_CLASSES
    p = {s: max(float(x), 1e-6) for s, x in zip(classes, row["post"])}
    heard = max(p.keys() - same, key=p.__getitem__)
    return heard, float(np.log(p[heard] / sum(p[s] for s in same)))


def hear(model, root: Path, clips: list[dict], region: dict) -> tuple[Counter, list[dict]]:
    """(how often each voice has each phoneme, the places where another sound is likelier)."""
    said: Counter = Counter()
    other = []
    for c, rows in zip(clips, score_clips(model, read_clips(root, clips))):
        sounds: dict[int, list[dict]] = {}
        for r in rows:
            if r["role"] not in ROLES:  # a glide is too short to judge
                continue
            where = {"id": c["id"], "voice": c["voice"], "token": r["token"], "role": r["role"],
                     "target": r["target"]}
            said[c["voice"], r["role"], r["target"]] += 1
            if r["role"] != "tone":
                sounds.setdefault(r["syllable"], []).append({**where, "p": r["p"]})
            if r["p"] < 0.5:  # otherwise nothing can be likelier
                heard, margin = strongest_rival(r, region[c["voice"]])
                if margin > 0:
                    other.append({**where, "heard": heard, "margin": round(margin, 2)})
        for parts in sounds.values():
            if len(parts) > 1 and max(r["p"] for r in parts) < MISSING:
                other.append({**parts[0], "role": "syllable", "heard": "nothing", "margin": 99.0})
    return said, other


def select(said: Counter, other: list[dict], region: dict) -> list[dict]:
    """The missing syllables and, for each region and role, the clearest wrong sounds."""
    swap = lambda w: (w["voice"], w["role"], w["target"], w["heard"])  # noqa: E731
    count = Counter(map(swap, other))
    found = [w for w in other if w["role"] == "syllable"]
    for area in sorted(set(region.values())):
        for role in ROLES:
            n = sum(k for (voice, r, _), k in said.items() if r == role and region[voice] == area)
            rows = [w for w in other if w["role"] == role and region[w["voice"]] == area
                    and count[swap(w)] <= USUAL * said[swap(w)[:3]]]
            rows.sort(key=lambda w: -w["margin"])
            for rank, w in enumerate(rows[: round(SHARE[role] * n)]):
                if source(w["id"]) != "coverage" or rank < RARE * SHARE[role] * n:
                    found.append(w)
    return found


def source(clip_id: str) -> str:
    """Where the sentence is from; clip ids look like vm_adam-wiki_00012."""
    short = clip_id.split("-", 1)[1].split("_")[0]
    return {"cove": "coverage", "prac": "practical", "conv": "conversation", "wiki": "wikipedia",
            "tato": "tatoeba"}.get(short, short)


def word_at(ipa: str, token: int) -> str:
    """The word that a token index of the pack belongs to (index 0 is BOS)."""
    tokens = [" ", *tokenize_ipa(ipa), " "]
    gap = [t == " " or t in _PUNCT for t in tokens]
    first = next(i for i in range(token, -1, -1) if gap[i]) + 1
    last = next(i for i in range(token, len(tokens)) if gap[i])
    return " ".join(tokens[first:last])


def report(clips: list[dict], found: list[dict], said: Counter) -> str:
    by_id = {c["id"]: c for c in clips}
    train = [c for c in clips if c["split"] == "train"]
    lost = {w["id"] for w in found if by_id[w["id"]]["split"] == "train"}

    def shares(name: str, key) -> list[str]:
        of, bad = Counter(map(key, train)), Counter(key(by_id[i]) for i in lost)
        return [f"  {name} {k}: {bad[k]} of {n} ({bad[k] / n:.1%})" for k, n in sorted(of.items())]

    def line(w: dict) -> str:
        c = by_id[w["id"]]
        return (f"  {w['id']}  {w['role']} {w['target']} heard as {w['heard']} ({w['margin']}) "
                f"in [{word_at(c['ipa'], w['token'])}]: {c['text']}")

    lines = [f"{len(lost)} of {len(train)} training clips rejected"]
    lines += shares("voice", lambda c: c["voice"]) + shares("source", lambda c: source(c["id"]))
    roles = Counter(role for _, role in {(w["id"], w["role"]) for w in found if w["id"] in lost})
    lines += [f"  wrong {role}: {n} clips" for role, n in roles.most_common()]
    lines.append("\nrole, voice, phoneme, number of rejected, share of all with this phoneme")
    count = Counter((w["role"], w["voice"], w["target"]) for w in found if w["role"] in ROLES)
    for k in sorted(count, key=lambda k: (ROLES.index(k[0]), k[1], -count[k])):
        role, voice, target = k
        share = count[k] / said[voice, role, target]
        lines.append(f"  {role:8s}{voice:14s}{target:6s}{count[k]:5d}  {share:.2%}")
    lines.append("\nclips of the other splits that look wrong (not changed)")
    lines += [f"  {by_id[w['id']]['split']}{line(w)}" for w in found if w["id"] not in lost]
    lines.append("\nthe 50 clearest cases of each role")
    for role in ("syllable", *ROLES):
        lines += map(line, [w for w in found if w["id"] in lost and w["role"] == role][:50])
    return "\n".join(lines) + "\n"


def main(argv: list[str] | None = None) -> int:
    sys.stdout.reconfigure(encoding="utf-8")
    ap = argparse.ArgumentParser(description="Reject training clips with a wrong sound or tone")
    ap.add_argument("--pack", required=True)
    ap.add_argument("--recognizers", required=True, help="Directory with loss.pt and judge.pt")
    ap.add_argument("--voices", default="data/vi/voices.json")
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    args = ap.parse_args(argv)

    root = Path(args.pack)
    listed, before = root / "clips.jsonl", root / "clips.before_check.jsonl"
    shutil.copy2(*((before, listed) if before.exists() else (listed, before)))
    clips = read_jsonl(listed)
    voices = json.loads(Path(args.voices).read_text(encoding="utf-8"))
    region = {v["name"]: v["region"] for v in voices}
    said: Counter = Counter()
    found: list[dict] = []
    for role in ("loss", "judge"):
        t0 = time.time()
        new = [c for c in clips if c["split"] != "train" or half_of(c["id"]) != role]
        model = load_recognizer(Path(args.recognizers) / f"{role}.pt", args.device)
        heard, other = hear(model, root, new, region)
        found += select(heard, other, region)
        said += heard
        print(f"{role}.pt judged {len(new)} clips in {time.time() - t0:.0f} s", flush=True)
    found.sort(key=lambda w: -w["margin"])

    text = report(clips, found, said)
    (root / "check_phones.txt").write_text(text, encoding="utf-8")
    print(text)
    bad = {w["id"] for w in found}
    write_jsonl(listed, [{**c, "split": "rejected"} if c["split"] == "train" and c["id"] in bad
                         else c for c in clips])
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
