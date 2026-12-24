"""Lists of words that sound alike, put together from single words that were read clearly.

    python -m data.vi.splice_lists --corpus runs/vi/round2/corpus/corpus.jsonl --takes runs/vi/round2/takes

The teacher stumbles over "đấu, đẩu, đâu, đầu, đậu": in a test 58 of 96 takes of such lists had a
wrong sound or tone (70 of 112 with full stops between the words), and the two fast voices ran the
words together. Of the takes of single words 80 of 396 had one. So a list is made of picked takes
of its words, with the pause of a comma between them.

Run it after data.vi.pick_takes. It adds one take to metadata.jsonl for every list of which all
words have a clear take, and the next alignment and choice treat it like any other take.
"""
from __future__ import annotations

import argparse
import json
import random
import sys
from collections import Counter
from pathlib import Path

import numpy as np

from data.vi.synth_takes import FIELDS, take_id
from data.vi.synthesize_vieneu import FRAME, SR, finish_clip, open_append, read_jsonl, speech_span

SPLICED = ("tones", "finals")
PAUSE_S, JITTER_S = (0.20, 0.38), 0.03  # silence between two words


def splice(words: list[np.ndarray], rng: random.Random) -> np.ndarray:
    """The words with pauses between them; every word keeps its sound down to -40 dB."""
    pause, parts = rng.uniform(*PAUSE_S), []
    for x in words:
        a, b = speech_span(x)
        word = x[a:b].copy()
        fade = np.linspace(0, 1, min(FRAME // 2, len(word)), dtype=np.float32)
        word[: len(fade)] *= fade
        word[len(word) - len(fade) :] *= fade[::-1]
        parts += [word, np.zeros(int((pause + rng.uniform(-JITTER_S, JITTER_S)) * SR), dtype=np.float32)]
    return finish_clip(np.concatenate(parts[:-1]))


def main(argv: list[str] | None = None) -> int:
    import soundfile as sf

    sys.stdout.reconfigure(encoding="utf-8")
    ap = argparse.ArgumentParser(description="Put lists together from single words")
    ap.add_argument("--corpus", type=Path, required=True)
    ap.add_argument("--takes", type=Path, required=True)
    args = ap.parse_args(argv)

    takes = args.takes
    clear = {(r["voice"], r["ipa"]): r for r in read_jsonl(takes / "picked.jsonl")
             if r["n_syll"] == 1 and r["clear"]}  # "Ba." is a line of the conversation, too
    done = {r["id"] for r in read_jsonl(takes / "metadata.jsonl")}
    made: Counter = Counter()
    with open_append(takes / "metadata.jsonl") as meta:
        for row in read_jsonl(args.corpus):
            for voice in row["voices"] if row["source"] in SPLICED else ():
                clip = f"{voice}-{row['id']}"
                words = [clear.get((voice, ipa + ".")) for ipa in row["ipa"].rstrip(".").split(", ")]
                if take_id(clip, 0) in done or None in words:
                    made["there already" if take_id(clip, 0) in done else "a word is missing"] += 1
                    continue
                audio = [sf.read(str(takes / w["audio_path"]), dtype="float32")[0] for w in words]
                x = splice(audio, random.Random(clip))
                path = f"{voice}/{take_id(clip, 0)}.wav"
                sf.write(str(takes / path), x, SR, subtype="PCM_16")
                about = {**row, "clip": clip, "corpus_id": row["id"], "voice": voice}
                meta.write(json.dumps({"id": take_id(clip, 0), **{k: about[k] for k in FIELDS},
                                       "audio_path": path, "duration_s": round(len(x) / SR, 4),
                                       "attempt": 0, "words": [w["id"] for w in words]},
                                      ensure_ascii=False) + "\n")
                made["made"] += 1
    print("lists:", ", ".join(f"{k} {n}" for k, n in made.items()))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
