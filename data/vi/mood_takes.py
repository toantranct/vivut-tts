"""The lines of the moods, each read several times in its mood, by one of two teachers.

    python -m data.vi.mood_takes --out runs/vi/moods/takes --system vieneu --good 3
    python -m data.vi.mood_takes --out runs/vi/moods/acting/takes --system voxcpm --no-partners \\
        --corpus runs/vi/moods/acting/corpus.jsonl --refs runs/vi/moods/refs/neutral.json \\
        --voxcpm-python ENV/Scripts/python.exe --voxcpm-model DIR

voxcpm   VoxCPM2 clones a neutral clip of the voice and follows an instruction ("sad, soft voice, slow").
         It acts, but it is another voice than ours, and our recognizers cannot check its sounds. It reads
         the text itself, not our phonemes. mood_refs learns from it what a mood does to a voice.
vieneu   our first teacher, whose clips the small model learns from. The mood lies in the speaker vector: a
         step along the direction of a mood changes height, melody, pace and timbre.

refs.json (see mood_refs) says how a voice reads in a mood. A row has "voice", "mood" and "for", the system.
For voxcpm: "wav", the clip to clone, and perhaps "instructions" that suit the voice better than
INSTRUCTIONS; where a mood has no clip, a neutral clip is cloned. For vieneu: "vector", the speaker vector, or
"wav", a clip to take it from; without both it is the preset voice.

What a mood does to a voice is only seen against neutral speech of the same teacher and the same words. So
every line of a mood is also read once without the mood (kind "partner").

One row per take goes to metadata.jsonl as in synth_takes, with "mood", "system" and how it was made.
Every take has its own seed, so a run can be stopped and started again.
"""
from __future__ import annotations

import argparse
import json
import math
import subprocess
import sys
import time
import zlib
from collections import defaultdict, deque
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np

from data.vi.synth_takes import PhonemeTeacher, plan_clips, take_id
from data.vi.synthesize_vieneu import active_rms, open_append, read_jsonl, save_clip, write_jsonl

FIELDS = ("clip", "corpus_id", "voice", "mood", "text", "ipa", "n_syll", "source", "kind", "round", "split")
NEUTRAL, PARTNER = "neutral", "partner"
MOODS = (NEUTRAL, "vui", "an_can", "buon", "ngac_nhien", "gap", "buc")  # the first ones are made first
# In front of the text for VoxCPM2: English, three or four concrete properties, no brackets inside. The
# clips of a mood go through them in turn. Behind each: how clear the mood was in about 50 clips of our four
# voices (mood_refs study; 1 = as much as neutral lines differ from what is expected of them).
INSTRUCTIONS = {
    NEUTRAL: [""],
    "vui": ["very happy, excited, cheerful tone, smiling voice",  # 4.4
            "cheerful, bright, smiling voice, slightly faster"],  # 3.4; "laughing, as if sharing good news" 2.3
    "an_can": ["soft, warm, tender voice, slightly slower",  # 2.1
               "gentle and soothing, speaking softly, as if comforting a close friend"],
    # 0.9; "warm, caring, gentle and comforting tone" -0.3, no different from neutral speech
    "buon": ["sad, disappointed, soft and slow voice",  # 3.2
             "sad, quiet, low voice, slow pace",  # 3.1
             "very sad and tired, low energy, almost crying, slow"],  # 2.9
    "ngac_nhien": ["very surprised, amazed, astonished tone, rising intonation",  # 2.9
                   "astonished and curious, as if hearing unbelievable news",  # 2.6
                   "surprised, shocked, high voice, wide intonation"],  # 2.6
    "gap": ["in a great hurry, breathless, very fast pace, worried",  # 3.0
            "speaking very fast, urgent, tense, loud"],  # 2.6; "urgent, worried, speaking fast" 1.8
    "buc": ["angry, annoyed, firm voice",  # 1.4
            "angry, loud, harsh voice, strong stress",  # 1.3
            "irritated and impatient, raised voice, sharp tone, faster"],  # 1.1
}
WORKER = Path(__file__).with_name("voxcpm_batch.py")
DECODED = 32  # clips that become audio at once; it is known that so many fit into 16 GB


# --- plan --------------------------------------------------------------------------------------


def with_partners(corpus: list[dict]) -> list[dict]:
    """The corpus and a neutral reading of every line that has none, by the voices that need it."""
    neutral = {(v, r["text"]) for r in corpus if r["mood"] == NEUTRAL for v in r["voices"]}
    out = list(corpus)
    for r in corpus:
        if voices := [v for v in r["voices"] if (v, r["text"]) not in neutral]:
            neutral |= {(v, r["text"]) for v in voices}
            out.append({**r, "id": f"{r['id']}_n", "voices": voices, "mood": NEUTRAL, "kind": PARTNER,
                        "takes": 1, "with": r["mood"]})
    return out


def enough_takes(refs: list[dict], good: float, least: int = 4, most: int = 12) -> dict[tuple[str, str], int]:
    """{(voice, mood): takes of a line, so that ``good`` of them are clear and without a fault}, by their share
    in the tuning (mood_refs settle)."""
    shares = {(r["voice"], r["mood"]): r["how"]["clear"] for r in refs if "clear" in r.get("how", {})}
    return {k: min(most, max(least, math.ceil(good / max(p, 0.01) - 0.5))) for k, p in shares.items() if k[1] != NEUTRAL}


def plan_takes(corpus: list[dict], voices: list[dict], moods: list[str] = MOODS, takes: int | dict = 0,
               again: dict[str, int] | None = None, partners: bool = True) -> list[dict]:
    """One dict per take: mood after mood, within a mood by length, so that batches fit together.
    ``takes`` replaces the number of the corpus, but not that of the partners; it can be different for
    each (voice, mood). ``again``: only these clips, which have so many takes already, get ``takes`` more."""
    corpus = [{**r, "mood": r.get("mood", NEUTRAL)} for r in corpus]
    if unknown := {r["mood"] for r in corpus} - set(MOODS):
        raise ValueError(f"unknown moods in the corpus: {sorted(unknown)}")
    corpus = [r for r in corpus if r["mood"] in {NEUTRAL, *moods}]
    clips = plan_clips(with_partners(corpus) if partners else corpus, voices)
    out = []
    for c in clips:
        if again is None or c["clip"] in again:
            wanted = takes.get((c["voice"], c["mood"]), 0) if isinstance(takes, dict) else takes
            first, n = (again or {}).get(c["clip"], 0), c["takes"] if c["kind"] == PARTNER else wanted or c["takes"]
            out += [{**c, "id": take_id(c["clip"], k), "take": k} for k in range(first, first + n)]
    return sorted(out, key=lambda t: (MOODS.index(t.get("with", t["mood"])), len(t["ipa"]), t["id"]))


def seed_of(take: str, seed: int) -> int:
    return zlib.crc32(f"{seed}/{take}".encode())


def refs_for(refs: list[dict], system: str) -> dict[tuple[str, str], list[dict]]:
    """{(voice, mood): its reference clips}"""
    out = defaultdict(list)
    for r in refs:
        if r["for"] == system:
            out[r["voice"], r["mood"]].append(r)
    return dict(out)


def vox_jobs(takes: list[dict], refs: list[dict], root: Path, seed: int) -> list[dict]:
    """What voxcpm_batch has to do. Within a voice and mood the clips are used in turn, and with each of them
    the instructions in turn."""
    own, turn = refs_for(refs, "voxcpm"), defaultdict(int)
    out = []
    for t in takes:
        clips = own.get((t["voice"], t["mood"])) or own[t["voice"], NEUTRAL]
        n = turn[t["voice"], t["mood"]]
        turn[t["voice"], t["mood"]] += 1
        ref = clips[n % len(clips)]
        words = ref.get("instructions") or INSTRUCTIONS[t["mood"]]
        style = words[n // len(clips) % len(words)] if t["mood"] != NEUTRAL else ""
        out.append({"id": t["id"], "text": (f"({style})" if style else "") + t["text"], "wav": str(root / ref["wav"]),
                    "seed": seed_of(t["id"], seed), "path": f"{t['voice']}/{t['id']}.wav",
                    "ref": ref["wav"], "instruction": style})
    return out


def describe(take: dict, system: str, **made) -> dict:
    """The row of a take in metadata.jsonl."""
    return {"id": take["id"], **{k: take[k] for k in FIELDS}, "system": system,
            "audio_path": f"{take['voice']}/{take['id']}.wav", "attempt": take["take"], **made}


# --- VoxCPM2 -----------------------------------------------------------------------------------


def run_worker(jobs: list[dict], out: Path, args: argparse.Namespace) -> int:
    """voxcpm_batch in its own environment; made.jsonl gets a row for every clip."""
    write_jsonl(out / "jobs.jsonl", jobs)
    return subprocess.run([
        str(args.voxcpm_python), "-u", str(WORKER), "--model", str(args.voxcpm_model), "--jobs",
        str(out / "jobs.jsonl"), "--out", str(out), "--batch-size", str(args.batch_size), "--cfg", str(args.cfg),
        "--device", "cpu" if args.cpu else "cuda", "--minutes", str(args.minutes),
        *(["--raw", str(args.raw)] if args.raw else [])],
        check=False).returncode


def run_voxcpm(takes: list[dict], refs: list[dict], args: argparse.Namespace, worker=run_worker) -> None:
    out: Path = args.out
    by_id = {t["id"]: t for t in takes}
    jobs = {j["id"]: j for j in vox_jobs(takes, refs, args.refs.parent, args.seed)}

    def note() -> int:
        """Add what the worker has made to metadata.jsonl."""
        known = {r["id"] for r in read_jsonl(out / "metadata.jsonl")}
        new = [r for r in read_jsonl(out / "made.jsonl") if r["id"] in by_id and r["id"] not in known]
        with open_append(out / "metadata.jsonl") as f:
            for r in new:
                j = jobs[r["id"]]
                row = describe(by_id[r["id"]], "voxcpm2", duration_s=r["duration_s"], level_db=r["level_db"],
                               ref=j["ref"], instruction=j["instruction"], seed=j["seed"])
                f.write(json.dumps(row, ensure_ascii=False) + "\n")
        return len(known) + len(new)

    note()  # of a run that was stopped
    code = worker(list(jobs.values()), out, args)
    print(f"{note()} takes in {out / 'metadata.jsonl'}", flush=True)
    if code:
        raise SystemExit(f"voxcpm_batch ended with code {code}. Start the same command again to go on.")


# --- VieNeu ------------------------------------------------------------------------------------


class CloneTeacher(PhonemeTeacher):
    """VieNeu that reads every line of a batch with another speaker vector."""

    def enroll(self, ref: dict, root: Path, preset: str) -> tuple[np.ndarray, np.ndarray]:
        """(speaker vector, codes) of a row of refs.json. Our clips are clean, so nothing is denoised."""
        if ref.get("wav"):
            speaker, codes = self.tts.encode_reference(str(root / ref["wav"]), denoise=False)
        else:
            speaker, codes = self.tts._resolve_ref(preset, None, True, True)
        return np.asarray(ref.get("vector", speaker), np.float32), np.asarray(codes, np.int64)

    def read(self, ipas: list[str], refs: list[tuple[np.ndarray, np.ndarray]], seed: int) -> list[np.ndarray]:
        from vieneu_utils.core_utils import max_expected_frames

        if self.cpu:
            out = []
            for i, (ipa, (speaker, codes)) in enumerate(zip(ipas, refs)):
                np.random.seed(zlib.crc32(f"{seed}/{i}".encode()))
                out.append(self.tts.engine.infer(phonemes=ipa, speaker_emb=speaker, ref_codes=codes,
                                                 temperature=self.temperature))
            return out
        frame = iter(range(seed << 20, (seed + 1) << 20))
        self.engine.frame_hook = lambda: self.torch.cuda.manual_seed(next(frame))
        requests = [{"phonemes": ipa, "speaker_emb": s, "ref_codes": c, "use_ref_codes": True}
                    for ipa, (s, c) in zip(ipas, refs)]
        caps = [min(300, max_expected_frames(ipa)) for ipa in ipas]
        try:
            codes = self.engine._generate_codes_batch(
                requests, temperature=self.temperature, max_new_frames=max(caps), frame_caps=caps)
            return [wav for k in range(0, len(codes), DECODED) for wav in self.decode(codes[k : k + DECODED])]
        except self.torch.cuda.OutOfMemoryError:
            if len(ipas) == 1:
                raise
        self.torch.cuda.empty_cache()
        half = (len(ipas) + 1) // 2
        print(f"a batch of {len(ipas)} does not fit into the GPU, now two of {half}", flush=True)
        return self.read(ipas[:half], refs[:half], seed) + self.read(ipas[half:], refs[half:], seed)


def run_vieneu(takes: list[dict], refs: list[dict], args: argparse.Namespace, teacher=CloneTeacher) -> None:
    out: Path = args.out
    done = {r["id"] for r in read_jsonl(out / "metadata.jsonl")}
    own = refs_for(refs, "vieneu")
    batches = [takes[k : k + args.batch_size] for k in range(0, len(takes), args.batch_size)]
    batches = [b for b in batches if any(t["id"] not in done for t in b)]
    total = sum(t["id"] not in done for b in batches for t in b)
    print(f"{len(takes)} takes planned, {total} to make now", flush=True)
    if not batches:
        return
    model = teacher(args.temperature, args.cpu, args.threads)
    known: dict[str, tuple] = {}

    def reference(t: dict) -> str:
        clips = own[t["voice"], t["mood"]]
        n = t["take"] % len(clips)
        name = f"{t['voice']}-{t['mood']}_{n}"
        if name not in known:
            known[name] = model.enroll(clips[n], args.refs.parent, t["teacher"])
        return name

    def save(path: Path, wav: np.ndarray) -> dict:
        level = 20 * np.log10(max(active_rms(np.asarray(wav, np.float32)[::2]), 1e-6))
        return {"duration_s": save_clip(path, wav), "level_db": round(float(level), 2)}

    made, seconds, t0 = 0, 0.0, time.time()
    pending: deque = deque()
    with open_append(out / "metadata.jsonl") as meta, ThreadPoolExecutor(6) as pool:
        for n, batch in enumerate(batches, 1):
            chosen = [reference(t) for t in batch]
            wavs = model.read([t["ipa"] for t in batch], [known[r] for r in chosen],
                              seed_of(batch[0]["id"], args.seed))
            pending.append([(t, r, pool.submit(save, out / t["voice"] / f"{t['id']}.wav", x))
                            for t, r, x in zip(batch, chosen, wavs) if t["id"] not in done])
            while pending and (n == len(batches) or len(pending) > 3 or all(f.done() for *_, f in pending[0])):
                for t, r, saved in pending.popleft():
                    row = describe(t, "vieneu", **saved.result(), ref=r, temperature=args.temperature)
                    meta.write(json.dumps(row, ensure_ascii=False) + "\n")
                    made, seconds = made + 1, seconds + row["duration_s"]
                meta.flush()
            if n % 20 == 0 or n == len(batches):
                dt = max(time.time() - t0, 1e-3)
                print(f"{made}/{total} takes, {seconds / 3600:.2f} h of audio, {made / dt:.1f} takes/s, "
                      f"{(total - made) / max(made, 1) * dt / 60:.0f} min left", flush=True)


def main(argv: list[str] | None = None) -> int:
    sys.stdout.reconfigure(encoding="utf-8")
    ap = argparse.ArgumentParser(description="Several takes of every line, in its mood")
    ap.add_argument("--corpus", type=Path, default=Path("runs/vi/moods/corpus/corpus.jsonl"))
    ap.add_argument("--voices", type=Path, default=Path("data/vi/voices.json"))
    ap.add_argument("--refs", type=Path, default=Path("runs/vi/moods/refs/refs.json"))
    ap.add_argument("--out", type=Path, required=True, help="Directory for metadata.jsonl, <voice>/<id>.wav")
    ap.add_argument("--system", choices=["voxcpm", "vieneu"], default="voxcpm")
    ap.add_argument("--moods", nargs="+", choices=MOODS, default=list(MOODS), help="besides the neutral lines")
    ap.add_argument("--takes", type=int, default=0, help="takes of every line (default: as in the corpus)")
    ap.add_argument("--good", type=float, default=0, metavar="N",
                    help="as many takes as are needed for N without a fault, by the shares in refs.json")
    ap.add_argument("--again", action="store_true",
                    help="--takes further takes of the clips in <out>/again.jsonl (written by pick_moods)")
    ap.add_argument("--lines", type=int, default=0, help="only so many lines of every mood")
    ap.add_argument("--no-partners", action="store_true", help="no neutral readings of the lines of the moods")
    ap.add_argument("--raw", type=Path, help="voxcpm: also keep the audio as it was, 48 kHz, in this directory")
    ap.add_argument("--minutes", type=float, default=0, help="voxcpm: stop after this time, the rest another time")
    ap.add_argument("--temperature", type=float, default=0.6, help="vieneu")
    ap.add_argument("--threads", type=int, default=4, help="vieneu with --cpu")
    ap.add_argument("--batch-size", type=int, default=32)
    ap.add_argument("--seed", type=int, default=3)
    ap.add_argument("--cfg", type=float, default=2.0, help="voxcpm: how closely it follows the prompt")
    ap.add_argument("--voxcpm-python", type=Path, help="Python of the environment with the package voxcpm")
    ap.add_argument("--voxcpm-model", type=Path, help="directory of openbmb/VoxCPM2")
    ap.add_argument("--cpu", action="store_true", help="for tests; very slow")
    args = ap.parse_args(argv)
    voxcpm = args.system == "voxcpm"
    if voxcpm and not (args.voxcpm_python and args.voxcpm_model):
        ap.error("--system voxcpm needs --voxcpm-python and --voxcpm-model")

    voices = json.loads(args.voices.read_text(encoding="utf-8"))
    refs = json.loads(args.refs.read_text(encoding="utf-8"))
    corpus = read_jsonl(args.corpus)
    if args.lines:
        by_mood = defaultdict(list)
        for r in corpus:
            by_mood[r.get("mood", NEUTRAL)].append(r)
        corpus = [r for rows in by_mood.values() for r in rows[:: max(1, len(rows) // args.lines)][: args.lines]]
    again = {r["clip"]: r["takes"] for r in read_jsonl(args.out / "again.jsonl")} if args.again else None
    number = enough_takes(refs, args.good) if args.good else args.takes
    takes = plan_takes(corpus, voices, args.moods, number, again, not args.no_partners)
    args.out.mkdir(parents=True, exist_ok=True)
    for v in voices:
        (args.out / v["name"]).mkdir(exist_ok=True)
    have = refs_for(refs, args.system)
    needed = {(t["voice"], NEUTRAL if voxcpm else t["mood"]) for t in takes}
    if missing := sorted(needed - set(have)):
        raise SystemExit(f"{args.refs} has no clips for {missing}")
    (run_voxcpm if voxcpm else run_vieneu)(takes, refs, args)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
