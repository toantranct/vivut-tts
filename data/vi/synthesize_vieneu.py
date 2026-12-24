"""Read the corpus with the preset voices of VieNeu-TTS v3 Turbo, the teacher.

    python -m data.vi.synthesize_vieneu --corpus runs/vi/corpus/corpus.jsonl --out runs/vi/audio
    python -m data.vi.qc_asr --audio runs/vi/audio
    python -m data.vi.synthesize_vieneu ... --retry-failed   # new seed for the clips QC rejected

Train sentences go round-robin over the voices, val and test sentences to every voice.
A run can be stopped and started again: batches are planned from the whole corpus and every
batch has its own seed, so the audio does not depend on where a run was interrupted.
"""
from __future__ import annotations

import argparse
import json
import os
import random
import sys
import time
import zlib
from collections import defaultdict, deque
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np

SR = 24000
TEACHER_SR = 48000
FRAME = SR // 100  # 10 ms
LEAD_S, TAIL_S = 0.05, 0.10
ACTIVE_RMS = 0.1  # level of the English release, whose vocoder we start from
MAX_GAIN = 10.0  # do not blow up a silent clip: QC has to see that it is silent
PEAK = 0.95


# --------------------------------------------------------------------------- files


def read_jsonl(path: Path) -> list[dict]:
    """Rows of a file. A missing file has none, and half a last line of a killed run is ignored."""
    lines = path.read_text(encoding="utf-8").split("\n") if path.exists() else [""]
    rows = [json.loads(line) for line in lines[:-1] if line.strip()]
    try:
        rows.append(json.loads(lines[-1]))
    except json.JSONDecodeError:
        pass
    return rows


def write_jsonl(path: Path, rows: list[dict]) -> None:
    """Replace the file in one step, so a crash leaves either the old or the new one."""
    tmp = path.with_name(path.name + ".tmp")
    with tmp.open("w", encoding="utf-8", newline="\n") as f:
        f.writelines(json.dumps(r, ensure_ascii=False) + "\n" for r in rows)
    os.replace(tmp, path)


def open_append(path: Path):
    """Open for appending, after removing half a last line."""
    if path.exists() and not path.read_bytes().endswith(b"\n"):
        write_jsonl(path, read_jsonl(path))
    return path.open("a", encoding="utf-8", newline="\n")


# --------------------------------------------------------------------------- audio


def frame_db(x: np.ndarray, hop: int = FRAME // 2) -> np.ndarray:
    """RMS level in dB of 10 ms frames."""
    if len(x) < FRAME:
        x = np.pad(x, (0, FRAME - len(x)))
    frames = np.lib.stride_tricks.sliding_window_view(x, FRAME)[::hop].astype(np.float64)
    return 10 * np.log10(np.mean(frames * frames, axis=1) + 1e-12)


def speech_span(x: np.ndarray) -> tuple[int, int]:
    """First and last sample of the speech, or (0, 0) for a silent clip.

    A level 40 dB under the loud frames still finds "h", "kh" and the end of a nasal.
    """
    db = frame_db(x)
    active = np.nonzero(db > max(np.percentile(db, 98) - 40, -60))[0]
    if not len(active):
        return 0, 0
    return int(active[0]) * (FRAME // 2), min(int(active[-1]) * (FRAME // 2) + FRAME, len(x))


def active_rms(x: np.ndarray) -> float:
    """RMS over the frames within 30 dB of the loudest one, so pauses do not count."""
    db = frame_db(x)
    return float(np.sqrt(np.mean(10 ** (db[db > db.max() - 30] / 10))))


def finish_clip(x: np.ndarray) -> np.ndarray:
    """Cut the silence down to a short lead-in and tail and set the level."""
    a, b = speech_span(x)
    lead, tail = int(LEAD_S * SR), int(TAIL_S * SR)
    out = np.zeros(lead + b - a + tail, dtype=np.float32)
    start, end = max(0, a - lead), min(len(x), b + tail)
    out[lead - (a - start) : lead + end - a] = x[start:end]
    fade = np.linspace(0, 1, FRAME // 2, dtype=np.float32)
    out[: len(fade)] *= fade
    out[-len(fade) :] *= fade[::-1]
    level, peak = max(active_rms(out), 1e-6), max(float(np.abs(out).max()), 1e-6)
    return out * min(ACTIVE_RMS / level, MAX_GAIN, PEAK / peak)


# --------------------------------------------------------------------------- plan


def plan_clips(corpus: list[dict], voices: list[dict]) -> list[dict]:
    """One dict per clip to make: the corpus row plus who reads it."""
    clips, turn = [], 0
    for row in corpus:
        readers = voices
        if row["split"] == "train":
            readers = [voices[turn % len(voices)]]
            turn += 1
        for v in readers:
            clips.append({**row, "id": f"{v['name']}-{row['id']}", "corpus_id": row["id"],
                          "voice": v["name"], "teacher": v["teacher"]})
    return clips


def plan_batches(clips: list[dict], attempts: dict[str, int], batch_size: int, seed: int):
    """[(attempt, batch seed, clips)]: one voice, similar lengths, in random order.

    ``attempts`` is the number of rejected tries per clip id. Batches do not depend on which
    clips are already done, so the same batch always has the same content and the same seed.
    """
    groups = defaultdict(list)
    for clip in clips:
        for attempt in range(attempts.get(clip["id"], 0) + 1):
            groups[attempt, clip["voice"]].append(clip)
    batches = []
    for (attempt, _), group in groups.items():
        group.sort(key=lambda c: (len(c["ipa"]), c["id"]))
        for i in range(0, len(group), batch_size):
            batch = group[i : i + batch_size]
            own_seed = zlib.crc32(f"{seed}/{attempt}/{batch[0]['id']}".encode())
            batches.append((attempt, own_seed, batch))
    random.Random(seed).shuffle(batches)
    return batches


def set_failed_aside(out: Path) -> dict[str, int]:
    """Move clips that QC rejected to qc_failed.jsonl; return the rejected tries per clip id.

    Without their rows in metadata.jsonl and qc.jsonl they are made and scored again.
    """
    log = out / "qc_failed.jsonl"
    meta, qc = read_jsonl(out / "metadata.jsonl"), read_jsonl(out / "qc.jsonl")
    failed = {r["id"]: r for r in qc if not r["ok"]}
    if failed:
        tried = {r["id"]: r.get("attempt", 0) for r in meta}
        with open_append(log) as f:
            for r in failed.values():
                row = {**r, "attempt": tried.get(r["id"], 0)}
                f.write(json.dumps(row, ensure_ascii=False) + "\n")
        write_jsonl(out / "metadata.jsonl", [r for r in meta if r["id"] not in failed])
        write_jsonl(out / "qc.jsonl", [r for r in qc if r["ok"]])
    return count_attempts(out)


def count_attempts(out: Path) -> dict[str, int]:
    attempts: dict[str, int] = {}
    for r in read_jsonl(out / "qc_failed.jsonl"):
        attempts[r["id"]] = max(attempts.get(r["id"], 0), r["attempt"] + 1)
    return attempts


# --------------------------------------------------------------------------- teacher


class Teacher:
    """VieNeu-TTS v3 Turbo with reproducible sampling."""

    def __init__(self, temperature: float):
        import torch
        from vieneu import Vieneu

        self.torch = torch
        self.tts = Vieneu()
        self.temperature = temperature

    def __call__(self, norms: list[str], voice: str, seed: int) -> list[np.ndarray]:
        """48 kHz audio of normalized sentences, all read by one preset voice."""
        # The engine captures CUDA graphs when it needs them and that draws random numbers too,
        # so a seed set here would not be enough: seed every generated frame instead.
        frame = iter(range(seed << 20, (seed + 1) << 20))
        engine = self.tts._get_batch_engine()
        engine.frame_hook = lambda: self.torch.cuda.manual_seed(next(frame))
        # A sentence that is split into chunks gets other phonemes than the student sees.
        return self.tts.infer_batch(norms, voice=voice, temperature=self.temperature,
                                    batch_size=len(norms), max_chars=2000)


def save_clip(path: Path, audio: np.ndarray) -> float:
    """Resample, trim, set the level and write one clip; returns its duration."""
    import soundfile as sf
    import soxr

    x = finish_clip(soxr.resample(np.asarray(audio, dtype=np.float32), TEACHER_SR, SR, "VHQ"))
    sf.write(str(path), x, SR, subtype="PCM_16")
    return round(len(x) / SR, 4)


def main(argv: list[str] | None = None) -> int:
    sys.stdout.reconfigure(encoding="utf-8")
    ap = argparse.ArgumentParser(description="Synthesize the corpus with VieNeu-TTS v3 Turbo")
    ap.add_argument("--corpus", required=True, help="corpus.jsonl")
    ap.add_argument("--voices", default="data/vi/voices.json")
    ap.add_argument("--out", required=True, help="Directory for metadata.jsonl, <voice>/<id>.wav")
    ap.add_argument("--temperature", type=float, default=0.6)
    ap.add_argument("--batch-size", type=int, default=32)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--limit", type=int, default=0, help="Stop after about N clips (whole batches)")
    ap.add_argument("--retry-failed", action="store_true",
                    help="Replace the clips that qc.jsonl rejects, with a new seed")
    args = ap.parse_args(argv)

    out = Path(args.out)
    voices = json.loads(Path(args.voices).read_text(encoding="utf-8"))
    for v in voices:
        (out / v["name"]).mkdir(parents=True, exist_ok=True)
    attempts = set_failed_aside(out) if args.retry_failed else count_attempts(out)
    done = {r["id"] for r in read_jsonl(out / "metadata.jsonl")}
    clips = plan_clips(read_jsonl(Path(args.corpus)), voices)

    todo = []
    for attempt, seed, batch in plan_batches(clips, attempts, args.batch_size, args.seed):
        new = {c["id"] for c in batch
               if c["id"] not in done and attempts.get(c["id"], 0) == attempt}
        if new:
            todo.append((attempt, seed, batch, new))
    if args.limit:
        todo = todo[: -(-args.limit // args.batch_size)]
    total = sum(len(new) for *_, new in todo)
    print(f"{len(clips)} clips planned, {len(done)} done, {total} to make in this run", flush=True)
    if not todo:
        return 0

    teacher = Teacher(args.temperature)
    made, seconds, t0 = 0, 0.0, time.time()
    pending: deque = deque()
    with open_append(out / "metadata.jsonl") as meta, ThreadPoolExecutor(4) as pool:

        def collect() -> None:
            nonlocal made, seconds
            for clip, attempt, path, duration in pending.popleft():
                row = {k: clip[k] for k in ("id", "corpus_id", "voice", "text", "ipa")}
                row |= {"audio_path": path, "duration_s": duration.result(), "split": clip["split"],
                        "temperature": args.temperature, "attempt": attempt}
                meta.write(json.dumps(row, ensure_ascii=False) + "\n")
                made += 1
                seconds += row["duration_s"]
            meta.flush()

        for n, (attempt, seed, batch, new) in enumerate(todo, 1):
            wavs = teacher([c["norm"] for c in batch], batch[0]["teacher"], seed)
            jobs = []
            for clip, wav in zip(batch, wavs):
                if clip["id"] in new:
                    path = f"{clip['voice']}/{clip['id']}.wav"
                    jobs.append((clip, attempt, path, pool.submit(save_clip, out / path, wav)))
            pending.append(jobs)
            if len(pending) > 2:
                collect()
            if n % 10 == 0 or n == len(todo):
                while pending and n == len(todo):
                    collect()
                dt = max(time.time() - t0, 1e-3)
                print(f"{made}/{total} clips, {seconds / 3600:.2f} h of audio, "
                      f"{made / dt:.1f} clips/s, RTF {dt / max(seconds, 1e-9):.4f}, "
                      f"{(total - made) / made * dt / 60:.0f} min left", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
