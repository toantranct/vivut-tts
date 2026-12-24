"""The teacher reads every line of the second round several times, straight from the phonemes.

    python -m data.vi.synth_takes --corpus runs/vi/round2/corpus/corpus.jsonl --out runs/vi/round2/takes
    python -m data.vi.synth_takes ... --more 3        # 3 more takes of the lines in again.jsonl

VieNeu normalizes every text once more, and sea-g2p ends all texts below five words with a full
stop: "Hả?" reaches the model as "hả.". ``infer_batch`` has no switch for this, but the engines
under it take phonemes. So this passes them the phonemes of the corpus, which are also what the
student sees, with their question and exclamation marks. A row may have others for the teacher
("read"): it reads lists more clearly with full stops than with commas.

One row per take goes to metadata.jsonl, its id is "<voice>-<corpus id>.<take>". Batches and seeds
are planned from the whole corpus as in synthesize_vieneu, so an interrupted run continues with
the same audio. ``--cpu`` uses the int8 build of the teacher, for tests without a GPU.
"""
from __future__ import annotations

import argparse
import json
import sys
import time
import zlib
from collections import deque
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np

from data.vi.synthesize_vieneu import open_append, plan_batches, read_jsonl, save_clip

FIELDS = ("clip", "corpus_id", "voice", "text", "ipa", "n_syll", "source", "kind", "round", "split")


def plan_clips(corpus: list[dict], voices: list[dict]) -> list[dict]:
    """One dict per clip: the row of the corpus plus who reads it."""
    teacher = {v["name"]: v["teacher"] for v in voices}
    return [{**row, "id": f"{v}-{row['id']}", "clip": f"{v}-{row['id']}", "corpus_id": row["id"],
             "voice": v, "teacher": teacher[v]} for row in corpus for v in row["voices"]]


def take_id(clip_id: str, take: int) -> str:
    return f"{clip_id}.{take}"


class PhonemeTeacher:
    """VieNeu-TTS v3 Turbo without its own text step, with reproducible sampling."""

    def __init__(self, temperature: float, cpu: bool = False, threads: int = 4) -> None:
        from vieneu import Vieneu

        self.cpu, self.temperature = cpu, temperature
        self.tts = Vieneu(device="cpu", precision="int8", threads=threads) if cpu else Vieneu()
        if not cpu:
            import torch

            self.torch, self.engine = torch, self.tts._get_batch_engine()
            if self.engine is None or not torch.cuda.is_available():
                raise SystemExit("The teacher needs CUDA. For a test on the CPU use --cpu.")

    def __call__(self, ipas: list[str], voice: str, seed: int) -> list[np.ndarray]:
        """48 kHz audio of phoneme strings, all read by one preset voice."""
        from vieneu_utils.core_utils import max_expected_frames

        speaker, codes = self.tts._resolve_ref(voice, None, True, True)
        if self.cpu:
            out = []
            for i, ipa in enumerate(ipas):
                np.random.seed(zlib.crc32(f"{seed}/{i}".encode()))
                out.append(self.tts.engine.infer(phonemes=ipa, speaker_emb=speaker, ref_codes=codes,
                                                 temperature=self.temperature))
            return out
        # Every generated frame gets its own seed, see synthesize_vieneu.Teacher.
        frame = iter(range(seed << 20, (seed + 1) << 20))
        self.engine.frame_hook = lambda: self.torch.cuda.manual_seed(next(frame))
        requests = [{"phonemes": ipa, "speaker_emb": speaker, "ref_codes": codes, "use_ref_codes": True}
                    for ipa in ipas]
        caps = [min(300, max_expected_frames(ipa)) for ipa in ipas]
        return self.decode(self.engine._generate_codes_batch(
            requests, temperature=self.temperature, max_new_frames=max(caps), frame_caps=caps))

    def decode(self, codes: list) -> list[np.ndarray]:
        """The audio of a batch at once. VieNeu decodes clip by clip, which takes longer than it
        needs to generate short ones. Its two guards, against takes that are too short or have extra
        words, are left out: pick_takes finds these."""
        tts = self.tts.engine
        with self.torch.no_grad():
            try:
                out = tts.audio_tokenizer.batch_decode(
                    [c.permute(1, 0).to(tts.device) for c in codes], num_quantizers=tts.config.n_vq)
            except self.torch.cuda.OutOfMemoryError:
                self.torch.cuda.empty_cache()
                return [tts._decode_codes(c.cpu()) for c in codes]
        audio = out.audio.mean(1).float().cpu().numpy()
        return [x[:n] for x, n in zip(audio, out.audio_lengths.tolist())]


def main(argv: list[str] | None = None) -> int:
    sys.stdout.reconfigure(encoding="utf-8")
    ap = argparse.ArgumentParser(description="Several takes of every line, read from phonemes")
    ap.add_argument("--corpus", type=Path, required=True)
    ap.add_argument("--voices", type=Path, default=Path("data/vi/voices.json"))
    ap.add_argument("--out", type=Path, required=True, help="Directory for metadata.jsonl, <voice>/<id>.wav")
    ap.add_argument("--more", type=int, default=0, metavar="N",
                    help="N further takes of the clips in <out>/again.jsonl (written by pick_takes)")
    ap.add_argument("--temperature", type=float, default=0.6)
    ap.add_argument("--batch-size", type=int, default=32)
    ap.add_argument("--seed", type=int, default=2)
    ap.add_argument("--limit", type=int, default=0, help="Stop after about N takes (whole batches)")
    ap.add_argument("--cpu", action="store_true", help="int8 build on the CPU, for tests")
    ap.add_argument("--threads", type=int, default=4, help="with --cpu")
    args = ap.parse_args(argv)

    out = args.out
    voices = json.loads(args.voices.read_text(encoding="utf-8"))
    for v in voices:
        (out / v["name"]).mkdir(parents=True, exist_ok=True)
    clips = plan_clips(read_jsonl(args.corpus), voices)
    takes = {c["id"]: c["takes"] for c in clips}
    if args.more:
        again = {r["clip"]: r["takes"] for r in read_jsonl(out / "again.jsonl")}
        clips = [c for c in clips if c["id"] in again]
        takes = {c["id"]: again[c["id"]] + args.more for c in clips}
    done = {r["id"] for r in read_jsonl(out / "metadata.jsonl")}

    todo = []  # plan_batches counts from the number of failed tries: a clip gets one take more
    for take, seed, batch in plan_batches(clips, {i: n - 1 for i, n in takes.items()},
                                          args.batch_size, args.seed):
        new = {c["id"] for c in batch if take_id(c["id"], take) not in done}
        if new:
            todo.append((take, seed, batch, new))
    if args.limit:
        todo = todo[: -(-args.limit // args.batch_size)]
    total = sum(len(new) for *_, new in todo)
    print(f"{len(clips)} clips, {sum(takes.values())} takes planned, {total} to make now", flush=True)
    if not todo:
        return 0

    teacher = PhonemeTeacher(args.temperature, args.cpu, args.threads)
    made, seconds, t0 = 0, 0.0, time.time()
    pending: deque = deque()
    with open_append(out / "metadata.jsonl") as meta, ThreadPoolExecutor(6) as pool:

        def collect() -> None:
            nonlocal made, seconds
            for clip, take, path, duration in pending.popleft():
                row = {"id": take_id(clip["id"], take), **{k: clip[k] for k in FIELDS},
                       "audio_path": path, "duration_s": duration.result(),
                       "temperature": args.temperature, "attempt": take}
                meta.write(json.dumps(row, ensure_ascii=False) + "\n")
                made += 1
                seconds += row["duration_s"]
            meta.flush()

        for n, (take, seed, batch, new) in enumerate(todo, 1):
            wavs = teacher([c.get("read", c["ipa"]) for c in batch], batch[0]["teacher"], seed)
            jobs = []
            for clip, wav in zip(batch, wavs):
                if clip["id"] in new:
                    path = f"{clip['voice']}/{take_id(clip['id'], take)}.wav"
                    jobs.append((clip, take, path, pool.submit(save_clip, out / path, wav)))
            pending.append(jobs)
            if len(pending) > 3:
                collect()
            if n % 20 == 0 or n == len(todo):
                while pending and n == len(todo):
                    collect()
                dt = max(time.time() - t0, 1e-3)
                print(f"{made}/{total} takes, {seconds / 3600:.2f} h of audio, {made / dt:.1f} takes/s, "
                      f"RTF {dt / max(seconds, 1e-9):.4f}, {(total - made) / max(made, 1) * dt / 60:.0f} "
                      "min left", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
