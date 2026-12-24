"""Evaluation of a Vietnamese ViVut-TTS model: report.json, REPORT.md and index.html.

    python -m training.vi.evaluate --ckpt runs/vi/export/vivut.pt --onnx-dir runs/vi/export \
        --corpus runs/vi/corpus/corpus.jsonl --pack runs/vi/pack \
        --judge runs/vi/recognizer/judge.pt --systems runs/vi/systems --out runs/vi/report

Three steps by default; ``--steps`` picks some of them:

    audio    CPU  every ONNX build reads the test sentences, the main one the other suites too
    listen   GPU  the ladder (PyTorch), the recognizers, the judge, pitch, WeSpeaker, UTMOS.
                  Results are kept in ``--cache`` under the hash of the audio: a stopped run
                  continues, and the teacher and the other systems are scored only once
    report   CPU  spectrum, stability, statistics, tables and the listening page
    others   GPU  the part of "listen" that needs no model of ours: the teacher and the other
                  systems. Not needed before "listen", but it can be done long before

Suites: ``test`` (sentences of the corpus that nobody trained on), ``pairs`` (words that differ
in one tone or sound), ``zerobench`` (a public set we did not write) and ``stress``.

The audio and the speed of the other systems, and the speed of our builds, come from
``training.vi.benchmark_systems`` (``--systems``). Any other folder there with finished audio
takes part too: ``clips.jsonl`` with {"id", "sid", "voice" (the one of ours it is compared with,
or null), "own_voice", "gender", "text", "set": "test" or "pairs"}, the audio in ``<id>.wav``,
and optionally ``system.json`` {"label", "license", "note"}. Clips whose text or voice is not in
the present corpus or pack are left out.
``--asr`` takes faster-whisper model names or directories (by default Whisper large-v3 and what
is in ``runs/vi/asr``); all of them are reported, the first one also decides what is misread.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import platform
import shutil
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from types import SimpleNamespace

import numpy as np

from vivut.text.textnorm_vi import phonemize_vi, text_to_vi_ids
from training.vi import eval_metrics as metrics
from training.vi.benchmark_systems import (
    ROOT,
    SUITES,
    SYSTEMS,
    load_texts,
    load_voices,
    plan_readings,
    read_jsonl,
    write_jsonl,
)
from training.vi.eval_metrics import CLASSES, FS, HOP, difference, estimate
from training.vi.eval_report import write_report  # now, not after an hour of listening

SNRS = (5, 0)  # dB, pink noise
HARD = SNRS[-1]
RUNGS = {
    "voc": "Vocoder trên đặc trưng của giọng mẫu",
    "dur_f0": "Mô hình, trường độ và cao độ của giọng mẫu",
    "dur": "Mô hình, trường độ của giọng mẫu",
    "full": "Mô hình đầy đủ (PyTorch, cả câu)",
}
RATES = ("per", "ser", "ter")
WORKERS = 4


# -- the audio of every set ---------------------------------------------------------------
def load_audio(row: dict) -> np.ndarray:
    """24 kHz mono of a clip: ``pcm`` (a slice of the pack) or ``path`` (a wav file)."""
    if "pcm" in row:
        return row["pcm"].astype(np.float32) / 32768.0
    import soundfile as sf
    import soxr

    x, sr = sf.read(row["path"], dtype="float32")
    return x if sr == FS else soxr.resample(x, sr, FS)


def save_wav(path: Path, wav: np.ndarray) -> None:
    import soundfile as sf

    path.parent.mkdir(parents=True, exist_ok=True)
    sf.write(str(path), np.clip(np.nan_to_num(wav), -1.0, 1.0), FS, subtype="PCM_16")


def audio_key(row: dict) -> str:
    data = row["pcm"].tobytes() if "pcm" in row else Path(row["path"]).read_bytes()
    return hashlib.blake2b(data, digest_size=12).hexdigest()


def suite_texts(args) -> list[dict]:
    """The texts of all suites. With ``--limit`` a few from the whole length of every suite."""
    texts = load_texts(args.corpus, args.split)
    for suite in SUITES if args.limit else ():
        mine = [t for t in texts if t["suite"] == suite]
        keep = mine[:: max(1, -(-len(mine) // args.limit))]
        texts = [t for t in texts if t["suite"] != suite] + keep
    return texts


def load_clips(pack: Path, split: str, limit: int) -> list[dict]:
    """Teacher clips of one split; ``limit`` keeps the first sentences only."""
    rows = [c for c in read_jsonl(pack / "clips.jsonl") if c["split"] == split]
    names = ("tokens", "durs", "feats", "audio")
    arrays = {k: np.load(pack / f"{k}.npy", mmap_mode="r") for k in names}
    for c in rows:
        t = slice(c["tok_off"], c["tok_off"] + c["n_tok"])
        a, b = c["frame_off"], c["frame_off"] + c["n_frames"]
        c["sid"] = c["id"].removeprefix(f"{c['voice']}-")
        c["ids"], c["durs"] = (arrays[k][t].astype(np.int64) for k in ("tokens", "durs"))
        c["feats"], c["pcm"] = arrays["feats"][a:b], arrays["audio"][a * HOP : b * HOP]
    keep = set(sorted({c["sid"] for c in rows})[: limit or None])
    return [c for c in rows if c["sid"] in keep]


def onnx_builds(onnx_dir: Path | None) -> list[Path]:
    return sorted(onnx_dir.glob("*.onnx"), key=lambda p: -p.stat().st_size) if onnx_dir else []


def main_set(args) -> str:
    """The set the report is about: the fp32 build, which users get, or else the PyTorch model."""
    stems = [p.stem for p in onnx_builds(args.onnx_dir)]
    return next((s for s in stems if s.endswith("fp32")), stems[0] if stems else "full")


def other_systems(folder: Path | None) -> dict[str, dict]:
    """What is known about every system with a folder. One with only a system.json is announced:
    the report says that its audio is missing."""
    out = {}
    for path in sorted(folder.glob("*")) if folder else ():
        about = path / "system.json"
        if not (about.exists() or (path / "clips.jsonl").exists()):
            continue
        info = json.loads(about.read_text(encoding="utf-8")) if about.exists() else {}
        defaults = {"label": path.name, "license": None, "note": None, "voices": None,
                    "group": None, "facts": {}}
        out[path.name] = {**defaults, **SYSTEMS.get(path.name, {}), **info}
    order = [n for n in SYSTEMS if n in out]
    return {n: out[n] for n in dict.fromkeys([*order, *out])}


def finished_rows(folder: Path) -> list[dict]:
    """The clips of another system whose audio is really there: it may still be being made."""
    import soundfile as sf

    if not (folder / "clips.jsonl").exists():
        return []
    rows = []
    for line in (folder / "clips.jsonl").read_text(encoding="utf-8").splitlines():
        try:
            row = json.loads(line)
            if sf.info(str(folder / f"{row['id']}.wav")).frames:
                rows.append(row)
        except (ValueError, KeyError, OSError, RuntimeError):  # half a line, or no such file
            continue
    return rows


def collect(args, clips: list[dict]) -> dict[str, dict[str, list[dict]]]:
    """{suite: {set: rows}} of all audio that exists. A row has "id", "sid", "voice", "text",
    "ipa" and "pcm" or "path"; the suites add what their texts carry ("set", "kind", ...)."""
    main, own = main_set(args), args.out / "audio"
    # The phonemes of the pack have their punctuation where the teacher paused, not as in the text.
    clips = [{**c, "ipa": phonemize_vi(c["text"])} for c in clips]
    suites: dict = {"test": {"teacher": clips}, **{s: {} for s in SUITES}}
    for name in ("world", *RUNGS, *(p.stem for p in onnx_builds(args.onnx_dir)), "stream"):
        rows = [{k: c[k] for k in ("id", "sid", "voice", "text", "ipa")} for c in clips]
        rows = [{**r, "path": own / name / f"{r['id']}.wav"} for r in rows]
        if all(r["path"].exists() for r in rows):
            suites["test"][name] = rows
    texts = suite_texts(args)
    # Compared by sound: the normalizer may spell a word differently later on ("tòa", "toà").
    said = {t["id"]: metrics.spoken(phonemize_vi(t["text"])) for t in texts}
    by_id = {t["id"]: t for t in texts}
    by_sound = {(t["suite"], said[t["id"]]): t for t in texts}
    sids, voices = {c["sid"] for c in clips}, {None, *(c["voice"] for c in clips)}

    def add(name: str, rows: list[dict], folder: Path) -> None:
        for r in rows:
            suite, ipa = r.get("suite") or r.get("set", "test"), phonemize_vi(r["text"])
            sound = metrics.spoken(ipa)
            t = by_id.get(r["sid"])
            if t is None or said[t["id"]] != sound:  # ids of others, or of an older corpus
                t = by_sound.get((suite, sound))
            if t is None or (suite == "test" and t["id"] not in sids) or r["voice"] not in voices:
                continue  # an old sentence, or a voice that was replaced
            about = {k: t[k] for k in ("set", "kind", "word", "at", "category") if k in t}
            row = {**r, "sid": t["id"], "ipa": ipa, **about, "path": folder / f"{r['id']}.wav"}
            # The teacher has a take of its own only for the test sentences.
            key = "teacher" if name == "turbo_gpu" and suite != "test" else name
            suites[suite].setdefault(key, []).append(row)

    for suite in SUITES:
        if (own / suite / "clips.jsonl").exists():
            rows = read_jsonl(own / suite / "clips.jsonl")
            add(main, [{**r, "suite": suite} for r in rows], own / suite)
    for name in other_systems(args.systems):
        add(name, finished_rows(args.systems / name), args.systems / name)
    return suites


# -- step 1: audio of the ONNX builds -----------------------------------------------------
def _through_world(clip: dict) -> np.ndarray:
    from training.vi.compare import world_audio

    one = SimpleNamespace(
        audio=clip["pcm"].reshape(-1, HOP), feats=clip["feats"], durs=clip["durs"],
        frame_off=[0], n_frames=[clip["n_frames"]], tok_off=[0], n_tok=[len(clip["durs"])],
    )
    return world_audio(one, [{"clip": 0}])[0][0]


def render_world(args, clips: list[dict]) -> None:
    """The teacher taken apart by WORLD and put together again, without any model: what the way
    our model makes sound costs by itself. A trained vocoder can do better."""
    folder = args.out / "audio" / "world"
    done, source = folder / "source.txt", f"{file_id(args.pack / 'clips.jsonl')} {len(clips)}"
    if done.exists() and done.read_text(encoding="utf-8") == source:
        return
    shutil.rmtree(folder, ignore_errors=True)
    t0 = time.time()
    keep = ("pcm", "feats", "durs", "n_frames")
    tasks = [{k: np.array(c[k]) if k != "n_frames" else c[k] for k in keep} for c in clips]
    with ProcessPoolExecutor(WORKERS) as pool:
        for c, wav in zip(clips, pool.map(_through_world, tasks, chunksize=8)):
            save_wav(folder / f"{c['id']}.wav", wav)
    done.write_text(source, encoding="utf-8")
    print(f"[audio] teacher through WORLD: {time.time() - t0:.0f} s", flush=True)


def make_audio(args, clips: list[dict]) -> None:
    from training.hub import OnnxBackend

    side_step("WORLD", render_world, args, clips)
    voices, main = list(dict.fromkeys(c["voice"] for c in clips)), main_set(args)
    folder = args.out / "audio"
    for build in onnx_builds(args.onnx_dir):
        t0 = time.time()
        backend = OnnxBackend(build, args.onnx_dir / "vocab.json", num_threads=WORKERS)

        def speak(text: str, voice: str, stream: bool = False, backend=backend) -> np.ndarray:
            path = args.onnx_dir / "voices" / f"{voice}.bin"
            if stream:
                return np.concatenate(list(backend.stream(text, voice, voice_path=path)))
            return backend.synthesize(text, voice, voice_path=path)

        for c in clips:
            save_wav(folder / build.stem / f"{c['id']}.wav", speak(c["text"], c["voice"]))
            if build.stem == main:
                wav = speak(c["text"], c["voice"], stream=True)
                save_wav(folder / "stream" / f"{c['id']}.wav", wav)
        if build.stem == main:
            texts = [t for t in suite_texts(args) if t["suite"] in SUITES]
            raw = {c["id"]: c["text"] for c in read_jsonl(SUITES["stress"])}
            texts = [{**t, "text": raw[t["id"]]} if t["suite"] == "stress" else t for t in texts]
            done: dict[str, list] = {s: [] for s in SUITES}
            for t, voice in plan_readings(texts, voices, everyone=True):
                done[t["suite"]].append(speak_case(speak, t, voice, folder / t["suite"]))
            for suite, rows in done.items():
                if rows:
                    write_jsonl(folder / suite / "clips.jsonl", rows)
        print(f"[audio] {build.stem}: {time.time() - t0:.0f} s", flush=True)


def speak_case(speak, case: dict, voice: str, folder: Path) -> dict:
    """Read one text; a stress case also again and as a stream. A crash is a result."""
    row = {"id": f"{voice}-{case['id']}", "sid": case["id"], "voice": voice, "text": case["text"],
           "error": None}
    try:
        wav = speak(case["text"], voice)
        save_wav(folder / f"{row['id']}.wav", wav)
        if case["suite"] != "stress":
            return row
        again, stream = speak(case["text"], voice), speak(case["text"], voice, stream=True)
    except Exception as e:  # noqa: BLE001
        return {**row, "error": f"{type(e).__name__}: {e}"}
    same = len(wav) == len(again)
    return {**row, "finite": bool(np.isfinite(wav).all() and np.isfinite(stream).all()),
            "repeat": float(np.abs(wav - again).max(initial=0)) if same else 1.0,
            "stream_s": (len(stream) - len(wav)) / FS}


# -- step 2: models that listen -----------------------------------------------------------
class Cache:
    """Results on disk, one line each, under the hash of the audio they belong to."""

    def __init__(self, path: Path) -> None:
        self.path = path
        path.parent.mkdir(parents=True, exist_ok=True)
        self.rows = {r["key"]: r["value"] for r in read_jsonl(path)} if path.exists() else {}

    def add(self, key: str, value) -> None:
        self.rows[key] = value
        with self.path.open("a", encoding="utf-8", newline="\n") as f:
            f.write(json.dumps({"key": key, "value": value}, ensure_ascii=False) + "\n")


def default_asr() -> list[str]:
    """Whisper large-v3 and every other recognizer that was put into runs/vi/asr."""
    others = sorted((ROOT / "runs" / "vi" / "asr").glob("*/model.bin"))
    return ["large-v3", *(str(p.parent) for p in others)]


def conditions(suite: str, name: str, main: str) -> tuple:
    """Noise levels (None = quiet) a set is heard at. The steps of the ladder differ little, so
    they are heard only in the noise that shows it."""
    if suite != "test":
        return (None,)
    if name in ("teacher", main):
        return (None, *SNRS)
    return (HARD,) if name in (*RUNGS, "stream") else (None, HARD)


def asr_tag(model: str) -> str:
    return Path(model).name


def asr_key(model: str, audio: str, snr: float | None) -> str:
    return f"asr:{asr_tag(model)}:{audio}:{'clean' if snr is None else snr}"


def token_ids(args, text: str) -> np.ndarray:
    vocab = json.loads((args.corpus.parents[1] / "vocab.json").read_text(encoding="utf-8"))
    return np.array(text_to_vi_ids(text, vocab)[0], dtype=np.int64)


def file_id(path: Path) -> str:
    return hashlib.blake2b(path.read_bytes(), digest_size=6).hexdigest()


def render_ladder(args, clips: list[dict]) -> None:
    """The model in PyTorch, with parts of the teacher's reading put in its place."""
    import torch

    from training.models import ViVutPredictor, ViVutVocoder

    done = args.out / "audio" / "ladder.txt"
    source = f"{file_id(args.ckpt)} {file_id(args.pack / 'clips.jsonl')} {len(clips)}"
    if done.exists() and done.read_text(encoding="utf-8") == source:
        return
    for rung in RUNGS:  # never score the audio of an earlier model
        shutil.rmtree(args.out / "audio" / rung, ignore_errors=True)
    t0, ck = time.time(), torch.load(args.ckpt, map_location="cpu", weights_only=False)
    pred = ViVutPredictor(ck["predictor_config"])
    voc = ViVutVocoder(ck["vocoder_config"])
    pred.load_state_dict(ck["pred_state_dict"])
    voc.load_state_dict(ck["vocoder_state_dict"])
    pred.to(args.device).eval()
    voc.to(args.device).eval()
    with torch.inference_mode():
        for c in clips:
            ids, durs = (torch.from_numpy(c[k]).to(args.device) for k in ("ids", "durs"))
            f = torch.from_numpy(np.array(c["feats"])).to(args.device)[None]
            spk = torch.tensor([ck["voices"].index(c["voice"])], device=args.device)
            enc, _ = pred.encode_phonemes(ids[None], spk)
            out = list(pred.decode_frames(*pred.build_expansion_single(enc, durs), spk))
            parts = {"dur": out, "dur_f0": [f[..., 53], f[..., 54], *out[2:]]}
            # The latent has no counterpart in real speech: the vocoder always gets the model's.
            parts["voc"] = [
                f[..., 53], f[..., 54], f[..., :48], f[..., 48:53], out[4], f[..., 55],
            ]
            # From the text, as in the app: the tokens of the pack know where the teacher paused.
            text = torch.from_numpy(token_ids(args, c["text"])).to(args.device)
            parts["full"] = pred.infer_single(text[None], spk)[1:]
            for rung in RUNGS:
                wav = voc(*parts[rung], pred.get_dec_spk(spk))[0].cpu().numpy()
                save_wav(args.out / "audio" / rung / f"{c['id']}.wav", wav)
    done.write_text(source, encoding="utf-8")
    print(f"[listen] ladder: {time.time() - t0:.0f} s", flush=True)


class OutOfTime(Exception):
    pass


def transcribe(args, model: str, jobs: dict, cache: Cache, check_time) -> None:
    """``jobs``: {cache key: (row, noise level)}."""
    import torch

    from data.vi.asr import Transcriber

    precision = "int8_float16" if args.device == "cuda" else "int8"
    asr = Transcriber(model, device=args.device, compute_type=precision)
    t0, todo = time.time(), list(jobs.items())
    for i in range(0, len(todo), 128):
        check_time()
        part = todo[i : i + 128]
        wavs = [
            load_audio(r) if snr is None else metrics.add_noise(load_audio(r), snr, r["sid"])
            for _, (r, snr) in part
        ]
        pieces = [metrics.split_long(w) for w in wavs]
        heard = iter(asr([p for ps in pieces for p in ps]))
        for (key, _), ps in zip(part, pieces):
            cache.add(key, " ".join(next(heard) for _ in ps).strip())
        done = i + len(part)
        speed = done / (time.time() - t0)
        print(f"[listen] {asr_tag(model)} {done}/{len(todo)}, {speed:.0f} clips/s", flush=True)
    del asr
    torch.cuda.empty_cache()


def track_pitch(args, rows: list[tuple[str, dict, str]], cache: Cache) -> None:
    """Coarse F0 contours of our model and of both takes of the teacher, for the comparison."""
    from data.vi.f0 import WIDE_RANGE, Tracker, voice_range

    t0 = time.time()
    rows = [(name, r, k) for name, r, k in rows if name in ("teacher", main_set(args), "turbo_gpu")]
    if all(f"f0:{k}" in cache.rows for _, _, k in rows):
        return
    track = Tracker(args.device)
    for voice in dict.fromkeys(r["voice"] for _, r, _ in rows):
        mine = [(name, load_audio(r), k) for name, r, k in rows if r["voice"] == voice]
        wide = [track([x], *WIDE_RANGE)[0] for name, x, _ in mine if name == "teacher"]
        limits = voice_range(np.concatenate(wide))
        for _, x, k in mine:
            cache.add(f"f0:{k}", [round(float(v), 1) for v in track([x], *limits)[0]])
    print(f"[listen] pitch: {time.time() - t0:.0f} s", flush=True)


def score_clips(args, kind: str, rows: list[tuple[dict, str]], cache: Cache, check_time) -> None:
    """``kind``: "speaker" (WeSpeaker embedding) or "utmos" (predicted naturalness)."""
    import torch

    from training.perceptual import SpeakerEmbedding, UTMOSScorer

    t0, model = time.time(), None
    for r, k in rows:
        if f"{kind}:{k}" in cache.rows:
            continue
        check_time()
        make = {"speaker": SpeakerEmbedding, "utmos": UTMOSScorer}[kind]
        model = model or make().to(args.device).eval()
        with torch.no_grad():
            y = model(torch.from_numpy(load_audio(r)).to(args.device)[None], FS)
        cache.add(f"{kind}:{k}", [round(float(v), 4) for v in y.flatten()])
    print(f"[listen] {kind}: {time.time() - t0:.0f} s", flush=True)


def run_judge(args, judge, rows: list[tuple[dict, str]], cache: Cache, check_time) -> None:
    t0, tag = time.time(), file_id(args.judge)
    for r, k in rows:
        if f"judge-{tag}:{k}" not in cache.rows:
            check_time()
            ids = token_ids(args, r["text"])
            cache.add(f"judge-{tag}:{k}", metrics.judge_clip(judge, load_audio(r), ids))
    print(f"[listen] judge: {time.time() - t0:.0f} s", flush=True)


def judged(name: str, others: dict[str, dict]) -> bool:
    """The judge learned from the teacher's voices. It would favour us over systems with other
    voices, also over those that only imitate ours."""
    return name not in others or others[name]["voices"] == "teacher"


def side_step(name: str, step, *args) -> None:
    """A measurement the report can do without: a failure is printed, and the report names what
    is missing. The transcripts are not such a step."""
    try:
        step(*args)
    except OutOfTime:
        raise
    except Exception as e:  # noqa: BLE001
        print(f"[evaluate] WITHOUT {name}: {type(e).__name__}: {e}", flush=True)


def listen(args, clips: list[dict], ours: bool = True) -> None:
    """``ours=False``: only the teacher and the other systems."""
    import torch

    stop = time.time() + 60 * args.max_minutes if args.max_minutes else float("inf")

    def check_time() -> None:
        if time.time() > stop:
            raise OutOfTime

    if args.device == "cuda" and torch.cuda.mem_get_info()[0] < 4 * 2**30:
        raise SystemExit("Less than 4 GB of GPU memory is free; Whisper needs about 3 GB.")
    if args.judge:  # first, because the other recognizer must never get here
        from training.vi.recognizer import load_recognizer

        judge = load_recognizer(args.judge, args.device)
        if judge.role != "judge":
            raise SystemExit(f"{args.judge} is the recognizer the model was trained with.")
    if args.ckpt and ours:
        side_step("ladder", render_ladder, args, clips)
    suites, cache, main = collect(args, clips), Cache(args.cache), main_set(args)
    others = other_systems(args.systems)
    todo = [
        (suite, name, r, audio_key(r))
        for suite, sets in suites.items() for name, rows in sets.items()
        if ours or name == "teacher" or name in others
        for r in rows if not r.get("error")
    ]
    for model in args.asr:
        jobs = {
            asr_key(model, k, snr): (r, snr)
            for suite, name, r, k in todo for snr in conditions(suite, name, main)
        }
        jobs = {key: job for key, job in jobs.items() if key not in cache.rows}
        if jobs:
            transcribe(args, model, jobs, cache, check_time)

    if args.judge:
        rows = [(r, k) for suite, n, r, k in todo
                if suite in ("test", "pairs") and judged(n, others)]
        side_step("judge", run_judge, args, judge, rows, cache, check_time)
    test = [(name, r, k) for suite, name, r, k in todo if suite == "test"]
    side_step("pitch", track_pitch, args, test, cache)
    check_time()
    whole = [(r, k) for name, r, k in test if name in ("teacher", main, *others)]
    for kind in ("speaker", "utmos"):
        side_step(kind, score_clips, args, kind, whole, cache, check_time)


# -- step 3: the numbers ------------------------------------------------------------------
class Heard:
    """What the recognizers and the judge heard, from the cache."""

    def __init__(self, args, cache: dict) -> None:
        self.models, self.cache, self.keys, self.missing = args.asr, cache, {}, 0
        self.judge = args.judge and file_id(args.judge)

    def key(self, row: dict) -> str:
        name = str(row.get("path") or row["id"])
        if name not in self.keys:
            self.keys[name] = audio_key(row)
        return self.keys[name]

    def text(self, model: str, row: dict, snr: float | None = None) -> str:
        text = self.cache.get(asr_key(model, self.key(row), snr))
        self.missing += text is None
        return text or ""

    def sounds(self, row: dict) -> list[list] | None:
        return self.cache.get(f"judge-{self.judge}:{self.key(row)}")

    def value(self, kind: str, row: dict) -> list[float] | None:
        return self.cache.get(f"{kind}:{self.key(row)}")


def group_rows(rows: list[dict], voices: list[dict]) -> dict[str, list[int]]:
    """Row numbers of all clips, of each region and of each voice; where a system does not stand
    for a voice of ours, of its own voices."""
    region = {v["name"]: v["region"] for v in voices}
    groups = {"all": list(range(len(rows)))}
    for key in (lambda r: region.get(r["voice"]), lambda r: r["voice"] or r.get("own_voice")):
        for name in dict.fromkeys(key(r) for r in rows):
            if name:
                groups[name] = [i for i, r in enumerate(rows) if key(r) == name]
    return groups


def summarize(x: list, rows: list[dict], groups: dict[str, list[int]], f=lambda r: r) -> dict:
    return {
        g: estimate([x[i] for i in at], [rows[i]["sid"] for i in at], f)
        for g, at in groups.items()
    }


def report_recognizers(sets: dict, groups: dict, hear: Heard, main: str) -> dict:
    """Errors of every set for every recognizer, and the differences that matter."""
    out: dict = {k: {} for k in ("clarity", "vs_teacher", "vs_main", "classes")}
    sids = {n: [r["sid"] for r in rows] for n, rows in sets.items()}
    for model in hear.models:
        tag = asr_tag(model)
        errors = {
            (n, s): [metrics.count_errors(r["ipa"], hear.text(model, r, s)) for r in rows]
            for n, rows in sets.items() for s in conditions("test", n, main)
        }
        for part in out.values():
            part[tag] = {n: {} for n in sets}
        for (n, s), counts in errors.items():
            cond = "clean" if s is None else str(s)

            def gap(base: str, m: str, n=n, s=s, errors=errors) -> dict:
                x, y = ([c[m] for c in errors[k, s]] for k in (n, base))
                return difference(x, sids[n], y, sids[base])

            out["clarity"][tag][n][cond] = {
                m: summarize([c[m] for c in counts], sets[n], groups[n]) for m in RATES
            }
            out["classes"][tag][n][cond] = {
                k: estimate([c[k] for c in counts], sids[n]) for k in (*CLASSES, "vowel")
            }
            out["vs_teacher"][tag][n][cond] = {m: gap("teacher", m) for m in RATES}
            if n not in ("teacher", main, *RUNGS):
                out["vs_main"][tag][n][cond] = gap(main, "ser")
    return out


def summarize_judge(rows: list[dict], heard: list[list], groups: dict[str, list[int]],
                    region: dict[str, str]) -> dict:
    """Share of right onsets, nuclei, codas, tones and whole syllables, mean probability of the
    intended sound (it shows small differences better), tone confusions, frequent mistakes.

    ``region``: the accent of every voice. Sounds that it does not tell apart are no mistakes, only
    ``hoi_nga``, ``tones`` and the probabilities show them."""
    tones = ("ngang", "huyen", "sac", "hoi", "nga", "nang")
    accents = [region.get(r["voice"]) for r in rows]
    right = [[metrics.alike(h[1], h[2], accent) for h in clip] for clip, accent in zip(heard, accents)]

    def rate(role: str) -> dict:
        x = [[sum(ok for h, ok in zip(clip, oks) if h[0] == role), sum(h[0] == role for h in clip)]
             for clip, oks in zip(heard, right)]
        return summarize(x, rows, groups)

    roles = {r: rate(r) for r in ("onset", "glide", "nucleus", "coda", "tone")}
    wrong_in = [{h[3] for h, ok in zip(clip, oks) if not ok} for clip, oks in zip(heard, right)]
    n_syllables = [len({h[3] for h in clip}) for clip in heard]
    roles["syllable"] = summarize(
        [[n - len(w), n] for n, w in zip(n_syllables, wrong_in)], rows, groups
    )
    for r in ("coda", "tone"):
        p = [[h[4] for h in clip if h[0] == r] for clip in heard]
        roles[f"p_{r}"] = summarize([[sum(v), len(v)] for v in p], rows, groups)
    pair = [[h for h in clip if h[0] == "tone" and h[1] in ("hoi", "nga")] for clip in heard]
    roles["hoi_nga"] = summarize([[sum(h[1] == h[2] for h in x), len(x)] for x in pair], rows, groups)
    out: dict = {"accuracy": {g: {r: roles[r][g] for r in roles} for g in groups},
                 "tones": {}, "confusions": {}}
    for g, at in groups.items():
        m = np.zeros((6, 6), dtype=int)
        wrong: dict = {}
        total: dict = {}
        for (role, want, got, *_), ok in (x for i in at for x in zip(heard[i], right[i])):
            if role == "tone":
                m[tones.index(want), tones.index(got)] += 1
            total[role, want] = total.get((role, want), 0) + 1
            if not ok:
                wrong[role, want, got] = wrong.get((role, want, got), 0) + 1
        out["tones"][g] = m.tolist()
        worst = sorted(wrong.items(), key=lambda kv: -kv[1])[:12]
        out["confusions"][g] = [[*key, n, total[key[:2]]] for key, n in worst]
    return out


def judged_part(heard: list[list], at: int, role: str, region: str | None = None) -> bool:
    """Was this part of syllable ``at`` heard as intended?"""
    return any(part == role and k == at and metrics.alike(want, got, region)
               for part, want, got, k, _ in heard)


def report_pairs(sets: dict[str, list[dict]], hear: Heard, voices: list[dict]) -> dict:
    """Minimal pairs: the share of words whose contrast was heard, per kind. One draw = one word."""
    out: dict = {"own": {}, "tv48": {}, "judge": {}}
    region = {v["name"]: v["region"] for v in voices}
    role = {"tone": "tone", "stop": "tone", "coda": "coda", "onset": "onset"}
    for name, rows in sets.items():
        # A system with one voice may deliver the same file for both genders: count it once.
        rows = list({(r["sid"], hear.key(r)): {**r, "sid": r["word"]} for r in rows}.values())
        public = [r for r in rows if r["set"] == "tv48"]
        kinds = {k: [r for r in rows if r["set"] == "own" and r["kind"] == k] for k in role}
        for model in hear.models:
            tag = asr_tag(model)
            out["own"].setdefault(tag, {})[name] = {
                kind: summarize([[metrics.score_pair(r, hear.text(model, r), region.get(r["voice"]))[0], 1]
                                 for r in mine], mine, group_rows(mine, voices))
                for kind, mine in kinds.items()
            }
            x = [[metrics.score_pair_published(r["word"], hear.text(model, r)), 1] for r in public]
            out["tv48"].setdefault(tag, {})[name] = summarize(x, public, group_rows(public, voices))
        if hear.judge and all(hear.sounds(r) for r in rows):
            out["judge"][name] = {}
            for kind, mine in kinds.items():
                x = [[judged_part(hear.sounds(r), r["at"], role[kind], region.get(r["voice"])), 1]
                     for r in mine]
                out["judge"][name][kind] = summarize(x, mine, group_rows(mine, voices))
    return out


def expected_seconds(clips: list[dict]):
    """Seconds of speech a row should have, from the speaking rate of the teacher's voice (least
    squares per voice: the fastest one needs a third less time than the slowest).

    The line comes from sentences of 5 to 30 words with pauses in them and is too low for the
    shortest texts: a single word of the teacher lasts 1.4 to 2.6 times as long. Those get the mean
    time per sound and 0.1 s, which is right within 20% from one word to nine."""
    fit = {}
    for voice in dict.fromkeys(c["voice"] for c in clips):
        mine = [c for c in clips if c["voice"] == voice]
        n = [len(metrics.spoken(c["ipa"])) for c in mine]
        s = [metrics.inspect_audio(load_audio(c), 1.0)["speech_s"] for c in mine]
        mean = np.mean(s) / np.mean(n)
        fit[voice] = (*(np.polyfit(n, s, 1) if len(set(n)) > 1 else (mean, 0.0)), mean)

    def expect(row: dict) -> float:
        slope, start, mean = fit[row["voice"]]
        n = len(metrics.spoken(row["ipa"]))
        return float(max(start + slope * n, 0.1 + mean * n))

    return expect


def report_stress(rows: list[dict], hear: Heard, expect) -> list[dict]:
    """One row per stress case with everything that is wrong with it."""
    out = []
    for r in rows:
        row = {"id": r["sid"], "voice": r["voice"], "text": r["text"],
               "category": r.get("category"), "problems": []}
        if r.get("error"):
            row |= {"problems": ["crash"], "error": r["error"]}
        elif not metrics.spoken(r["ipa"]):  # nothing to say: anything but a crash is fine
            row["seconds"] = len(load_audio(r)) / FS
        else:
            row |= metrics.inspect_audio(load_audio(r), expect(r))
            if r.get("finite") is False:
                row["problems"].append("nan")
            heard = hear.text(hear.models[0], r)
            errors, total = metrics.count_errors(r["ipa"], heard)["per"]
            row |= {"per": errors / total, "heard": heard, "repeat": r.get("repeat"),
                    "stream_s": r.get("stream_s")}
            if row["per"] > metrics.LIMITS["per"]:
                row["problems"].append("per")
        out.append(row)
    return out


def count_readings(args, suites: dict, others: dict) -> dict[str, dict]:
    """{system: {"test": [read, wanted], "tv48": [...]}} for the texts that every system reads."""
    words = {t["id"] for t in suite_texts(args) if t.get("set") == "tv48"}
    wanted = {"test": {r["sid"] for r in suites["test"]["teacher"]}, "tv48": words}
    out = {}
    for n in others:
        rows = {"test": suites["test"].get(n, ()),
                "tv48": suites["pairs"].get("teacher" if n == "turbo_gpu" else n, ())}
        out[n] = {k: [len({r["sid"] for r in rows[k]} & wanted[k]), len(wanted[k])] for k in rows}
    return out


def length_gap_ms(rows: list[dict], ref: list[dict]) -> float:
    """Mean difference in length between two readings of the same clips."""
    n = {r["id"]: len(load_audio(r)) for r in ref}
    return float(np.mean([abs(len(load_audio(r)) - n[r["id"]]) for r in rows])) * 1000 / FS


def report_builds(args, sets: dict, main: str) -> dict:
    """File size of every ONNX build and how much its clips differ in length from the main one's."""
    return {
        p.stem: {"bytes": p.stat().st_size, "length_ms": length_gap_ms(sets[p.stem], sets[main])}
        for p in onnx_builds(args.onnx_dir)
    }


def report_speed(path: Path) -> dict:
    s = json.loads(path.read_text(encoding="utf-8"))
    out = {"label": s["label"], "model_bytes": s["model_bytes"], "threads": {}}
    for n, r in s["threads"].items():
        first, total, audio = np.array(r["runs"]).T
        rtf, wait = total / audio, 1000 * first
        out["threads"][n] = {
            "rtf": float(np.median(rtf)), "rtf_p95": float(np.percentile(rtf, 95)),
            "ttfa_ms": float(np.median(wait)), "ttfa_p95_ms": float(np.percentile(wait, 95)),
            "load_s": r["load_s"], "peak_mb": r["peak_mb"], "cpu_busy": r["cpu_busy"],
            "peak_gpu_mb": r.get("peak_gpu_mb"), "n": len(rtf),
        }
    return out


def freeze_first_run(rows: list[dict], path: Path) -> dict[str, dict]:
    """The first result of every held-out set, kept in ``path`` for good: once its mistakes are
    known, the rules can be fixed for them and the set says nothing any more.

    A set whose rows carry ``first_run`` was run before this file existed.
    """
    first = json.loads(path.read_text(encoding="utf-8")) if path.exists() else {}
    for name in dict.fromkeys(r["set"] for r in rows if r["set"] != "dev"):
        if name in first:
            continue
        mine = [r for r in rows if r["set"] == name]
        ok = [r.get("first_run", r["ok"]) for r in mine]
        first[name] = {
            "date": None if "first_run" in mine[0] else time.strftime("%Y-%m-%d %H:%M"),
            "n": len(mine), "ok": sum(ok), "raw_ok": sum(r["raw_ok"] for r in mine),
            "wrong": [r["id"] for r, good in zip(mine, ok) if not good],
        }
        if "first_run_before_fixes" in mine[0]:  # the older rules on the same new sentences
            first[name]["before"] = sum(r["first_run_before_fixes"] for r in mine)
    path.write_text(json.dumps(first, ensure_ascii=False, indent=1), encoding="utf-8")
    return first


def report_normalizer(args) -> dict:
    cases = read_jsonl(SUITES["stress"])
    # ZeroBench brings its own spelled-out readings; "expected" adds other ways to say the same.
    public = read_jsonl(SUITES["zerobench"]) if SUITES["zerobench"].exists() else []
    cases += [{**r, "set": "zerobench", "expected": r.get("expected") or r["spoken"]}
              for r in public if r["rewritten"]]
    rows = metrics.score_normalizer(cases)
    now = {}
    for name in dict.fromkeys(r["set"] for r in rows):
        mine = [r for r in rows if r["set"] == name]
        now[name] = [sum(r["raw_ok"] for r in mine), sum(r["ok"] for r in mine), len(mine)]
    keep = ("id", "set", "text", "read", "remark")
    # The training data were normalized with the rules of that day. Do these still read the same?
    corpus = read_jsonl(args.corpus)[: 100 * args.limit or None]
    corpus = [r for r in corpus if "ipa" in r]
    changed = [r["text"] for r in corpus
               if metrics.spoken(phonemize_vi(r["text"])) != metrics.spoken(r["ipa"])]
    return {"first": freeze_first_run(rows, args.cache.with_name("normalizer_first_run.json")),
            "now": now, "wrong": [
                {**{k: r.get(k) for k in keep}, "expected": metrics.expand(r["expected"])[0]}
                for r in rows if not r["ok"]],
            "corpus": {"n": len(corpus), "changed": len(changed), "examples": changed[:3]}}


def _compare(task: list[tuple]) -> dict:
    """``task``: (audio, coarse F0) of a reading and of the teacher's reading."""
    return metrics.compare_features(*(metrics.clip_features(x, np.array(f0)) for x, f0 in task))


def report_closeness(clips: list[dict], sets: dict, hear: Heard, main: str, voices) -> dict:
    """Our model against the teacher, and the teacher's second take, which is the ceiling."""
    ref, out = {(c["voice"], c["sid"]): c for c in clips}, {}
    with ProcessPoolExecutor(WORKERS) as pool:
        for n in (main, "turbo_gpu"):
            rows = [r for r in sets.get(n, []) if (r["voice"], r["sid"]) in ref]
            both = [(r, ref[r["voice"], r["sid"]]) for r in rows]
            if not rows or not all(hear.value("f0", r) for pair in both for r in pair):
                continue
            tasks = [[(load_audio(r), hear.value("f0", r)) for r in pair] for pair in both]
            found, groups = list(pool.map(_compare, tasks, chunksize=4)), group_rows(rows, voices)
            out[n] = {
                m: summarize([c[m] for c in found], rows, groups,
                             np.sqrt if m == "f0_rmse" else lambda r: r) for m in found[0]
            }
    return out


def build_report(args, clips: list[dict]) -> dict:
    voices, main, suites = load_voices(), main_set(args), collect(args, clips)
    others = other_systems(args.systems)
    hear, sets = Heard(args, Cache(args.cache).rows), suites["test"]
    if main not in sets:
        raise SystemExit(f"No audio of {main!r} in {args.out}: run the steps audio and listen.")
    labels = {"teacher": "Giọng mẫu VieNeu v3 Turbo", "world": "Giọng mẫu qua WORLD", **RUNGS,
              "stream": "Phát từng đoạn nhỏ"}
    small = next((p.stem for p in onnx_builds(args.onnx_dir)
                  if p.stem != main and p.stem.endswith("int8")), None)
    if small:
        labels[small] = "ViVút int8 (bản nhỏ)"
    groups = {n: group_rows(rows, voices) for n, rows in sets.items()}
    sids = {n: [r["sid"] for r in rows] for n, rows in sets.items()}
    shown = [n for n in sets if n in ("teacher", main, *others)]
    report: dict = {
        "meta": {
            "date": time.strftime("%Y-%m-%d %H:%M"), "main": main, "small": small,
            "split": args.split,
            "ckpt": args.ckpt and args.ckpt.name, "sentences": len({c["sid"] for c in clips}),
            "clips": len(clips), "machine": platform.processor(), "snrs": SNRS,
            "limits": metrics.LIMITS, "asr": [asr_tag(m) for m in args.asr],
            "voices": [v for v in voices if v["name"] in {c["voice"] for c in clips}],
        },
        "sets": {
            n: {"n": len(rows), "label": others[n]["label"] if n in others else labels.get(n, n)}
            for n, rows in sets.items()
        },
        "systems": {
            n: {k: s[k] for k in ("label", "license", "note", "group", "facts")}
            for n, s in others.items()
        },
        "readings": count_readings(args, suites, others),
        "absent": [s["label"] for n, s in SYSTEMS.items() if n not in others and n != "turbo_gpu"],
        **report_recognizers(sets, groups, hear, main),
        "builds": report_builds(args, sets, main),
        "pairs": report_pairs(suites["pairs"], hear, voices),
        "faithful": report_closeness(clips, sets, hear, main, voices),
        "normalizer": report_normalizer(args),
    }
    if args.judge:
        import torch

        saved = torch.load(args.judge, map_location="cpu", weights_only=True)
        report["guesses"] = saved.get("guesses")
        found = {n: [hear.sounds(r) for r in x] for n, x in sets.items() if judged(n, others)}
        report["judge"] = {
            n: summarize_judge(sets[n], h, groups[n], {v["name"]: v["region"] for v in voices})
            for n, h in found.items() if all(h)
        }
    report["zerobench"] = {asr_tag(m): {} for m in args.asr}
    for model in args.asr:
        for n, rows in suites["zerobench"].items():
            parts = {k: [r for r in rows if r["set"] == f"zerobench_{k}"]
                     for k in ("vietnamese", "code_switch", "challenging")}
            report["zerobench"][asr_tag(model)][n] = {
                k: estimate(
                    [metrics.count_errors(r["ipa"], hear.text(model, r))["ser"] for r in part],
                    [r["sid"] for r in part],
                ) for k, part in parts.items() if part
            }

    report["speaker"], report["utmos"] = {}, {}
    ref = [hear.value("speaker", c) for c in clips]
    for n in shown:
        emb = [hear.value("speaker", r) for r in sets[n]]
        if judged(n, others) and all(emb) and all(ref):
            own, other = metrics.speaker_similarity(sets[n], np.array(emb), clips, np.array(ref))
            report["speaker"][n] = {"own": summarize(own, sets[n], groups[n]),
                                    "other": summarize(other, sets[n], groups[n])}
        mos = [hear.value("utmos", r) for r in sets[n]]
        if all(mos):
            report["utmos"][n] = summarize([[m[0], 1] for m in mos], sets[n], groups[n])

    expect = expected_seconds(clips)
    report["stability"] = {
        n: report_stress(rows, hear, expect) for n, rows in suites["stress"].items()
    }
    report["test_audio"] = {}
    for n in [n for n in ("teacher", main, "stream") if n in sets]:
        checks = [metrics.inspect_audio(load_audio(r), expect(r)) for r in sets[n]]
        report["test_audio"][n] = {
            "n": len(checks), "bad": sum(bool(c["problems"]) for c in checks),
            "problems": [p for c in checks for p in c["problems"]],
            "level_db": [c["level_db"] for c in checks if "level_db" in c],
        }
    commas = {n: [metrics.comma_pauses(load_audio(r), r["ipa"]) for r in sets[n]] for n in shown}
    report["commas"] = {n: summarize(x, sets[n], groups[n]) for n, x in commas.items()}
    report["commas_vs_teacher"] = difference(
        commas[main], sids[main], commas["teacher"], sids["teacher"]
    )
    pauses = {n: [[metrics.count_pauses(load_audio(r)), 1] for r in sets[n]]
              for n in ("teacher", main)}
    report["pauses"] = {n: summarize(x, sets[n], groups[n]) for n, x in pauses.items()}
    # "full" is the checkpoint itself: another length means that the builds are not made from it.
    report["length_gap_ms"] = {
        n: length_gap_ms(sets[n], sets[main]) for n in ("full", "stream") if n in sets
    }
    names = [f"vivut-{p.stem}" for p in onnx_builds(args.onnx_dir)] + list(others)
    paths = [args.systems / n / "speed.json" for n in names] if args.systems else []
    report["speed"] = {p.parent.name: report_speed(p) for p in paths if p.exists()}
    if hear.missing:
        raise SystemExit(f"{hear.missing} transcripts are missing: run the step listen again.")
    return report


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    ap.add_argument("--pack", type=Path, required=True)
    ap.add_argument("--corpus", type=Path, required=True, help="corpus.jsonl")
    ap.add_argument("--ckpt", type=Path, help="release checkpoint, for the ladder")
    ap.add_argument("--onnx-dir", type=Path, help="export directory: *.onnx, voices/, vocab.json")
    ap.add_argument("--judge", type=Path, help="judge.pt of training.vi.recognizer")
    ap.add_argument("--systems", type=Path, help="output of training.vi.benchmark_systems")
    ap.add_argument("--asr", nargs="+", default=default_asr(), help="recognizers, main one first")
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--cache", type=Path, default=Path("runs/vi/eval_cache.jsonl"))
    ap.add_argument("--split", default="test")
    ap.add_argument("--limit", type=int, default=0, help="quick check: N texts of every suite")
    ap.add_argument("--steps", nargs="+", choices=["audio", "others", "listen", "report"],
                    default=["audio", "listen", "report"])
    ap.add_argument("--max-minutes", type=float, default=0, help="time limit of listen or others")
    ap.add_argument("--device", default="cuda")
    args = ap.parse_args(argv)
    if args.steps != ["others"] and not (args.ckpt or args.onnx_dir):
        ap.error("give --ckpt, --onnx-dir or both")

    clips = load_clips(args.pack, args.split, args.limit)
    if not clips:
        raise SystemExit(f"{args.pack} has no clips in the split {args.split!r}")
    if "audio" in args.steps:
        make_audio(args, clips)
    for step in ("others", "listen"):
        if step not in args.steps:
            continue
        try:
            listen(args, clips, ours=step == "listen")
        except OutOfTime:
            print(f"[listen] stopped after {args.max_minutes} min; run it again to continue")
            return 3
    if "report" in args.steps:
        report = build_report(args, clips)
        text = json.dumps(report, ensure_ascii=False, indent=1)
        (args.out / "report.json").write_text(text, encoding="utf-8")
        write_report(report, collect(args, clips)["test"], args.out)
        print(f"[report] {args.out / 'REPORT.md'}, {args.out / 'index.html'}")
    return 0


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8")
    raise SystemExit(main())
