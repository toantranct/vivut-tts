"""Other Vietnamese systems that run locally: same sentences, same machine.

Two commands. The first makes the audio, once; later only new sentences are added.
``turbo_gpu`` (the teacher) is the only system that uses CUDA and can be run on its own.

    python -m training.vi.benchmark_systems --corpus runs/vi/corpus/corpus.jsonl \
        --out runs/vi/systems --piper-python <venv>/python.exe

The second measures the speed, of our exported builds too. It needs a quiet machine. Other
systems are measured once; delete their speed.json to measure them again:

    python -m training.vi.benchmark_systems --speed --corpus runs/vi/corpus/corpus.jsonl \
        --onnx-dir runs/vi/export --out runs/vi/systems --piper-python <venv>/python.exe

Files in ``<out>/<system>/``:
    clips.jsonl   {"id", "sid", "suite", "voice", "own_voice", "text"} per clip, audio in
                  <id>.wav (mono PCM16 at the system's own sample rate)
    speed.json    {"label", "model_bytes", "threads": {"1": {"load_s", "peak_mb", "cpu_busy",
                   "runs": [[first chunk s, total s, audio s], ...]}, ...}}; the total time is
                  that of a whole sentence at once where a system has such a mode

Every job runs in a process of its own, so threads, load time and peak memory are its own.
All systems get the normalized text: the table compares voices, not number readers.
Piper is GPL and needs its own environment (``pip install piper-tts soundfile``).
"""
from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import tempfile
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
THREADS = (1, 2, 4)
SPEED_SENTENCES = 10
BUSY = 0.25  # share of the CPU in use by others from which a timing is only a rough number
# Text files of the suites besides the test split of the corpus. ZeroBench-TTS is CC BY-NC and
# only for evaluation, so its texts stay outside the repository and may be missing.
SUITES = {
    "pairs": ROOT / "data" / "vi" / "minimal_pairs.jsonl",
    "zerobench": ROOT / "runs" / "vi" / "eval_text" / "zerobench.jsonl",
    "stress": ROOT / "data" / "vi" / "stress_cases.jsonl",
}

_TURBO, _NANO = "pnnbao-ump/VieNeu-TTS-v3-Turbo", "pnnbao-ump/VieNeu-TTS-v3-Nano"
_CODEC = "OpenMOSS-Team/MOSS-Audio-Tokenizer-Nano"
_MMS = "facebook/mms-tts-vie"
_PIPER_REPO = "rhasspy/piper-voices"
_PIPER = "vi/vi_VN/vais1000/medium/vi_VN-vais1000-medium.onnx"

# "voices": "teacher" = the presets named in voices.json, a dict = preset per (region, gender),
# None = the system has a single voice. "note" is for the reader of the report.
SYSTEMS: dict[str, dict] = {
    "turbo_gpu": {
        "label": "VieNeu v3 Turbo (GPU)",
        "note": "chính là giọng mẫu, đọc lại lần hai và không qua lọc",
        "license": "Apache-2.0",
        "voices": "teacher",
        "files": [(_TURBO, "update/model.safetensors"), (_CODEC, "*.safetensors")],
    },
    "turbo_int8": {
        "label": "VieNeu v3 Turbo int8",
        "note": "giọng mẫu ở bản nén, chạy trên CPU",
        "license": "Apache-2.0",
        "voices": "teacher",
        "files": [(_TURBO, "onnx_int8/*"), (f"{_CODEC}-ONNX", "moss_audio_tokenizer_decode_*")],
    },
    "nano": {
        "label": "VieNeu v3 Nano",
        "license": "Apache-2.0",
        "voices": {
            ("Bắc", "female"): "Mai Anh", ("Bắc", "male"): "Minh Quân",
            ("Nam", "female"): "Ái Hân", ("Nam", "male"): "Adam",
        },
        "files": [
            (_NANO, f"{name}.onnx")
            for name in ("text_encoder", "duration_predictor", "vector_estimator", "codec_decoder")
        ],
    },
    "mms": {
        "label": "Meta MMS-TTS (vie)",
        "license": "CC BY-NC 4.0 (cấm dùng thương mại)",
        "voices": None,
        "files": [(_MMS, "model.safetensors")],
    },
    "piper": {
        "label": "Piper vais1000 medium",
        "license": "Piper GPL-3.0, dữ liệu giọng CC BY 4.0",
        "voices": None,
        "files": [(_PIPER_REPO, _PIPER)],
    },
    "chotu_en": {
        "label": "Chotu v0.3 tiếng Anh",
        "note": "chưa học tiếng Việt, cho biết điểm khởi đầu",
        "license": "Apache-2.0",
        "voices": None,
        "files": [("KingNish/Chotu-TTS-v0.3", "chotu_tts_v0_3_int8_mm.onnx")],
    },
}


# -- one system, inside its own process ---------------------------------------------------
class Turbo:
    sr = 48000

    def __init__(self, job: dict) -> None:
        from vieneu import Vieneu

        if job["system"] == "turbo_gpu":
            import torch

            if not torch.cuda.is_available():
                raise RuntimeError("turbo_gpu needs CUDA")
            self.tts = Vieneu()
        else:
            self.tts = Vieneu(device="cpu", precision="int8", threads=job["threads"])

    def stream(self, text: str, voice: str):
        return self.tts.infer_stream(text, voice=voice)

    def batch(self, texts: list[str], voice: str) -> list[np.ndarray]:
        return self.tts.infer_batch(texts, voice=voice)  # one by one on the CPU


class Nano:
    sr = 24000

    def __init__(self, job: dict) -> None:
        from vieneu import Vieneu

        self.tts = Vieneu(mode="v3nano", threads=job["threads"])

    def stream(self, text: str, voice: str):
        yield self.tts.infer(text, voice=voice, seed=0)


class Mms:
    def __init__(self, job: dict) -> None:
        import torch
        from transformers import AutoTokenizer, VitsModel

        torch.set_num_threads(job["threads"])
        torch.manual_seed(0)
        self.torch, self.tok = torch, AutoTokenizer.from_pretrained(_MMS)
        self.model = VitsModel.from_pretrained(_MMS).eval()
        self.sr = self.model.config.sampling_rate

    def stream(self, text: str, voice: None):
        with self.torch.inference_mode():
            yield self.model(**self.tok(text, return_tensors="pt")).waveform[0].numpy()


class Piper:
    def __init__(self, job: dict) -> None:
        import onnxruntime as ort
        from piper_tts import PiperVoice

        self.voice = PiperVoice.load(job["model"])
        so = ort.SessionOptions()  # load() has no option for the threads
        so.intra_op_num_threads = job["threads"]
        self.voice.session = ort.InferenceSession(job["model"], so, ["CPUExecutionProvider"])
        self.sr = self.voice.config.sample_rate

    def stream(self, text: str, voice: None):
        return (chunk.audio_float_array for chunk in self.voice.synthesize(text))


class ViVut:
    """The English release, or an exported Vietnamese build (``job["model"]`` in its directory)."""

    sr = 24000

    def __init__(self, job: dict) -> None:
        from training.hub import OnnxBackend, get_onnx_model_path, get_vocab_path

        self.dir = Path(job["model"]).parent if job["model"] else None
        model = job["model"] or get_onnx_model_path("int8_mm")
        vocab = self.dir / "vocab.json" if self.dir else get_vocab_path()
        self.tts = OnnxBackend(model, vocab, num_threads=job["threads"])

    def _voice(self, voice: str | None) -> tuple[str, Path]:
        from training.hub import get_voice_path

        if self.dir:
            return voice, self.dir / "voices" / f"{voice}.bin"
        return "af_bella", get_voice_path("af_bella")

    def stream(self, text: str, voice: str | None):
        name, path = self._voice(voice)
        return self.tts.stream(text, name, voice_path=path)

    def whole(self, text: str, voice: str | None) -> np.ndarray:
        name, path = self._voice(voice)
        return self.tts.synthesize(text, name, voice_path=path)


ADAPTERS = {
    "turbo_gpu": Turbo, "turbo_int8": Turbo, "nano": Nano, "mms": Mms, "piper": Piper,
    "chotu_en": ViVut, "vivut": ViVut,
}


def peak_memory_mb() -> float:
    if os.name != "nt":
        import resource

        return resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024
    import ctypes
    from ctypes import wintypes

    class Counters(ctypes.Structure):
        _fields_ = [("cb", wintypes.DWORD), ("faults", wintypes.DWORD)]
        _fields_ += [(name, ctypes.c_size_t) for name in ("peak", "now", *"abcdef")]

    c = Counters(cb=ctypes.sizeof(Counters))
    kernel32, psapi = ctypes.WinDLL("kernel32"), ctypes.WinDLL("psapi")
    kernel32.GetCurrentProcess.restype = wintypes.HANDLE
    psapi.GetProcessMemoryInfo.argtypes = [
        wintypes.HANDLE, ctypes.POINTER(Counters), wintypes.DWORD,
    ]
    if not psapi.GetProcessMemoryInfo(kernel32.GetCurrentProcess(), ctypes.byref(c), c.cb):
        raise ctypes.WinError()
    return c.peak / 2**20


def child(job: dict) -> dict:
    import soundfile as sf

    np.random.seed(0)
    t0 = time.perf_counter()
    system = ADAPTERS[job["system"]](job)
    warm = (job["speed"] or job["clips"])[0]
    for _ in system.stream(warm["text"], warm["own_voice"]):
        pass
    result = {"load_s": time.perf_counter() - t0, "runs": []}

    def save(clip: dict, wav: np.ndarray) -> None:
        wav = np.clip(np.nan_to_num(np.asarray(wav, dtype=np.float32).reshape(-1)), -1.0, 1.0)
        sf.write(str(Path(job["out"]) / f"{clip['id']}.wav"), wav, system.sr, subtype="PCM_16")

    if hasattr(system, "batch"):
        for voice in dict.fromkeys(c["own_voice"] for c in job["clips"]):
            clips = [c for c in job["clips"] if c["own_voice"] == voice]
            for clip, wav in zip(clips, system.batch([c["text"] for c in clips], voice)):
                save(clip, wav)
    else:
        for clip in job["clips"]:
            save(clip, np.concatenate(list(system.stream(clip["text"], clip["own_voice"]))))

    start = time.perf_counter()
    for turn in range(job["repeats"]):
        if turn and time.perf_counter() - start > 30:
            break  # a slow system: its times are long enough to measure them once
        for s in job["speed"]:
            t0, first, n = time.perf_counter(), 0.0, 0
            for chunk in system.stream(s["text"], s["own_voice"]):
                first = first or time.perf_counter() - t0
                n += np.size(chunk)
            if hasattr(system, "whole"):
                t0 = time.perf_counter()
                n = np.size(system.whole(s["text"], s["own_voice"]))
            result["runs"].append([first, time.perf_counter() - t0, n / system.sr])
    result["peak_mb"] = peak_memory_mb()
    if job["system"] == "turbo_gpu":
        import torch

        result["peak_gpu_mb"] = torch.cuda.max_memory_reserved() / 2**20
    return result


# -- the parent ---------------------------------------------------------------------------
def cpu_busy(seconds: float = 0.5) -> float:
    """Share of the machine's CPU time in use right now, by all processes."""
    if os.name != "nt":
        return min(1.0, os.getloadavg()[0] / (os.cpu_count() or 1))
    import ctypes

    def times() -> tuple[int, int]:
        idle, kernel, user = (ctypes.c_ulonglong() for _ in range(3))
        ctypes.windll.kernel32.GetSystemTimes(*map(ctypes.byref, (idle, kernel, user)))
        return idle.value, kernel.value + user.value  # kernel time includes idle time

    a = times()
    time.sleep(seconds)
    b = times()
    return 1.0 - (b[0] - a[0]) / max(b[1] - a[1], 1)


def run_child(system: str, threads: int, clips=(), speed=(), out: Path | None = None,
              model: str | Path | None = None, python: str = sys.executable) -> dict:
    """Run one job in a new process. Raises with the end of its output when it fails."""
    job = {
        "system": system, "threads": threads, "clips": list(clips), "speed": list(speed),
        "repeats": 3, "out": str(out or ""), "model": str(model) if model else None,
    }
    env = {**os.environ, "PYTHONIOENCODING": "utf-8", "TOKENIZERS_PARALLELISM": "false"}
    env |= {"OMP_NUM_THREADS": str(threads), "MKL_NUM_THREADS": str(threads)}
    if system != "turbo_gpu":
        env["CUDA_VISIBLE_DEVICES"] = "-1"
    # Making audio is a long background job; timings need the normal priority.
    flags = subprocess.BELOW_NORMAL_PRIORITY_CLASS if os.name == "nt" and clips else 0
    busy = cpu_busy()
    with tempfile.TemporaryDirectory() as tmp:
        job_file, result_file = Path(tmp) / "job.json", Path(tmp) / "result.json"
        job_file.write_text(json.dumps(job), encoding="utf-8")
        # -P keeps training/vi (dataset.py, train.py) off the import path of the child.
        p = subprocess.run(
            [python, "-P", __file__, "--child", str(job_file), str(result_file)],
            check=False, cwd=ROOT, env=env, creationflags=flags,
            capture_output=True, text=True, encoding="utf-8", errors="replace",
        )
        if p.returncode or not result_file.exists():
            raise RuntimeError(f"{system} failed:\n{(p.stdout + p.stderr)[-2000:]}")
        return {**json.loads(result_file.read_text(encoding="utf-8")), "cpu_busy": busy}


def read_jsonl(path: str | Path) -> list[dict]:
    with Path(path).open(encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def write_jsonl(path: str | Path, rows) -> None:
    text = "".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows)
    Path(path).write_text(text, encoding="utf-8", newline="\n")


def load_voices() -> list[dict]:
    return json.loads((ROOT / "data" / "vi" / "voices.json").read_text(encoding="utf-8"))


def voice_pairs(system: str, voices: list[dict]) -> list[tuple[str | None, str | None]]:
    """[(our voice, matching preset of the system)]."""
    presets = SYSTEMS[system]["voices"]
    if presets is None:
        return [(None, None)]
    if presets == "teacher":
        return [(v["name"], v["teacher"]) for v in voices]
    kinds = [(v["name"], (v["region"], v["gender"])) for v in voices]
    return [(name, presets[kind]) for name, kind in kinds if kind in presets]


def load_texts(corpus: str | Path, split: str) -> list[dict]:
    """Everything to read aloud, already normalized: [{"id", "suite", "text", ...}]."""
    from vivut.text.textnorm_vi import normalize_vi

    texts = [
        {"id": r["id"], "suite": "test", "text": r.get("norm") or normalize_vi(r["text"])}
        for r in read_jsonl(corpus) if r["split"] == split
    ]
    for suite, path in SUITES.items():
        rows = read_jsonl(path) if path.exists() else []
        texts += [
            {**r, "suite": suite, "text": normalize_vi(r.get("spoken") or r["text"])} for r in rows
        ]
    return texts


def plan_readings(texts: list[dict], voices: list, everyone: bool) -> list[tuple[dict, object]]:
    """Who reads what: one voice per text in turn. With ``everyone`` each voice reads the test
    sentences and the 48 public word pairs, whose published scores are per voice."""
    out, turn = [], dict.fromkeys(["test", *SUITES], 0)
    for t in texts:
        if everyone and (t["suite"] == "test" or t.get("set") == "tv48"):
            out += [(t, v) for v in voices]
        else:
            out.append((t, voices[turn[t["suite"]] % len(voices)]))
            turn[t["suite"]] += 1
    return out


def plan_clips(system: str, texts: list[dict], voices: list[dict]) -> list[dict]:
    """The teacher reads every test sentence with every voice (a second take shows how much two
    good readings differ), and it alone reads the stress cases and our own word pairs, as the
    reference."""
    if system != "turbo_gpu":
        texts = [t for t in texts if t["suite"] != "stress" and t.get("set") != "own"]
    texts = [t for t in texts if any(c.isalnum() for c in t["text"])]  # not "..." or an emoji
    return [
        {"id": f"{name or system}-{t['id']}", "sid": t["id"], "suite": t["suite"], "voice": name,
         "own_voice": own, "text": t["text"]}
        for t, (name, own) in plan_readings(
            texts, voice_pairs(system, voices), everyone=system == "turbo_gpu"
        )
    ]


def make_audio(system: str, clips: list[dict], out: Path, **kwargs) -> None:
    out.mkdir(parents=True, exist_ok=True)
    manifest = out / "clips.jsonl"
    done = {c["id"]: c for c in read_jsonl(manifest)} if manifest.exists() else {}

    def same_sounds(a: str, b: str) -> bool:
        """The normalizer may spell a word differently later on ("tòa", "toà")."""
        from vivut.text.textnorm_vi import phonemize_vi

        return a == b or phonemize_vi(a) == phonemize_vi(b)

    def is_done(c: dict) -> bool:
        old = done.get(c["id"])
        return (old is not None and old.get("own_voice") == c["own_voice"]
                and same_sounds(old["text"], c["text"]) and (out / f"{c['id']}.wav").exists())

    todo = [c for c in clips if not is_done(c)]
    if todo:
        t0 = time.time()
        run_child(system, 4, clips=todo, out=out, **kwargs)
        print(f"[{system}] {len(todo)} clips in {time.time() - t0:.0f} s", flush=True)
    write_jsonl(manifest, (done | {c["id"]: c for c in clips}).values())


def model_bytes(system: str) -> int:
    from huggingface_hub import snapshot_download

    return sum(
        f.stat().st_size
        for repo, pattern in SYSTEMS[system]["files"]
        for f in Path(snapshot_download(repo, allow_patterns=pattern)).glob(pattern)
    )


def measured(folder: Path) -> bool:
    """Is there a speed.json, taken while nothing else was running?"""
    path = folder / "speed.json"
    if not path.exists():
        return False
    runs = json.loads(path.read_text(encoding="utf-8"))["threads"].values()
    return max(r["cpu_busy"] for r in runs) <= BUSY


def measure_speed(system: str, label: str, size: int, texts: list[dict], out: Path, **kwargs):
    out.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    threads = (4,) if system == "turbo_gpu" else THREADS
    runs = {n: run_child(system, n, speed=texts, **kwargs) for n in threads}
    result = {"label": label, "model_bytes": size, "threads": runs}
    (out / "speed.json").write_text(json.dumps(result, ensure_ascii=False), encoding="utf-8")
    busy = max(r["cpu_busy"] for r in runs.values())
    print(f"[{out.name}] {time.time() - t0:.0f} s, CPU up to {busy:.0%} busy before", flush=True)


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    ap.add_argument("--corpus", required=True, help="corpus.jsonl")
    ap.add_argument("--split", default="test")
    ap.add_argument("--out", required=True)
    ap.add_argument("--systems", nargs="*", choices=list(SYSTEMS), default=list(SYSTEMS))
    ap.add_argument("--piper-python", help="python with piper-tts; Piper is skipped without it")
    ap.add_argument("--speed", action="store_true", help="measure speed instead of making audio")
    ap.add_argument("--onnx-dir", help="with --speed: also every build of this export directory")
    args = ap.parse_args(argv)

    texts, voices, out = load_texts(args.corpus, args.split), load_voices(), Path(args.out)
    counts = {s: sum(t["suite"] == s for t in texts) for s in ("test", *SUITES)}
    print(f"{counts}, {len(voices)} voices", flush=True)

    by_length = sorted((t["text"] for t in texts if t["suite"] == "test"), key=len)
    picks = [by_length[int(i)] for i in np.linspace(0, len(by_length) - 1, SPEED_SENTENCES)]
    def run_system(system: str) -> None:
        kwargs: dict = {}
        if system == "piper":
            from huggingface_hub import hf_hub_download  # not in Piper's own environment

            hf_hub_download(_PIPER_REPO, f"{_PIPER}.json")
            kwargs = {"python": args.piper_python, "model": hf_hub_download(_PIPER_REPO, _PIPER)}
        if not args.speed:
            make_audio(system, plan_clips(system, texts, voices), out / system, **kwargs)
            return
        read = [{"text": t, "own_voice": voice_pairs(system, voices)[0][1]} for t in picks]
        label, size = SYSTEMS[system]["label"], model_bytes(system)
        measure_speed(system, label, size, read, out / system, **kwargs)

    def time_build(model: Path) -> None:
        read = [{"text": t, "own_voice": voices[0]["name"]} for t in picks]
        folder, size = out / f"vivut-{model.stem}", model.stat().st_size
        measure_speed("vivut", model.stem, size, read, folder, model=model)

    jobs: list[tuple] = []  # (name, function, its argument); our builds first
    if args.speed and args.onnx_dir:
        builds = sorted(Path(args.onnx_dir).resolve().glob("*.onnx"))
        jobs += [(model.stem, time_build, model) for model in builds]
    for system in args.systems:
        if args.speed and measured(out / system):
            print(f"[{system}] speed is known", flush=True)
        elif system == "piper" and not Path(args.piper_python or "missing").is_file():
            print("[piper] skipped: --piper-python is missing", flush=True)
        else:
            jobs.append((system, run_system, system))
    failed = 0
    for name, step, what in jobs:
        try:
            step(what)
        except Exception as e:  # noqa: BLE001  (the others still count)
            print(f"[{name}] {type(e).__name__}: {e}", flush=True)
            failed = 1
    return failed


if __name__ == "__main__":
    if sys.argv[1:2] == ["--child"]:
        result = child(json.loads(Path(sys.argv[2]).read_text(encoding="utf-8")))
        Path(sys.argv[3]).write_text(json.dumps(result), encoding="utf-8")
        raise SystemExit(0)
    sys.stdout.reconfigure(encoding="utf-8")
    raise SystemExit(main())
