"""How fast several Vietnamese voices are on this computer: the same sentences, one thread, in turns.

    python benchmarks/speed/systems.py                     # needs uv (docs.astral.sh/uv) and, for JavaScript, Node 20
    python benchmarks/speed/systems.py --only vivut piper
    python benchmarks/speed/systems.py --markdown table.md --json numbers.json

Every system is installed into an environment of its own, from where its makers publish it, and works in a process of
its own. The systems download their models themselves: about 2 GB for all of them, half of it for ZeroTTS. When
everybody is ready they take turns, sentence by sentence, so that a busy moment of the computer hits all alike. Each
sentence is read three times and the fastest time counts; the table has the middle of the sentences. Everybody gets one
thread, whatever they would take otherwise: most of them are faster with more. Only `zerotts-4`, which is measured when
--only names it, has four. The environments stay in their folder, about 2.5 GB, for the next time.

first sound  until the first piece of sound is there; for a system that cannot stream inside of a sentence, all of it.
memory       the most that the process has had, with Python or Node and everything that it has loaded.

The sentences are test sentences of data/vi/heldout.tsv, where their sources are, in the form in which they are read:
numbers are written in words already. Nobody listens here, and fast is not clear: see docs/evaluation.md for that.
"""

from __future__ import annotations

import argparse
import datetime
import json
import os
import platform
import queue
import shutil
import statistics
import subprocess
import sys
import tempfile
import threading
import time
from collections.abc import Callable, Iterable
from importlib.metadata import version
from pathlib import Path
from typing import Any, NamedTuple

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
SENTENCES = """nhóm máu của bạn là gì?
một lỗi không mong muốn đã xảy ra.
cái máy bán hàng tự động này không hoạt động.
những quý ông không bao giờ để ý những chuyện nhỏ nhặt.
bây giờ tôi đang làm việc, nên là tôi sẽ gọi cho bạn sau.
trường trung học phổ thông nguyễn khuyến thắng năm hai trong trận chung kết.
các đảo ở biển đa số là đất đá và bị bao quanh bởi một phần băng tuyết quanh năm.
dứa được ăn tươi hoặc đóng hộp dưới dạng khoanh, miếng, nước ép hoặc nước quả hỗn hợp.
giá trị ròng của cá nhân là chênh lệch giữa tổng tài sản của một cá nhân và tổng nợ phải trả.
có tới hai phần ba số khách hàng chọn trả góp hai triệu không trăm năm mươi nghìn đồng mỗi tháng.
rất nhiều nền văn minh phát triển rực rỡ cùng với việc tìm ra và ứng dụng đồng điếu và đồng thau trên thế giới.
những vằn sọc độc nhất của ngựa vằn khiến chúng trở thành một trong những loài động vật quen thuộc nhất đối với con người.""".split(
    "\n"
)
WARM_UP = "xin chào các bạn, hôm nay trời đẹp quá."
MARK = "SYSTEMS-JSON "  # before the numbers in a log
CALM = 0.15  # as busy as a computer may be that has nothing else to do


class Voice(NamedTuple):
    """An opened system: how to say a sentence as a whole, and piece by piece if it can do that inside of a sentence."""

    rate: int
    whole: Callable[[str], Any]
    stream: Callable[[str], Iterable[Any]] | None = None


# How each system is called, as its own documentation shows it. This part runs in the environment of the system.


def vivut(threads: int) -> Voice:
    from vivut import ViVut

    tts = ViVut("mai-anh", threads=threads)
    return Voice(tts.sample_rate, lambda text: tts.speak(text).samples, tts.stream)


def sanotts(voice: str) -> Voice:
    from sanotts import Synthesizer

    tts = Synthesizer(voice)
    return Voice(tts.sample_rate, lambda text: tts.synthesize(text).audio, tts.synthesize_stream)


def piper(threads: int) -> Voice:
    import numpy as np
    from huggingface_hub import hf_hub_download
    from piper_tts import PiperVoice

    name = "vi/vi_VN/vais1000/medium/vi_VN-vais1000-medium.onnx"
    config, model = (hf_hub_download("rhasspy/piper-voices", file) for file in (f"{name}.json", name))
    voice = PiperVoice.load(model, config)

    def whole(text: str) -> Any:
        return np.concatenate([part.audio_float_array for part in voice.synthesize(text)])

    return Voice(voice.config.sample_rate, whole)


def turbo(threads: int) -> Voice:
    from vieneu import Vieneu

    tts, voice = Vieneu(device="cpu", precision="int8", threads=threads), "Mai Anh"
    return Voice(48000, lambda text: tts.infer(text, voice=voice), lambda text: tts.infer_stream(text, voice=voice))


def nano(threads: int) -> Voice:
    from vieneu import Vieneu

    tts = Vieneu(mode="v3nano", threads=threads)
    return Voice(24000, lambda text: tts.infer(text, voice="Mai Anh"))


def voca(release: str, speaker: int) -> Voice:
    import numpy as np
    import onnxruntime
    from huggingface_hub import hf_hub_download
    from tiny_voca_vi.g2p import phonemize, stress_features

    model = hf_hub_download("datmt24/pocket-voices", f"onnx/vi/tiny-voca-vi-v{release}-hnvocos-fp16.onnx")
    session = onnxruntime.InferenceSession(model, providers=["CPUExecutionProvider"])
    known = {one.name for one in session.get_inputs()}  # the older release takes less

    def whole(text: str) -> Any:
        said = phonemize(text)
        ids = {"phoneme_ids": said.phoneme_ids, "tone_ids": said.tone_ids, "syl_pos": said.syl_pos, "voice_id": speaker}
        sizes = {"speed": 1, "pitch_shift": 0, "pause": 1, "stress": stress_features(said)}
        inputs = {name: np.array([value], np.int64) for name, value in ids.items()}
        inputs |= {name: np.array([value], np.float32) for name, value in sizes.items() if name in known}
        return session.run(None, inputs)[0][0]

    return Voice(24000, whole)


def vifast(threads: int) -> Voice:
    from functools import lru_cache

    import numpy as np
    from huggingface_hub import hf_hub_download
    from vifasttts.runtime import onnx_engine

    # It opens its models again for every text, which is right for a command and would be unfair here: they stay open.
    onnx_engine._ort_session = lru_cache(None)(onnx_engine._ort_session)
    acoustic, vocoder = (
        hf_hub_download("dvchd/vifasttts-ngochuyen-small", f"onnx/{name}.onnx") for name in ("acoustic", "vocoder")
    )

    # As synthesize_onnx of the same module, without the file. Its command line also evens the loudness, and that takes
    # longer than the model does.
    def whole(text: str) -> Any:
        parts = [part for part, _ in onnx_engine.iter_synthesize_onnx(text, acoustic, vocoder_path=vocoder)]
        return onnx_engine.postprocess(np.concatenate(parts), 24000, target_db=None)

    return Voice(24000, whole)


def zerotts(threads: int) -> Voice:
    import numpy as np
    from zerotts import ZeroTTS, normalize_vi_text

    tts = ZeroTTS.from_pretrained(
        "zeroweight-ai/ZeroTTS",
        revision="18d6681518a4becaed3c125ceb3c7db59905fe86",  # main on 24 December 2026
        intra_op_num_threads=threads,
    )

    # It draws random numbers from NumPy for every frame: without a seed each run differs in sound and in length. With
    # the same one before every sentence, all rounds have the same work. Its command line normalizes the text first.
    def prepared(text: str) -> str:
        np.random.seed(0)
        return normalize_vi_text(text)

    def whole(text: str) -> Any:
        return tts.synthesize(prepared(text), voice="baotrang")[0]  # one channel: (1, samples)

    return Voice(tts.sample_rate, whole, lambda text: tts.synthesize_stream(prepared(text), voice="baotrang"))


def mms(threads: int) -> Voice:
    import torch
    from transformers import AutoTokenizer, VitsModel

    torch.set_num_threads(threads)
    name = "facebook/mms-tts-vie"
    tokenizer, model = AutoTokenizer.from_pretrained(name), VitsModel.from_pretrained(name).eval()

    def whole(text: str) -> Any:
        with torch.inference_mode():
            return model(**tokenizer(text, return_tensors="pt")).waveform[0].numpy()

    return Voice(model.config.sampling_rate, whole)


class System(NamedTuple):
    name: str
    version: str  # or the package whose version it is
    open: Callable[[int], Voice] | None = None  # None: it is no Python
    environment: str = ""  # systems with the same one share it
    packages: tuple[str, ...] = ()
    alone: tuple[str, ...] = ()  # packages without what they say that they need
    runs_on: str = "onnxruntime"  # the package that calculates
    threads: int = 0  # its own number instead of everybody's; such a system is measured only when it is asked for


GITHUB = "https://github.com"
RUN = "onnxruntime", "huggingface_hub"
SANO = "sanotts", ("sanotts[piper]==0.7.1",)  # the nano voice reads letters with the espeak-ng of Piper
PIPER = "piper", ("piper-tts==1.9.2", "huggingface_hub")
# It says that it needs PyTorch, which is for teaching the model. To speak, ONNX Runtime is enough.
VOCA = (
    "voca",
    ("numpy", *RUN),
    (f"tiny-voca-vi @ {GITHUB}/datmt/tiny-voca-vi/archive/5a9bbbcf3f1a3d95ec1f4c81804df6ff3b61fa88.zip",),
)
VIFAST = "vifasttts", (f"vifasttts @ {GITHUB}/dvchd/ViFastTts/archive/refs/tags/v0.3.5.zip", *RUN)
# It says that every version of tokenizers since 0.20 will do, but 1.0 of 15 December 2026 has no `encode` any more.
VIENEU = "vieneu", ("vieneu==3.9.0", "tokenizers<1")
ZERO = "zerotts", ("zerotts==0.1.5", "tokenizers<1")  # tokenizers: as for VieNeu
MMS = "mms", ("torch==2.8.0", "transformers==4.57.6", "--torch-backend=cpu")
SYSTEMS = {
    "vivut": System("ViVút, Python", "vivut", vivut, "vivut", (str(ROOT),)),
    "vivut-js": System("ViVút, JavaScript", ""),
    "sanotts-nano": System("sanoTTS vi-nano", "sanotts", lambda threads: sanotts("vi-nano"), *SANO, runs_on="numpy"),
    "sanotts": System("sanoTTS vi", "sanotts", lambda threads: sanotts("vi"), *SANO, runs_on="numpy"),
    "piper": System("Piper vais1000 medium", "piper-tts", piper, *PIPER),
    "tiny-voca-vi": System("tiny-voca-vi", "0.2.4", lambda threads: voca("0.2.4", 1), *VOCA),
    "tiny-voca-vi-0.2.1": System("tiny-voca-vi", "0.2.1", lambda threads: voca("0.2.1", 0), *VOCA),
    "vifasttts": System("ViFastTts", "0.3.5", vifast, *VIFAST),
    "vieneu-turbo": System("VieNeu-TTS v3 Turbo int8", "vieneu", turbo, *VIENEU),
    "vieneu-nano": System("VieNeu-TTS v3 Nano", "vieneu", nano, *VIENEU),
    "zerotts": System("ZeroTTS", "zerotts", zerotts, *ZERO),
    "zerotts-4": System("ZeroTTS, 4 threads", "zerotts", zerotts, *ZERO, threads=4),  # its default; its makers show 8
    "mms": System("Meta MMS-TTS", "transformers", mms, *MMS, runs_on="torch"),
}


def peak_memory() -> float:
    """Megabytes, the most so far."""
    if sys.platform == "win32":
        import ctypes
        from ctypes import wintypes

        counters, kernel = (ctypes.c_size_t * 10)(), ctypes.WinDLL("kernel32")
        kernel.GetCurrentProcess.restype = wintypes.HANDLE
        kernel.K32GetProcessMemoryInfo(
            wintypes.HANDLE(kernel.GetCurrentProcess()), ctypes.byref(counters), ctypes.sizeof(counters)
        )
        return counters[1] / 1e6
    import resource

    return resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / (1e6 if sys.platform == "darwin" else 1e3)


def work(name: str, threads: int) -> None:
    """The process of one system: a sentence in each line that comes in, its times in each line that goes out."""
    out = os.fdopen(os.dup(1), "w", encoding="utf-8")
    os.dup2(2, 1)  # nothing that a package prints may get between the answers
    system, began = SYSTEMS[name], time.perf_counter()
    assert system.open is not None
    threads = system.threads or threads
    if system.runs_on == "onnxruntime":
        import onnxruntime

        class Session(onnxruntime.InferenceSession):
            """As many threads as everybody else has, whatever the package asks for."""

            def __init__(self, model: Any, sess_options: Any = None, *args: Any, **more: Any):
                options = sess_options or onnxruntime.SessionOptions()
                options.intra_op_num_threads, options.inter_op_num_threads = threads, 1
                super().__init__(model, options, *args, **more)

        onnxruntime.InferenceSession = Session
    voice = system.open(threads)
    for _ in range(2):
        voice.whole(WARM_UP)
    runtime = {"onnxruntime": "ONNX Runtime", "numpy": "NumPy", "torch": "PyTorch"}[system.runs_on]
    ready = {
        "version": system.version if system.version[0].isdigit() else version(system.version),
        "runtime": f"{runtime} {version(system.runs_on).split('+')[0]}",
        "streams": voice.stream is not None,
        "ready_s": round(time.perf_counter() - began, 2),
    }
    print(json.dumps(ready), file=out, flush=True)
    for line in sys.stdin:
        text, first = json.loads(line), None
        if voice.stream:
            start = time.perf_counter()
            pieces = iter(voice.stream(text))
            next(pieces)
            first = time.perf_counter() - start
            getattr(pieces, "close", lambda: None)()
        start = time.perf_counter()
        samples = len(voice.whole(text))
        whole = time.perf_counter() - start
        answer = {"first": first or whole, "whole": whole, "speech": samples / voice.rate, "memory_mb": peak_memory()}
        print(json.dumps(answer), file=out, flush=True)


# The process that asks. It needs nothing but Python and uv.


def run(command: list[str], what: str) -> None:
    done = subprocess.run(command, capture_output=True, text=True, encoding="utf-8", errors="replace", timeout=900)
    if done.returncode:
        raise RuntimeError(f"{what}: {(done.stderr or done.stdout).strip()[-400:]}")


def install(system: System, folder: Path, onnxruntime: str) -> str:
    """The Python of the environment of a system. It is made if it is not there, or was made for something else."""
    place, wanted = folder / system.environment, "\n".join((*system.packages, *system.alone))
    python, done = place / ("Scripts/python.exe" if sys.platform == "win32" else "bin/python"), place / "complete"
    if done.exists() and done.read_text(encoding="utf-8") == wanted and str(ROOT) not in system.packages:
        return str(python)  # this repository is always installed again: it changes
    uv = shutil.which("uv")
    if not uv:
        raise SystemExit("This needs uv, which makes the environments: https://docs.astral.sh/uv/")
    run([uv, "venv", "--quiet", "--clear", "--python", "3.12", str(place)], "no environment")
    add, packages = [uv, "pip", "install", "--quiet", "--python", str(python)], list(system.packages)
    if not any("@" in one or one == str(ROOT) for one in packages):
        packages += ["--only-binary", ":all:"]  # nobody compiles for half an hour where a part of it is not to be had
    same = [f"onnxruntime=={onnxruntime}"] if system.runs_on == "onnxruntime" and onnxruntime else []
    try:
        run([*add, *packages, *same], "not installed")  # the same ONNX Runtime for all, if that is possible
    except RuntimeError:
        if not same:
            raise
        run([*add, *packages], "not installed")
    if system.alone:
        run([*add, "--no-deps", *system.alone], "not installed")
    done.write_text(wanted, encoding="utf-8")
    return str(python)


class Worker:
    """A system in its own process, seen from here."""

    def __init__(self, name: str, command: list[str], threads: int, log: Path):
        limits = {f"{library}_NUM_THREADS": str(threads) for library in ("OMP", "OPENBLAS", "MKL")}
        limits |= {
            "VECLIB_MAXIMUM_THREADS": str(threads),
            "TOKENIZERS_PARALLELISM": "false",
            "CUDA_VISIBLE_DEVICES": "-1",
            "PYTHONUTF8": "1",
            "PYTHONSAFEPATH": "1",  # the files beside this one are no modules for a package
        }
        self.name, self.log, self._lines = name, log, queue.Queue[str]()
        self._process = subprocess.Popen(
            command,
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=log.open("w", encoding="utf-8"),
            text=True,
            encoding="utf-8",
            env={**os.environ, **limits},
        )
        threading.Thread(target=self._read, daemon=True).start()

    def _read(self) -> None:
        assert self._process.stdout is not None
        for line in self._process.stdout:
            self._lines.put(line)
        self._lines.put("")

    def answer(self, seconds: float) -> dict[str, Any]:
        try:
            line = self._lines.get(timeout=seconds)
        except queue.Empty:
            raise RuntimeError(f"no answer within {seconds:.0f} s") from None
        if not line:
            written = self.log.read_text(encoding="utf-8", errors="replace").split("\n")
            last = next((one.strip() for one in reversed(written) if one.strip()), "without a word")
            raise RuntimeError(f"it ended: {last[:300]}")
        return json.loads(line)

    def ask(self, text: str) -> dict[str, Any]:
        assert self._process.stdin is not None
        self._process.stdin.write(json.dumps(text) + "\n")
        self._process.stdin.flush()
        return self.answer(300)

    def end(self) -> None:
        self._process.kill()
        self._process.wait()


def tell_if_busy(share: float) -> None:
    """The numbers are too low if the computer had other things to do. `ps` knows which, where there is one."""
    if share <= CALM:
        return
    try:
        command, environment = ["ps", "-Ao", "pcpu,comm"], {**os.environ, "LC_ALL": "C"}
        lines = subprocess.run(command, capture_output=True, text=True, env=environment).stdout.splitlines()[1:]
    except OSError:
        lines = []
    found = [(float(line.split(None, 1)[0]), line.split(None, 1)[1]) for line in lines if len(line.split()) > 1]
    names = [f"{name.rsplit('/', 1)[-1].strip()} {percent:.0f}%" for percent, name in sorted(found, reverse=True)[:5]]
    print(f"  The computer is {share:.0%} busy{' with ' if names else ''}{', '.join(names)}", flush=True)


def measure(
    names: list[str], given: dict[str, str], folder: Path, threads: int, rounds: int, calm: float
) -> dict[str, Any]:
    from python import cpu_name, load  # the neighbour of this file

    out: dict[str, Any] = {
        "date": datetime.date.today().isoformat(),
        "cpu": cpu_name(),
        "cores": os.cpu_count(),
        "system": platform.platform(),
        "threads": threads,
        "sentences": len(SENTENCES),
        "rounds": rounds,
        "systems": [],
        "missing": [],
    }
    if "GITHUB_RUN_ID" in os.environ:
        out["run"] = "{GITHUB_SERVER_URL}/{GITHUB_REPOSITORY}/actions/runs/{GITHUB_RUN_ID}".format(**os.environ)
        out["machine"] = os.environ.get("MACHINE", os.environ.get("RUNNER_OS", ""))
        out["commit"] = os.environ.get("GITHUB_SHA", "")[:10]
    folder.mkdir(parents=True, exist_ok=True)
    workers: dict[str, Worker] = {}
    ready: dict[str, dict[str, Any]] = {}
    onnxruntime = ""

    def lost(name: str, reason: object) -> None:
        print(f"  {SYSTEMS[name].name}: {reason}", flush=True)
        out["missing"].append({"id": name, "name": SYSTEMS[name].name, "reason": str(reason)})
        if name in workers:
            workers.pop(name).end()

    for name in names:
        system = SYSTEMS[name]
        try:
            if system.open:
                python = given.get(name) or install(system, folder, onnxruntime)
                command = [python, str(Path(__file__).resolve()), "--work", name, "--threads", str(threads)]
            elif node := shutil.which("node"):
                command = [node, str(HERE / "systems.mjs")]
            else:
                raise RuntimeError("there is no Node here")
            workers[name] = Worker(name, command, threads, folder / f"{name}.log")
            ready[name] = workers[name].answer(1800)
            if name == "vivut":
                onnxruntime = ready[name]["runtime"].split()[-1]
            print(f"  {system.name} {ready[name]['version']} is ready", flush=True)
        except (RuntimeError, OSError, subprocess.TimeoutExpired) as error:
            lost(name, error)

    end = time.monotonic() + calm
    while (busy := load()) > CALM and time.monotonic() < end:
        time.sleep(3)
    out["load_before"] = round(busy, 3)
    tell_if_busy(busy)
    times: dict[str, list[list[dict[str, Any]]]] = {name: [[] for _ in SENTENCES] for name in workers}
    for _ in range(rounds):
        for i, text in enumerate(SENTENCES):
            for name in list(workers):
                try:
                    times[name][i].append(workers[name].ask(text))
                except (RuntimeError, OSError) as error:
                    lost(name, error)
                if SYSTEMS[name].threads:
                    time.sleep(1)  # its threads spin on for a moment and would slow down the next one
    out["load_after"] = round(load(), 3)
    tell_if_busy(out["load_after"])
    for name, worker in workers.items():
        share = statistics.median(min(one["whole"] / one["speech"] for one in runs) for runs in times[name])
        first = statistics.median(min(one["first"] for one in runs) for runs in times[name])
        out["systems"].append(
            {
                "id": name,
                "name": SYSTEMS[name].name,
                **ready[name],
                "times_real_time": round(1 / share, 1),
                "rtf": round(share, 4),
                "first_sound_ms": round(1000 * first, 1),
                "memory_mb": round(times[name][-1][-1]["memory_mb"]),
            }
        )
        worker.end()
    out["systems"].sort(key=lambda one: -one["times_real_time"])
    return out


def table(numbers: dict[str, Any]) -> str:
    """The numbers as Markdown."""
    rows = [
        "| System | Version | Runs on | Faster than real time | First sound | Memory |",
        "|---|---|---|---:|---:|---:|",
    ]
    for one in numbers["systems"]:
        times, first = one["times_real_time"], one["first_sound_ms"]
        cells = (
            *(one["name"], one["version"], one["runtime"], f"{times:.{0 if times >= 10 else 1}f} x"),
            f"{first:,.{0 if first >= 100 else 1}f} ms{'' if one['streams'] else ' *'}",
            f"{one['memory_mb']} MB",
        )
        rows.append(f"| {' | '.join(cells)} |")
    own = " unless the name says otherwise" if any(SYSTEMS[one["id"]].threads for one in numbers["systems"]) else ""
    notes = [
        f"{numbers['cpu']}, {numbers['cores']} logical cores, {numbers['system']}, {numbers['date']}. "
        f"{numbers['threads']} thread(s){own}, {numbers['sentences']} sentences in turns, "
        f"the best of {numbers['rounds']} runs of each, then the middle. "
        f"The computer was {numbers['load_before']:.0%} busy before and {numbers['load_after']:.0%} after."
    ]
    if not all(one["streams"] for one in numbers["systems"]):
        notes.append("\\* cannot stream inside of a sentence: the time for all of it.")
    notes += [f"Not measured: {one['name']} ({one['reason'].splitlines()[-1][:200]})" for one in numbers["missing"]]
    return "\n".join(rows) + "\n\n" + "\n\n".join(notes) + "\n"


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument(
        "--only",
        nargs="+",
        choices=SYSTEMS,
        default=[name for name, system in SYSTEMS.items() if not system.threads],
        metavar="SYSTEM",
        help=f"some of: {', '.join(SYSTEMS)}",
    )
    parser.add_argument("--threads", type=int, default=1)
    parser.add_argument("--rounds", type=int, default=3)
    parser.add_argument(
        "--calm", type=float, default=0, metavar="SECONDS", help="wait so long at most for a computer that is not busy"
    )
    parser.add_argument(
        "--environments",
        type=Path,
        default=Path(tempfile.gettempdir()) / "vivut-systems",
        metavar="FOLDER",
        help="where the systems are installed (default: %(default)s)",
    )
    parser.add_argument(
        "--use",
        action="append",
        default=[],
        metavar="SYSTEM=PYTHON",
        help="take an environment that is there already instead of installing",
    )
    parser.add_argument("--markdown", type=Path, metavar="FILE", help="write the table into a file as well")
    parser.add_argument("--json", type=Path, metavar="FILE", help="write the numbers into a file as well")
    parser.add_argument("--work", choices=SYSTEMS, help=argparse.SUPPRESS)
    args = parser.parse_args()
    if args.work:
        return work(args.work, args.threads)
    sys.stdout.reconfigure(encoding="utf-8")  # type: ignore[union-attr]
    sys.path.insert(0, str(HERE))
    given = {name: str(Path(python).absolute()) for name, python in (one.split("=", 1) for one in args.use)}
    numbers = measure(args.only, given, args.environments, args.threads, args.rounds, args.calm)
    text = table(numbers)
    print(f"\n{text}\n{MARK}{json.dumps(numbers, ensure_ascii=False)}")
    if args.markdown:
        args.markdown.write_text(text, encoding="utf-8")
    if args.json:
        args.json.write_text(json.dumps(numbers, ensure_ascii=False, indent=1) + "\n", encoding="utf-8")
    if any(one["id"].startswith("vivut") for one in numbers["missing"]):
        sys.exit("ViVút itself could not be measured.")


if __name__ == "__main__":
    main()
