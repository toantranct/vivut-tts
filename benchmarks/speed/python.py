"""How fast the Python package is here: python benchmarks/speed/python.py [--edition pro] [--json FILE]

start    a program that has just begun: import, ready to speak, first sound. Each number is the best and the
         middle of several fresh processes. Then, in a program that runs already, the first sound of texts that
         have 5, 15 and 40 words.
work     processor time for one second of speech, with the text part: whole texts, texts in chunks, and the
         answer of a language model that writes 60 pieces of text per second (its time is simulated).
memory   of the whole process, and how much more it is after all of this.

The numbers mean something only on a computer that has nothing else to do, so its load is written next to them.
"""
from __future__ import annotations

import argparse
import datetime
import itertools
import json
import os
import platform
import queue
import statistics
import subprocess
import sys
import time
from importlib.metadata import version

START = """
import time; a = time.perf_counter()
from vivut import ViVut
b = time.perf_counter(); tts = ViVut(%s); c = time.perf_counter()
chunks = tts.stream("Xin chào các bạn, hôm nay trời đẹp quá!"); next(chunks); d = time.perf_counter()
chunks.close()
e = time.perf_counter(); next(tts.stream(iter("Vâng ạ, mình nghe đây, bạn cần gì thế nhỉ?".split(" ")))); f = time.perf_counter()
print(b - a, c - b, d - c, f - e)
"""
SENTENCES = """Xin chào!
Hôm nay bạn thế nào?
Giá vé là 25.000 đồng, mở cửa từ 7h30 ngày 25/12.
Khi trời vừa hửng sáng, những người dân trong làng đã thức dậy, chuẩn bị đồ ăn cho gia đình rồi cùng nhau ra đồng gặt lúa.
Mình nghĩ là bạn nên nghỉ ngơi một chút, rồi hãy làm tiếp.
Công ty của anh ấy có hơn 1.200 nhân viên ở TP.HCM và Hà Nội.
Bạn có thể nhắc lại giúp mình được không?
ChatGPT do OpenAI làm ra, còn mình thì chạy ngay trên máy của bạn.
Tháng trước, doanh thu tăng 12,5% so với cùng kỳ năm ngoái.
Trời mưa to quá nên đường phố ngập hết cả, xe cộ không đi được.""".split("\n")
LENGTHS = {
    5: "Hôm nay trời đẹp quá!",
    15: "Mình nghĩ là bạn nên nghỉ ngơi một chút, rồi hãy làm tiếp việc này.",
    40: "Khi trời vừa hửng sáng, những người dân trong làng đã thức dậy, chuẩn bị đồ ăn cho gia đình rồi cùng nhau ra đồng gặt lúa, vì năm "
        "nay thời tiết thuận lợi nên ai cũng mong có một vụ mùa bội thu.",
}


class Answer:
    """What LiveSpeech.follow reads: pieces of a text that come at the pace of a language model, and a listener who
    hears every chunk to its end. Nobody has to wait: the clock stands still while the voice works."""

    def __init__(self, text: str, per_second: float = 60, size: int = 4):
        self.pieces = [(i / size / per_second, text[i : i + size]) for i in range(0, len(text), size)]
        self.pieces.append((self.pieces[-1][0], None))
        self.at, self.now, self.end = 0, 0.0, 0.0

    def empty(self) -> bool:
        return self.at >= len(self.pieces) or self.pieces[self.at][0] > self.now

    def get(self, timeout: float | None = None) -> str | None:
        due, text = self.pieces[self.at]
        if due > self.now:
            if timeout is not None and due > self.now + timeout:
                self.now += timeout + 1e-6
                raise queue.Empty
            self.now = due
        self.at += 1
        return text

    def speak(self, live) -> int:
        def played() -> int:
            return live.made - int(max(self.end - self.now, 0) * 24000)

        for chunk in live.follow(self, played, lambda: self.now):
            self.end = max(self.end, self.now) + len(chunk) / 24000
        return live.made


def cpu_name() -> str:
    if sys.platform == "win32":
        import winreg

        with winreg.OpenKey(winreg.HKEY_LOCAL_MACHINE, r"HARDWARE\DESCRIPTION\System\CentralProcessor\0") as key:
            return winreg.QueryValueEx(key, "ProcessorNameString")[0].strip()
    if sys.platform == "darwin":
        return subprocess.run(["sysctl", "-n", "machdep.cpu.brand_string"], capture_output=True, text=True).stdout.strip()
    with open("/proc/cpuinfo", encoding="utf-8") as f:
        about = f.read()
    try:  # on ARM only lscpu knows the name
        about += subprocess.run(["lscpu"], capture_output=True, text=True, env={**os.environ, "LC_ALL": "C"}).stdout
    except OSError:
        pass
    names = (line.split(":")[1].strip() for line in about.splitlines() if line.lower().startswith("model name"))
    return next(names, platform.machine())


def load() -> float:
    """How busy the computer is during a second, from 0 to 1."""
    if sys.platform == "darwin":
        lines = subprocess.run(["top", "-l", "2", "-n", "0", "-s", "1"], capture_output=True, text=True).stdout.splitlines()
        idle = [line for line in lines if line.startswith("CPU usage")][-1].split(",")[-1]  # " 84.61% idle"
        return 1 - float(idle.split("%")[0]) / 100
    if sys.platform != "win32":
        def ticks() -> list[int]:
            with open("/proc/stat", encoding="ascii") as f:
                return [int(x) for x in f.readline().split()[1:9]]  # user, nice, system, idle, waiting for a disk, ...

        before = ticks()
        time.sleep(1)
        spent = [b - a for a, b in zip(before, ticks())]
        return 1 - (spent[3] + spent[4]) / max(sum(spent), 1)
    import ctypes

    def times() -> list[int]:
        found = [ctypes.c_ulonglong() for _ in range(3)]
        ctypes.WinDLL("kernel32").GetSystemTimes(*map(ctypes.byref, found))
        return [t.value for t in found]

    before = times()
    time.sleep(1)
    idle, kernel, user = (b - a for a, b in zip(before, times()))
    return 1 - idle / (kernel + user)


def memory() -> float:
    """Megabytes that belong to this process alone."""
    if sys.platform == "win32":
        import ctypes
        from ctypes import wintypes

        counters, kernel = (ctypes.c_size_t * 10)(), ctypes.WinDLL("kernel32")
        kernel.GetCurrentProcess.restype = wintypes.HANDLE
        kernel.K32GetProcessMemoryInfo(wintypes.HANDLE(kernel.GetCurrentProcess()), ctypes.byref(counters), ctypes.sizeof(counters))
        return counters[8] / 1e6
    import resource

    return resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / (1e6 if sys.platform == "darwin" else 1e3)


def best_work(speak, seconds: float) -> dict[str, float]:
    """The least time of several rounds, for one second of speech."""
    wall, work, end = [], [], time.monotonic() + seconds
    while len(wall) < 3 or time.monotonic() < end:
        a, b = time.perf_counter(), time.process_time()
        speech = speak() / 24000
        wall.append((time.perf_counter() - a) / speech)
        work.append((time.process_time() - b) / speech)
    return {"wall_ms": 1000 * min(wall), "work_ms": 1000 * min(work)}


def first_sound(tts, text: str) -> float:
    """Milliseconds, the text part included: how a sentence is read is remembered, so that is forgotten before."""
    from vivut.engine import live, live_reader

    for remembered in (live._split, live._tokens, live._with_pauses, live_reader._sentences_of, live_reader._read):
        remembered.cache_clear()
    a = time.perf_counter()
    chunks = tts.stream(text)
    next(chunks)
    b = time.perf_counter()
    chunks.close()
    return 1000 * (b - a)


def measure(threads: int, starts: int, seconds: float, edition: str = "light", model: str | None = None) -> dict:
    from vivut import ViVut, __version__
    from vivut.text.bilingual import phonemize_words, split_mixed
    from vivut.text.split import split_vi_text

    options = {"threads": threads, **({"model": model} if model else {"edition": edition})}

    out: dict = {
        "date": datetime.date.today().isoformat(), "cpu": cpu_name(), "cores": os.cpu_count(), "system": platform.platform(),
        "python": platform.python_version(), "vivut": __version__, **{name: version(name) for name in ("onnxruntime", "numpy", "sea-g2p")},
        "threads": threads, "edition": "", "load_before": load(),
    }
    start = START % ", ".join(f"{k}={v!r}" for k, v in options.items())
    runs = [subprocess.run([sys.executable, "-c", start], capture_output=True, text=True, check=True).stdout.split()
            for _ in range(starts + 1)][1:]  # the first one reads the files from the disk
    for name, values in zip(("import", "ready", "first_sound", "first_sound_of_an_answer"), zip(*runs)):
        numbers = [1000 * float(v) for v in values]
        out[name] = {"best_ms": min(numbers), "median_ms": statistics.median(numbers)}

    before = memory()
    tts = ViVut(**options)
    out["memory_mb"], out["edition"] = memory() - before, tts.edition
    speech = sum(len(tts.speak(s).samples) for s in SENTENCES)
    out["seconds_of_speech"] = speech / 24000
    waits = {n: sorted(first_sound(tts, text) for _ in range(40)) for n, text in LENGTHS.items()}
    out["first_sound_by_words"] = {n: {"best_ms": w[0], "median_ms": statistics.median(w)} for n, w in waits.items()}
    out["whole"] = best_work(lambda: sum(len(tts.speak(s).samples) for s in SENTENCES), seconds)
    out["chunks"] = best_work(lambda: sum(len(c) for s in SENTENCES for c in tts.stream(s)), seconds)
    turn = itertools.count(1)

    def answer() -> int:  # a new one every time: how a sentence is read is remembered, so the same one again is too easy
        n = next(turn)
        return Answer(" ".join(f"Lượt {n}: {s}" for s in SENTENCES)).speak(tts.live())

    out["answer"] = best_work(answer, seconds)

    def text_only() -> int:
        for s in SENTENCES:
            if tts.edition == "pro":
                for sentence in split_mixed(s):
                    phonemize_words(sentence, normalized=True)
            else:
                list(split_vi_text(s, tts._engine.vocab_path))
        return speech

    out["text"] = best_work(text_only, seconds / 4)
    out["memory_after_mb"], out["load_after"] = memory() - before, load()
    return out


def show(m: dict) -> None:
    print(f"{m['cpu']}, {m['cores']} logical cores, {m['system']}\n"
          f"Python {m['python']}, vivut {m['vivut']}, {m['edition']} edition, onnxruntime {m['onnxruntime']}, {m['threads']} thread(s), {m['date']}, "
          f"computer {m['load_before']:.0%} busy before and {m['load_after']:.0%} after\n")
    print(f"{'start':34}{'best':>9}{'middle':>9}")
    for name, key in (("import", "import"), ("ready to speak", "ready"), ("first sound of a text", "first_sound"),
                      ("first sound of an answer", "first_sound_of_an_answer")):
        print(f"  {name:32}{m[key]['best_ms']:6.1f} ms{m[key]['median_ms']:6.1f} ms")
    for n, wait in m["first_sound_by_words"].items():
        print(f"  {f'first sound, {n} words, running':32}{wait['best_ms']:6.1f} ms{wait['median_ms']:6.1f} ms")
    print(f"\n{'for one second of speech':34}{'work':>9}{'time':>9}{'faster than speech':>21}")
    for name, key in (("whole texts", "whole"), ("in chunks", "chunks"), ("answer of a language model", "answer"), ("the text part alone", "text")):
        print(f"  {name:32}{m[key]['work_ms']:6.2f} ms{m[key]['wall_ms']:6.2f} ms{1000 / m[key]['wall_ms']:18.0f} x")
    print(f"\nmemory: {m['memory_mb']:.0f} MB for the voice, {m['memory_after_mb']:.0f} MB after all of this")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--edition", default="light", choices=["light", "pro"])
    parser.add_argument("--model", metavar="FOLDER", help="a model that is somewhere else")
    parser.add_argument("--threads", type=int, default=1)
    parser.add_argument("--starts", type=int, default=10, help="fresh processes (default: 10)")
    parser.add_argument("--seconds", type=float, default=4, help="for each kind of work (default: 4)")
    parser.add_argument("--json", metavar="FILE", help="write the numbers into a file as well")
    args = parser.parse_args()
    numbers = measure(args.threads, args.starts, args.seconds, args.edition, args.model)
    show(numbers)
    if args.json:
        with open(args.json, "w", encoding="utf-8") as f:
            json.dump(numbers, f, indent=1)


if __name__ == "__main__":
    main()
