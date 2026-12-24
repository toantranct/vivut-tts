"""One voice for many threads, tasks and processes."""
from __future__ import annotations

import asyncio
import multiprocessing
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import pytest
from around import memory_and_handles, our_threads, run_python, soon

from vivut import ViVut

TEXTS = [
    "Xin chào!", "Giá vé là 25.000 đồng, mở cửa từ 7h30 ngày 25/12.", "Bạn có hiểu không? [cười] Mình thì chưa.",
    "ChatGPT do OpenAI làm ra, còn mình thì nói tiếng Việt.", "Mả mã mạ, bún bò Huế, phở Hà Nội.",
]


def jobs(tts, count):
    voices, speeds = tts.voices, (1.0, 0.9, 1.3)
    return [(TEXTS[i % len(TEXTS)] + f" Số {i}.", {"voice": voices[i % 4], "speed": speeds[i % 3], "pitch": i % 2}) for i in range(count)]


def same(sound, expected, text):
    """Bit for bit for a text that is there. While it is still coming, its pace decides how it is cut into chunks, and
    the model rounds a little differently in chunks of another size: by less than anybody can hear."""
    assert len(sound) == len(expected)
    if isinstance(text, str):
        np.testing.assert_array_equal(sound, expected)
    else:
        np.testing.assert_allclose(sound, expected, atol=0.01)


def say(tts, job):
    """Whole, in chunks, or from a stream of words, as it comes."""
    text, how = job
    if isinstance(text, str) and len(text) % 2:
        return tts.speak(text, **how).samples
    return np.concatenate(list(tts.stream(text, **how)))


def test_16_threads_give_the_sound_of_one(tts):
    work = jobs(tts, 64)
    work += [(text.split(" "), how) for text, how in work[:32]]
    work = [([f"{w} " for w in text] if isinstance(text, list) else text, how) for text, how in work]
    alone = [say(tts, job) for job in work]
    start = threading.Barrier(16)

    def run(k):
        start.wait()
        return [say(tts, job) for job in work[k::16]]

    with ThreadPoolExecutor(16) as pool:
        together = list(pool.map(run, range(16)))
    for k, sounds in enumerate(together):
        for sound, expected, (text, _) in zip(sounds, alone[k::16], work[k::16]):
            same(sound, expected, text)
    assert soon(lambda: not our_threads())


def test_64_tasks_give_the_sound_of_one(tts):
    work = [(text if i % 2 else [text], how) for i, (text, how) in enumerate(jobs(tts, 64))]

    async def one(text, how):
        async def words():
            for i in range(0, len(text[0]), 7):
                yield text[0][i : i + 7]
                await asyncio.sleep(0)

        return np.concatenate([c async for c in tts.astream(text if isinstance(text, str) else words(), **how)])

    async def main():
        alone = [await one(*job) for job in work]
        together = await asyncio.gather(*(one(*job) for job in work))
        for sound, expected, (text, _) in zip(together, alone, work):
            same(sound, expected, text)

    asyncio.run(main())
    assert soon(lambda: not our_threads())


def test_several_voices_can_be_made_at_the_same_time():
    with ThreadPoolExecutor(8) as pool:
        made = list(pool.map(lambda _: ViVut().speak("Chào bạn").samples, range(8)))
    assert all(np.array_equal(sound, made[0]) for sound in made)


def _in_a_child(tts, queue):
    queue.put(tts.speak("Chào bạn, mình ở một tiến trình khác.").samples)


@pytest.mark.parametrize("way", ["spawn", "fork", "forkserver"])
def test_other_processes(way):
    """As web servers use them: a voice that was made before the fork, and one that travels to a new process."""
    if way not in multiprocessing.get_all_start_methods():
        pytest.skip(f"this system has no {way}")
    tts, context = ViVut(threads=2), multiprocessing.get_context(way)
    expected, queue = tts.speak("Chào bạn, mình ở một tiến trình khác.").samples, context.Queue()
    children = [context.Process(target=_in_a_child, args=(tts, queue)) for _ in range(2)]
    for child in children:
        child.start()
    try:
        for _ in children:
            np.testing.assert_array_equal(queue.get(timeout=60), expected)
    finally:
        for child in children:
            child.join(10)
            child.kill()
    np.testing.assert_array_equal(tts.speak("Chào bạn, mình ở một tiến trình khác.").samples, expected)


def _endure(tts, count, warm, growth_allowed):
    """Memory, handles and threads after ``warm`` requests and at the end; the time of the first and last thousandth."""
    def request(i):
        text, how = f"{TEXTS[i % 5]} Lần {i}, số {i * 7919 % 100_000}.", {"voice": tts.voices[i % 4], "speed": 1 + i % 3 / 4}
        kind = i % 5
        if kind == 0:
            tts.speak(text, **how)
        elif kind == 1:
            tts.speak(text, **how).to_bytes("wav")
        elif kind == 2:
            for _ in tts.stream(iter(text.split(" ")), **how):
                pass
        elif kind == 3:  # left after the first chunk
            next(tts.stream(iter(text.split(" ")), **how))
        else:
            try:
                tts.speak(text, voice="nobody")
            except ValueError:
                pass

    times = []
    for i in range(count):
        start = time.process_time()
        request(i)
        times.append(time.process_time() - start)
        if i % 1000 == 999:
            print(f"{i + 1} requests: {memory_and_handles()}, {sum(times[-1000:]):.1f} s for the last 1000", flush=True)
        if i == warm:
            assert soon(lambda: not our_threads())
            before = memory_and_handles()
    assert soon(lambda: not our_threads())
    after, part = memory_and_handles(), max(count // 10, 50)
    assert after[0] - before[0] < growth_allowed, f"memory: {before[0]:.1f} -> {after[0]:.1f} MB"
    assert after[1] <= before[1] + 3, f"handles: {before[1]} -> {after[1]}"
    slower = 1.5 if part > 500 else 4  # what else the computer does decides about a few requests
    assert sum(times[-part:]) < slower * sum(times[warm : warm + part]) + 0.1
    return before, after


def test_requests_leave_nothing_behind():
    """In a process of its own, where no other test takes or gives back memory."""
    memory_and_handles()  # skips the test here if this system does not tell
    done = run_python(f"""
import sys
sys.path.insert(0, {str(Path(__file__).parent)!r})
from test_many_at_once import _endure
from vivut import ViVut
_endure(ViVut(), 400, 200, 5)
""")
    assert done.returncode == 0, done.stderr[-2000:]


@pytest.mark.long
def test_10000_requests_leave_nothing_behind(tts):
    print(_endure(tts, 10_000, 500, 5))


# What must not happen to the program around it

QUIET = r"""
import locale, os, signal, socket, sys, threading, time, warnings

def refuse(*args, **kwargs):
    raise AssertionError("the network was used")

def watch(event, args):
    if event == "open" and not isinstance(args[0], int) and args[1] and any(c in str(args[1]) for c in "wax+") and not str(args[0]).endswith(".pyc") and "__pycache__" not in str(args[0]):
        written.append(args[0])
    if event in ("socket.connect", "socket.getaddrinfo", "subprocess.Popen", "os.system") and 'c "ver"' not in str(args):
        written.append(event)  # "ver": Python 3.10 asks Windows for its version like this when ONNX Runtime wants to know

written = []
socket.socket.connect = socket.create_connection = socket.getaddrinfo = refuse
signals = {s: signal.getsignal(s) for s in signal.valid_signals()}
import numpy  # which has filters for warnings of its own
before = (dict(os.environ), locale.setlocale(locale.LC_ALL), list(warnings.filters), os.getcwd(), sys.getswitchinterval(), sys.getrecursionlimit())
errors = numpy.geterr()
sys.addaudithook(watch)
from vivut import ViVut, normalize
import logging
tts = ViVut()
audio = tts.speak("Chào bạn, hôm nay trời đẹp quá. Khu Đ, 😊 中文. [cười]")
for chunk in tts.stream(w + " " for w in "Giá vé là 25.000 đồng nhé bạn.".split()): pass
tts.speak("😊"); normalize("Khu Đ")
assert (dict(os.environ), locale.setlocale(locale.LC_ALL), list(warnings.filters), os.getcwd(), sys.getswitchinterval(), sys.getrecursionlimit()) == before
assert {s: signal.getsignal(s) for s in signal.valid_signals()} == signals and numpy.geterr() == errors
assert not logging.getLogger().handlers and not logging.getLogger("vivut").handlers
assert not written, written
time.sleep(0.3)
assert threading.active_count() == 1, threading.enumerate()
used = time.process_time(); time.sleep(1.5); used = time.process_time() - used
assert used < 0.1, f"{used} s of work while nobody speaks"
"""


def test_a_program_is_left_as_it_was():
    """No network, no files, no other settings, no words on the console, no work after the last word."""
    done = run_python(QUIET, "-W", "error")
    assert (done.returncode, done.stdout, done.stderr) == (0, "", "")


def test_the_import_is_light():
    """What is large is loaded when a voice is made."""
    code = "import sys, vivut; from vivut import ViVut, Audio, normalize; print([m for m in ('numpy', 'onnxruntime', 'sea_g2p', 'asyncio', 'soundfile') if m in sys.modules])"
    assert run_python(code).stdout.strip() == "[]"
