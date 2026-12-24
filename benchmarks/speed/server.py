"""How fast the server is here: python benchmarks/speed/server.py [--seconds S] [--json FILE]

first byte   from the first letter of a request to the first byte of sound, the middle and the 95th of 100 requests.
             Each client keeps its connection and asks again as soon as it has everything.
requests     how many are answered in a second, and how much speech that is.
words        a WebSocket: from the first letters of an answer that a language model writes with 60 pieces of four letters
             per second to the first sound; and from the last word of a short sentence that is there at once.
memory       of the server process, and its work while nobody asks.

It starts a `vivut serve` of its own on a free port. The numbers mean something only on a computer that has nothing
else to do, so its load is written next to them. The clients run on the same computer and take a part of it.
"""
from __future__ import annotations

import argparse
import datetime
import http.client
import json
import os
import platform
import socket
import statistics
import subprocess
import sys
import threading
import time

from python import cpu_name, load

TEXT = ("Xin chào quý khách. Đơn hàng số 1234 của quý khách sẽ được giao vào 9 giờ sáng mai, quý khách vui lòng để ý "
        "điện thoại nhé!")
ANSWER = "Chào bạn. Hôm nay Hà Nội có nắng, nhiệt độ khoảng 25 độ, buổi chiều có thể mưa nhỏ. Bạn nhớ mang theo ô nhé!"
FORMATS, CLIENTS = ("pcm", "mp3", "opus"), (1, 4, 16)


def free_port() -> int:
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


def middle(values: list[float]) -> dict[str, float]:
    ordered = sorted(values)
    return {"middle": round(statistics.median(ordered) * 1000, 1), "of_100_95": round(ordered[int(0.95 * len(ordered))] * 1000, 1)}


def ask_for(port: int, kind: str, clients: int, seconds: float) -> dict[str, object]:
    """Many clients for some seconds."""
    body = json.dumps({"model": "vivut-1.0", "voice": "mai-anh", "input": TEXT, "response_format": kind}).encode()
    first, whole, lock = [], [], threading.Lock()
    end = time.perf_counter() + seconds

    def client() -> None:
        connection = http.client.HTTPConnection("127.0.0.1", port)
        while time.perf_counter() < end:
            began = time.perf_counter()
            connection.request("POST", "/v1/audio/speech", body, {"content-type": "application/json"})
            answer = connection.getresponse()
            assert answer.status == 200 and answer.read(1)
            heard = time.perf_counter() - began
            answer.read()
            with lock:
                first.append(heard)
                whole.append(time.perf_counter() - began)

    began = time.perf_counter()
    threads = [threading.Thread(target=client) for _ in range(clients)]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join()
    per_second = len(whole) / (time.perf_counter() - began)
    return {"first_byte_ms": middle(first), "whole_ms": middle(whole), "requests_per_s": round(per_second, 1), "requests": len(whole)}


def seconds_of(port: int) -> float:
    """How much speech the text is."""
    connection = http.client.HTTPConnection("127.0.0.1", port)
    connection.request("POST", "/v1/audio/speech", json.dumps(
        {"model": "vivut-1.0", "voice": "mai-anh", "input": TEXT, "response_format": "pcm"}).encode(), {"content-type": "application/json"})
    return len(connection.getresponse().read()) / 48000


def words(port: int) -> dict[str, object]:
    from websockets.sync.client import connect

    written, complete = [], []
    with connect(f"ws://127.0.0.1:{port}/v1/stream") as talk:
        talk.recv()

        def until_sound(began: float) -> float:
            found = 0.0
            while not isinstance(message := talk.recv(), str) or json.loads(message)["type"] != "end":
                if isinstance(message, bytes):
                    found = found or time.perf_counter() - began
            return found

        def write() -> None:
            for i in range(0, len(ANSWER), 4):
                talk.send(json.dumps({"type": "text", "text": ANSWER[i : i + 4]}))
                time.sleep(1 / 60)
            talk.send(json.dumps({"type": "end"}))

        for _ in range(10):
            began = time.perf_counter()
            writer = threading.Thread(target=write)
            writer.start()
            written.append(until_sound(began))
            writer.join()
        for _ in range(30):
            began = time.perf_counter()
            talk.send(json.dumps({"type": "text", "text": "Vâng ạ, mình nghe đây.", "end": True}))
            complete.append(until_sound(began))
    return {"while_it_is_written_ms": middle(written), "a_short_sentence_ms": middle(complete)}


def inside(pid: int) -> tuple[float, float]:
    """Megabytes of a process and the seconds that it has worked."""
    if sys.platform != "win32":
        fields = subprocess.run(["ps", "-o", "rss=,time=", "-p", str(pid)], capture_output=True, text=True).stdout.split()
        clock = [float(x) for x in fields[1].replace("-", ":").split(":")]
        return int(fields[0]) / 1000, sum(x * 60**i for i, x in enumerate(reversed(clock)))
    script = f"$p = Get-Process -Id {pid}; '{{0}} {{1}}' -f $p.WorkingSet64, $p.TotalProcessorTime.TotalMilliseconds"
    size, worked = subprocess.run(["powershell", "-NoProfile", "-Command", script], capture_output=True, text=True).stdout.split()
    return int(size) / 1e6, float(worked.replace(",", ".")) / 1000


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--seconds", type=float, default=3, help="for each line (default: 3)")
    parser.add_argument("--json", metavar="FILE", help="write the numbers there, too")
    options = parser.parse_args()
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")
    out: dict[str, object] = {"date": f"{datetime.datetime.now():%Y-%m-%d %H:%M}", "cpu": cpu_name(), "threads": os.cpu_count(),
                              "system": platform.platform(), "python": platform.python_version(), "load_before": round(load(), 2)}
    port = free_port()
    # The program itself, not the starter of a virtual environment, so that its memory can be asked for.
    code = f"import sys; sys.path[:] = {sys.path[1:]!r}; from vivut.server import main; main(sys.argv[1:])"
    server = subprocess.Popen([getattr(sys, "_base_executable", sys.executable), "-c", code, "--port", str(port), "--quiet"])
    try:
        while True:
            try:
                socket.create_connection(("127.0.0.1", port), 1).close()
                break
            except OSError:
                time.sleep(0.05)
        speech = seconds_of(port)
        out["text"] = {"letters": len(TEXT), "speech_s": round(speech, 2)}
        size, worked = inside(server.pid)
        time.sleep(3)
        out["idle"] = {"memory_mb": round(size), "work_percent": round(100 * (inside(server.pid)[1] - worked) / 3, 1)}
        print(f"{out['cpu']}, load before {out['load_before']:.0%}, {out['date']}\nText: {len(TEXT)} letters, {speech:.1f} s of speech")
        print(f"{'':8}{'clients':>8}{'first byte ms':>16}{'95 of 100':>11}{'whole ms':>10}{'requests/s':>12}{'x real time':>13}")
        lines = out["http"] = []
        for kind in FORMATS:
            for clients in CLIENTS:
                found = ask_for(port, kind, clients, options.seconds)
                lines.append({"format": kind, "clients": clients, **found})
                first, whole, rate = found["first_byte_ms"], found["whole_ms"], found["requests_per_s"]
                print(f"{kind:8}{clients:8}{first['middle']:16}{first['of_100_95']:11}{whole['middle']:10}{rate:12}{rate * speech:13.0f}")
        out["websocket"] = said = words(port)
        out["memory_after_mb"] = round(inside(server.pid)[0])
        print(f"WebSocket: first sound after {said['while_it_is_written_ms']['middle']} ms while a model writes, "
              f"{said['a_short_sentence_ms']['middle']} ms for a sentence that is complete")
        print(f"Memory: {out['idle']['memory_mb']} MB at the start, {out['memory_after_mb']} MB after 16 clients; "
              f"work while nobody asks: {out['idle']['work_percent']}% of a core")
    finally:
        server.kill()
    if options.json:
        with open(options.json, "w", encoding="utf-8") as f:
            json.dump(out, f, ensure_ascii=False, indent=1)


if __name__ == "__main__":
    main()
