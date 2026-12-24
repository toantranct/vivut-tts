"""`vivut serve` as a program of its own: start, load, memory, worker processes, and the end."""
from __future__ import annotations

import contextlib
import ctypes
import http.client
import json
import os
import re
import signal
import socket
import struct
import subprocess
import sys
import tempfile
import time
from pathlib import Path

import pytest
from conftest import Server, free_port, until
from test_load import BODIES, LONG, SPEECH, ask_all
from websockets.exceptions import ConnectionClosed, InvalidStatus
from websockets.sync.client import connect

import vivut

SOURCE = str(Path(vivut.__file__).parents[1])


class Program(Server):
    def __init__(self, *options: str, log=None, **environment: str):
        super().__init__(free_port())
        self.log = tempfile.TemporaryFile()
        env = {k: v for k, v in os.environ.items() if not k.startswith("VIVUT_")}
        env |= {"PYTHONPATH": SOURCE, "PYTHONIOENCODING": "utf-8", **environment}
        flags = {"creationflags": subprocess.CREATE_NEW_PROCESS_GROUP} if os.name == "nt" else {"start_new_session": True}
        self.process = subprocess.Popen([sys.executable, "-m", "vivut", "serve", "--port", str(self.port), *options], env=env,
                                        stdout=log or self.log, stderr=subprocess.STDOUT, **flags)

    def ready(self) -> bool:
        with contextlib.suppress(OSError):
            return self.ask("/health").status == 200
        return self.process.poll() is not None

    def written(self) -> str:
        self.log.seek(0)
        return self.log.read().decode()

    def kill(self) -> None:
        """With all processes that it has started."""
        if os.name == "nt":
            subprocess.run(["taskkill", "/F", "/T", "/PID", str(self.process.pid)], capture_output=True)
        else:
            os.killpg(self.process.pid, signal.SIGKILL)

    def interrupt(self, how: str = "SIGINT") -> None:
        """What Ctrl+C does, or `docker stop` and a service manager with SIGTERM."""
        self.process.send_signal(signal.CTRL_BREAK_EVENT if os.name == "nt" else getattr(signal, how))


@contextlib.contextmanager
def program(*options: str, **more):
    p = Program(*options, **more)
    try:
        assert until(p.ready, 60) and p.process.poll() is None, p.written()
        yield p
    finally:
        if p.process.poll() is None:
            p.kill()
        p.process.wait(10)
        p.log.close()


def memory(pid: int) -> float:
    """What a process has for itself, in MB."""
    if os.name != "nt":
        return int(Path(f"/proc/{pid}/statm").read_text().split()[1]) * os.sysconf("SC_PAGE_SIZE") / 1e6 if Path("/proc").exists() else 0.0

    class Counters(ctypes.Structure):
        _fields_ = [("cb", ctypes.c_uint32), ("faults", ctypes.c_uint32), *((n, ctypes.c_size_t) for n in (
            "peak_set", "set", "peak_paged", "paged", "peak_nonpaged", "nonpaged", "pagefile", "peak_pagefile", "private"))]

    kernel, psapi, c = ctypes.WinDLL("kernel32"), ctypes.WinDLL("psapi"), Counters()
    kernel.OpenProcess.restype = ctypes.c_void_p
    handle = ctypes.c_void_p(kernel.OpenProcess(0x1000, False, pid))
    psapi.GetProcessMemoryInfo(handle, ctypes.byref(c), ctypes.sizeof(c))
    kernel.CloseHandle(handle)
    return c.private / 1e6


def worked(pid: int) -> float:
    """For how many seconds a process has used a core."""
    if os.name != "nt":
        times = Path(f"/proc/{pid}/stat").read_text().rsplit(")", 1)[1].split()[11:13]
        return sum(map(int, times)) / os.sysconf("SC_CLK_TCK")
    kernel, times = ctypes.WinDLL("kernel32"), [ctypes.c_uint64() for _ in range(4)]
    kernel.OpenProcess.restype = ctypes.c_void_p
    handle = ctypes.c_void_p(kernel.OpenProcess(0x1000, False, pid))
    assert kernel.GetProcessTimes(handle, *map(ctypes.byref, times))
    kernel.CloseHandle(handle)
    return (times[2].value + times[3].value) / 1e7


def speaking_process(p: Program) -> int:
    """The interpreter of a virtual environment on Windows is only a starter for another one."""
    if os.name != "nt":
        return p.process.pid
    found = subprocess.run(["powershell", "-NoProfile", "-Command", "Get-CimInstance Win32_Process | "
                            f"Where-Object {{ $_.ParentProcessId -eq {p.process.pid} -and $_.Name -like 'python*' }} | ForEach-Object {{ $_.ProcessId }}"],
                           capture_output=True, text=True).stdout.split()
    return int(found[0]) if found else p.process.pid


def test_a_thousand_requests():
    """16 clients, all sorts of requests: every sound as the first time, and no memory lost on the way."""
    with program("--quiet") as p:
        pid = speaking_process(p)
        first, _ = ask_all(p, 300)
        before = memory(pid)
        second, seconds = ask_all(p, 1000)
        middle = memory(pid)
        ask_all(p, 300)
        after = memory(pid)
        print(f"1000 requests in {seconds:.1f} s; {before:.0f} MB after 300, {middle:.0f} after 1300, {after:.0f} after 1600")
        assert all(len(sounds) == 1 for sounds in second.values()) and all(second[k] == first[k] for k in first)
        assert after - before < 100 and after < 1000  # how many answers overlap depends on the load; a leak would be more
        assert p.health()["speaking"] == p.health()["waiting"] == 0


@pytest.mark.parametrize("workers", ["1", "2"])
def test_who_breaks_off_does_not_close_the_door(workers):
    """The usual loop of Windows lets nobody in any more after some of these."""
    with program("--quiet", "--workers", workers) as p:
        for _ in range(1500):
            with socket.socket() as s:
                s.setsockopt(socket.SOL_SOCKET, socket.SO_LINGER, struct.pack("hh" if os.name == "nt" else "ii", 1, 0))
                with contextlib.suppress(OSError):
                    s.connect(("127.0.0.1", p.port))
        assert until(p.ready, 30)
        assert p.ask(SPEECH, BODIES[SPEECH]).status == 200


@pytest.mark.parametrize("workers", ["1", "2"])
def test_more_connections_than_it_can_hold(workers):
    """Silent ones make room, and those that are too many are not let in. The loop of Windows breaks with more than 512."""
    files = 1500
    if os.name != "nt":
        import resource

        files = resource.getrlimit(resource.RLIMIT_NOFILE)[0]  # of this test; the server has as many
    with program("--workers", workers) as p:
        silent = []
        for _ in range(min(1300, files - 100)):
            s = socket.socket()
            silent.append(s)
            try:
                s.settimeout(5)
                s.connect(("127.0.0.1", p.port))
            except OSError:  # nobody lets it in at the moment
                s.close()
        assert until(p.ready, 30) and p.ask(SPEECH, BODIES[SPEECH]).status == 200
        for s in silent:
            s.close()
        assert until(p.ready, 30) and p.ask(SPEECH, BODIES[SPEECH]).status == 200
        assert "Traceback" not in p.written() and "died" not in p.written(), p.written()[-3000:]


def test_busy_connections_that_are_too_many(serve, caplog, monkeypatch):
    """Those that are in the middle of a request stay. The next ones are not let in, and the log says it once."""
    from vivut.server.protocol import PatientProtocol

    monkeypatch.setattr(PatientProtocol, "MANY", 8)
    monkeypatch.setattr(PatientProtocol, "MOST", 10)
    monkeypatch.setattr(PatientProtocol, "_told", -60.0)
    with serve() as server:
        busy = [socket.create_connection(("127.0.0.1", server.port), 5) for _ in range(10)]
        for s in busy:
            s.sendall(b"POST /v1/audio/speech HTTP/1.1\r\nHost: localhost\r\nContent-Length: 50\r\n\r\n{")
        for _ in range(5):
            with pytest.raises(OSError):
                server.health()
        for s in busy:
            s.sendall(b" " * 48 + b"}")
            assert s.recv(100).startswith(b"HTTP/1.1 400 ")  # nobody has touched them
            s.close()
        assert until(lambda: server_ready(server))
    said = [r.getMessage() for r in caplog.records if "nobody else is let in" in r.getMessage()]
    assert said == ["More than 10 connections at the same time: nobody else is let in for now"]


def server_ready(server: Server) -> bool:
    with contextlib.suppress(OSError):
        return server.health()["status"] == "ok"
    return False


@pytest.mark.skipif(sys.platform == "darwin", reason="there is no /proc")
def test_idle_means_idle():
    """After the last word nothing works any more, also while somebody is still connected."""
    with program("--quiet") as p, connect(f"{p.ws}/v1/stream") as talk:
        pid = speaking_process(p)
        ask_all(p, 60)
        talk.send(json.dumps({"type": "text", "text": "Xin chào. ", "end": True}))
        while not isinstance(message := talk.recv(10), str) or json.loads(message)["type"] != "end":
            pass
        time.sleep(0.5)
        before = worked(pid)
        assert before > 0.3  # the right process
        time.sleep(4)
        assert worked(pid) - before < 0.2


@pytest.mark.parametrize("how", ["SIGINT", pytest.param("SIGTERM", marks=pytest.mark.skipif(os.name == "nt", reason="Windows has no SIGTERM"))])
def test_the_end_while_streams_are_running(how):
    """Who is being served gets everything, conversations are closed with a reason, and then the program is gone."""
    with program() as p:
        connection = http.client.HTTPConnection("127.0.0.1", p.port, timeout=30)
        body = {"model": "tts-1", "voice": "nova", "input": LONG[:1500], "response_format": "pcm"}
        connection.request("POST", SPEECH, json.dumps(body).encode(), {"content-type": "application/json"})
        answer = connection.getresponse()
        size = len(answer.read1(1000))
        with connect(f"{p.ws}/v1/stream") as talk:
            talk.recv()
            began = time.monotonic()
            p.interrupt(how)
            with pytest.raises(ConnectionClosed) as closed:
                talk.recv(10)
            assert closed.value.rcvd is None or closed.value.rcvd.code in (1001, 1012)
        while data := answer.read1(1 << 16):  # a slow reader
            size += len(data)
            time.sleep(0.002)
        assert size > 3_000_000
        assert p.process.wait(15) == 0 and time.monotonic() - began < 15
        assert "Traceback" not in p.written() and "Error" not in p.written(), p.written()
        assert "Finished server process" in p.written()  # the last line
        with pytest.raises(OSError):
            p.health()


def test_the_end_of_an_idle_server_is_quick():
    with program() as p:
        began = time.monotonic()
        p.interrupt()
        p.process.wait(10)
        assert time.monotonic() - began < 7 and "Traceback" not in p.written()
        assert "GET /health 200" in p.written()  # the last lines of the log are not lost


def test_a_log_that_nobody_reads():
    """A pipe takes some thousand letters, then writing to it blocks. That must not stop the server."""
    with program(log=subprocess.PIPE) as p:
        for _ in range(1500):
            assert p.ask("/v1/models").status == 200
        p.interrupt()
        p.process.wait(10)
        p.process.stdout.close()


def test_the_end_of_a_program_whose_log_nobody_reads():
    """When it ends by itself. In the test above it is a signal that ends it on Windows."""
    code = ("import logging\nfrom vivut.server.cli import _log\n_log(False)\n"
            "for _ in range(3000): logging.getLogger('vivut.server').info('x' * 200)")
    p = subprocess.Popen([sys.executable, "-c", code], stdout=subprocess.PIPE, stderr=subprocess.STDOUT, env={**os.environ, "PYTHONPATH": SOURCE})
    try:
        assert p.wait(30) == 0
    finally:
        p.kill()
        p.stdout.close()


def test_neither_keys_nor_addresses_in_the_log():
    """A browser can only send the key of a WebSocket in its address, and libraries like to write addresses down."""
    with program(VIVUT_API_KEY="geheim") as p:
        for path in ("/v1/models?key=geheim", "/v1/models?api_key=geheim", "/v1beta/models?key=falsch"):
            p.ask(path)
        for query in ("?key=geheim&voice=adam", "?api_key=geheim"):
            with connect(f"{p.ws}/v1/stream{query}") as talk:
                talk.recv(10)
                port = talk.socket.getsockname()[1]
        with pytest.raises(InvalidStatus):
            connect(f"{p.ws}/v1/stream?key=falsch")
        assert until(lambda: p.written().count("WebSocket /v1/stream closed") == 3)
        assert "geheim" not in p.written() and "falsch" not in p.written() and str(port) not in p.written()
        assert "Uvicorn running" in p.written()
        p.interrupt()
        p.process.wait(10)
        assert "Finished server process" in p.written()


@pytest.mark.parametrize("how", ["SIGINT", pytest.param("SIGTERM", marks=pytest.mark.skipif(os.name == "nt", reason="Windows has no SIGTERM"))])
def test_several_processes(how):  # it also had a traceback when two workers began to listen at the same moment
    with program("--workers", "2", VIVUT_API_KEY="geheim", VIVUT_MAX_CHARS="50") as p:
        body = BODIES[SPEECH]
        for _ in range(20):
            assert p.ask(SPEECH, body, authorization="Bearer geheim").status == 200
            assert p.ask(SPEECH, body).status == 401  # the settings are those of all processes
            assert p.ask(SPEECH, {**body, "input": "a" * 51}, authorization="Bearer geheim").status == 400
        p.interrupt(how)
        p.process.wait(20)
        assert "Traceback" not in p.written()


@pytest.mark.skipif(os.name != "nt", reason="only Windows has such consoles")
def test_the_end_of_workers_spares_other_programs():
    """This runs in a hidden console of its own. If it went wrong here, the shell that runs the tests would be gone."""
    code = """
import signal, socket, subprocess, sys, time, urllib.request
signal.signal(signal.SIGBREAK, signal.SIG_IGN)
other = subprocess.Popen([sys.executable, "-c", "import time; time.sleep(300)"], creationflags=subprocess.CREATE_NEW_PROCESS_GROUP)
for _ in range(4):
    with socket.socket() as s: s.bind(("127.0.0.1", 0)); port = s.getsockname()[1]
    server = subprocess.Popen([sys.executable, "-m", "vivut", "serve", "--quiet", "--port", str(port), "--workers", "2"], creationflags=subprocess.CREATE_NEW_PROCESS_GROUP)
    while True:
        try: urllib.request.urlopen(f"http://127.0.0.1:{port}/health", timeout=2); break
        except OSError: time.sleep(0.1)
    server.send_signal(signal.CTRL_BREAK_EVENT)
    began = time.monotonic(); server.wait(60); time.sleep(0.3)
    print(round(time.monotonic() - began), "s,", "spared" if other.poll() is None else "HIT", flush=True)
other.kill()
"""
    done = subprocess.run([sys.executable, "-c", code], env={**os.environ, "PYTHONPATH": SOURCE}, creationflags=subprocess.CREATE_NO_WINDOW,
                          capture_output=True, text=True, timeout=300)
    assert done.stdout.count("spared") == 4, done.stdout + done.stderr
    # By themselves in about a second. One that was not there yet when the signal came is ended after 15 seconds.
    assert sorted(int(line.split()[0]) for line in done.stdout.splitlines())[1] < 10, done.stdout


def run(*options: str, **environment: str) -> subprocess.CompletedProcess[str]:
    env = {**os.environ, "PYTHONPATH": SOURCE, "PYTHONIOENCODING": "utf-8", **environment}
    return subprocess.run([sys.executable, "-m", "vivut", "serve", *options], env=env, capture_output=True, encoding="utf-8", timeout=60)


def test_help_and_wrong_settings():
    assert "VIVUT_API_KEY" in run("--help").stdout
    assert "VIVUT_PORT must be a number" in run(VIVUT_PORT="abc").stderr
    for option, value in (("--voice", "nobody"), ("--model", "nowhere"), ("--threads", "0"), ("--port", "99999"), ("--parallel", "-1"), ("--max-chars", "-5")):
        wrong = run(option, value)  # one sentence, no stack trace
        assert wrong.returncode == 2 and wrong.stderr.strip() and "Traceback" not in wrong.stderr and len(wrong.stderr.splitlines()) < 4, wrong.stderr
    for name, value in (("MAX_BODY", "0"), ("SLOW", "0"), ("STALL", "nan"), ("API_KEY", "khoá-bí-mật"), ("API_KEY", "two words")):
        wrong = run(**{f"VIVUT_{name}": value})
        assert wrong.returncode == 2 and f"VIVUT_{name}" in wrong.stderr and "Traceback" not in wrong.stderr
    wrong = run("--cors", "example.com")
    assert wrong.returncode == 2 and "https://example.com" in wrong.stderr and "Traceback" not in wrong.stderr


def test_any_free_port():
    """The greeting tells which one it is."""
    p = Program("--port", "0")
    try:
        assert until(lambda: "base_url" in p.written(), 60)
        p.port = int(re.search(r"^ViVút: http://127\.0\.0\.1:(\d+)", p.written(), re.M)[1])
        p.url = f"http://127.0.0.1:{p.port}"
        assert p.port and until(p.ready, 60) and p.health()["status"] == "ok"
    finally:
        p.kill()
        p.process.wait(10)
        p.log.close()


def test_a_port_that_is_taken(server):
    done = run("--port", str(server.port))
    assert done.returncode != 0 and "Traceback" not in done.stderr


def test_greeting_and_warning():
    from vivut.server import Settings
    from vivut.server.cli import greeting

    assert "http://127.0.0.1:8040/v1" in greeting(Settings()) and "Warning" not in greeting(Settings())
    assert "Warning" in greeting(Settings(host="0.0.0.0")) and "Warning" not in greeting(Settings(host="0.0.0.0", api_key="geheim"))
    assert "geheim" not in greeting(Settings(api_key="geheim")) + repr(Settings(api_key="geheim"))
    assert "http://[::1]:8040/v1" in greeting(Settings(host="::1")) and "http://127.0.0.1:8040/v1" in greeting(Settings(host="::"))


def test_only_the_cores_that_are_allowed_count(monkeypatch):
    from vivut.server import Settings, settings

    for cores, turns in ((1, 4), (3, 6), (64, 32)):
        monkeypatch.setattr(settings, "usable_cores", lambda cores=cores: cores)
        assert Settings().turns == turns and Settings(parallel=9).turns == 9


def test_settings_from_the_environment():
    from vivut.server import Settings

    s = Settings.read({"VIVUT_PORT": "9000", "VIVUT_CORS": "https://a.vn, https://b.vn", "VIVUT_PATIENCE": "2.5", "VIVUT_API_KEY": "geheim", "VIVUT_HOST": ""})
    assert (s.port, s.cors, s.patience, s.api_key, s.host) == (9000, ("https://a.vn", "https://b.vn"), 2.5, "geheim", "127.0.0.1")
    assert Settings.read(s.environment()) == s
    s = Settings(cors=("https://a.vn/", "https://b.vn,*"), hosts="https://Tiếng.vn:443/x, [::1]:80 voice.vn")
    assert s.cors == ("https://a.vn", "https://b.vn", "*") and s.hosts == ("tiếng.vn", "[::1]", "voice.vn")
    assert Settings.read(s.environment()) == s
