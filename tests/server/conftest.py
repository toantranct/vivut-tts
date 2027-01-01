"""A real server with the real voice, on a free port of this computer. No network is needed."""
from __future__ import annotations

import contextlib
import importlib.util
import json
import socket
import threading
import time
import urllib.error
import urllib.request
from typing import Any, NamedTuple

import pytest

if any(importlib.util.find_spec(name) is None for name in ("starlette", "uvicorn", "websockets", "soundfile")):
    collect_ignore_glob = ["test_*.py"]  # without the extra "server" there is nothing to test


class Answer(NamedTuple):
    status: int
    headers: dict[str, str]
    body: bytes

    @property
    def json(self) -> Any:
        return json.loads(self.body)


class Server:
    """The address of a running server, and how to ask it."""

    def __init__(self, port: int, service: Any = None):
        self.port, self.service = port, service
        self.url, self.ws = f"http://127.0.0.1:{port}", f"ws://127.0.0.1:{port}"

    def ask(self, path: str, body: Any = None, method: str | None = None, **headers: str) -> Answer:
        data = body if isinstance(body, (bytes, type(None))) else json.dumps(body).encode()
        request = urllib.request.Request(self.url + path, data, method=method)
        if data is not None:
            request.add_header("content-type", "application/json")
        for name, value in headers.items():
            request.add_header(name.replace("_", "-"), value)
        try:
            with urllib.request.urlopen(request, timeout=60) as r:
                return Answer(r.status, {k.lower(): v for k, v in r.headers.items()}, r.read())
        except urllib.error.HTTPError as e:
            return Answer(e.code, {k.lower(): v for k, v in e.headers.items()}, e.read())

    def health(self) -> dict[str, Any]:
        return self.ask("/health").json


def free_port() -> int:
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


@pytest.fixture(scope="session")
def tts():
    from vivut import ViVut

    return ViVut()


@pytest.fixture(scope="session")
def serve(tts):
    """serve(api_key="...", queue=0) -> a context with a server that has these settings. It speaks with ``other``, if given."""
    import uvicorn

    from vivut.server import Settings, create_app
    from vivut.server.cli import _run
    from vivut.server.protocol import PatientProtocol

    @contextlib.contextmanager
    def run(other: Any = None, **settings: Any):
        port = free_port()
        app = create_app(Settings(port=port, **settings), other or tts)
        protocol = type("Protocol", (PatientProtocol,), {"SECONDS": settings.get("slow", 10.0)})
        server = uvicorn.Server(uvicorn.Config(app, port=port, http=protocol, log_config=None, access_log=False,
                                               timeout_keep_alive=30, timeout_graceful_shutdown=2, ws_per_message_deflate=False))
        thread = threading.Thread(target=_run, args=(server,), daemon=True)  # with the loop of the real program
        thread.start()
        while not server.started:
            assert thread.is_alive(), "the server did not start"
            time.sleep(0.01)
        try:
            yield Server(port, app.state.service)
        finally:
            server.should_exit = True
            thread.join(10)
            assert not thread.is_alive(), "the server did not stop"

    return run


@pytest.fixture(scope="session")
def server(serve):
    with serve() as running:
        yield running


class Mood(NamedTuple):
    id: str
    english: str  # a word that asks for it
    vietnamese: str


@pytest.fixture(scope="session")
def moods(tts):
    """The moods that the model has at the moment; which these are must not matter to the server."""
    words = {"vui": ("cheerful", "vui"), "an-can": ("warm", "ân cần"), "buon": ("sad", "buồn"), "ngac-nhien": ("surprised", "ngạc nhiên"),
             "gap": ("urgent", "gấp"), "buc": ("angry", "bực")}
    found = [Mood(m, *words[m]) for m in tts.voices[0].moods if m in words]
    if not found:
        pytest.skip("this model has no moods")
    return found


def until(condition, seconds: float = 20.0) -> bool:
    """Whether something becomes true in time."""
    end = time.monotonic() + seconds
    while time.monotonic() < end:
        if condition():
            return True
        time.sleep(0.01)
    return bool(condition())


@pytest.fixture(name="until")
def _until():
    return until
