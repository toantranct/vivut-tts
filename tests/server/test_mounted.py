"""The server as a part of another application: below a path of it, and without being told that it starts."""
from __future__ import annotations

import contextlib
import json
import threading

import pytest
import uvicorn
from conftest import Server, free_port, until
from starlette.applications import Starlette
from starlette.routing import Mount
from websockets.sync.client import connect

import vivut.server
from vivut.server import Settings, create_app

SAID = {"model": "tts-1", "voice": "nova", "input": "Xin chào.", "response_format": "pcm"}


@pytest.fixture(scope="module")
def inside(tts):
    app, port = Starlette(routes=[Mount("/speech", create_app(Settings(api_key="geheim"), tts))]), free_port()
    program = uvicorn.Server(uvicorn.Config(app, port=port, log_config=None))
    thread = threading.Thread(target=program.run)
    thread.start()
    server = Server(port)
    with contextlib.suppress(OSError):
        until(lambda: program.started, 10)
    yield server
    program.should_exit = True
    thread.join(10)


def test_public_names():
    assert vivut.server.__all__ == ["Settings", "create_app", "main"]


def test_it_speaks(inside, server):
    said = inside.ask("/speech/v1/audio/speech", SAID, authorization="Bearer geheim")  # the first request of all
    assert said.status == 200 and said.body == server.ask("/v1/audio/speech", SAID).body
    assert inside.ask("/v1/audio/speech", SAID, authorization="Bearer geheim").status == 404  # not ours


def test_the_guard_knows_the_addresses(inside):
    assert all(inside.ask(f"/speech{path}").status == 200 for path in ("/", "/health", "/v1/audio/voices"))
    refused = inside.ask("/speech/v1/audio/speech", SAID)
    assert refused.status == 401 and refused.json["error"]["type"] == "invalid_request_error"
    refused = inside.ask("/speech/v1/text:synthesize", {})
    assert refused.status == 403 and refused.json["error"]["status"] == "PERMISSION_DENIED"
    lost = inside.ask("/speech/v1/nothing", authorization="Bearer geheim")
    assert lost.status == 404 and "The page at /speech/ " in lost.json["error"]["message"]


def test_conversations(inside):
    with connect(f"{inside.ws}/speech/v1/stream?key=geheim") as talk:
        assert json.loads(talk.recv(10))["type"] == "ready"
        talk.send(json.dumps({"type": "text", "text": "Xin chào.", "end": True}))
        got = [talk.recv(10) for _ in range(2)]
        assert json.loads(got[0])["type"] == "start" and isinstance(got[1], bytes)


def test_the_page_and_the_description(inside):
    assert inside.ask("/speech/openapi.json").json["servers"] == [{"url": "/speech"}]
    page = inside.ask("/speech/").body.decode()
    assert 'href="/' not in page and 'fetch("/' not in page
