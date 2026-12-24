"""The real clients of OpenAI, Anthropic and Google, talking to a small server on this computer."""
from __future__ import annotations

import asyncio
import json
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import numpy as np
import pytest
from around import our_threads, soon

TEXT = "Chào bạn, hôm nay trời đẹp quá. Mình đi chơi nhé, rồi mình cùng ăn phở với các bạn trong lớp."
PIECES = [TEXT[i : i + 5] for i in range(0, len(TEXT), 5)]


def openai_chat():
    def chunk(delta, **more):
        return {"id": "c", "object": "chat.completion.chunk", "created": 1, "model": "m", "choices": [{"index": 0, "delta": delta, "finish_reason": None}], **more}

    yield None, chunk({"role": "assistant", "content": ""})
    for piece in PIECES:
        yield None, chunk({"content": piece})
    yield None, {**chunk({}), "choices": [], "usage": {"prompt_tokens": 1, "completion_tokens": 1, "total_tokens": 2}}
    yield None, "[DONE]"


def openai_responses():
    response = {"id": "r", "object": "response", "created_at": 1, "model": "m", "output": [], "status": "in_progress", "parallel_tool_calls": True,
                "tool_choice": "auto", "tools": []}
    item = {"id": "i", "type": "message", "role": "assistant", "status": "in_progress", "content": []}
    where, part = {"item_id": "i", "output_index": 0, "content_index": 0}, {"type": "output_text", "text": TEXT, "annotations": []}
    done = {**item, "status": "completed", "content": [part]}
    events = [{"type": "response.created", "response": response}, {"type": "response.output_item.added", "output_index": 0, "item": item},
              {"type": "response.content_part.added", **where, "part": {"type": "output_text", "text": "", "annotations": []}},
              *({"type": "response.output_text.delta", **where, "delta": piece, "logprobs": []} for piece in PIECES),
              {"type": "response.output_text.done", **where, "text": TEXT, "logprobs": []}, {"type": "response.content_part.done", **where, "part": part},
              {"type": "response.output_item.done", "output_index": 0, "item": done},
              {"type": "response.completed", "response": {**response, "status": "completed", "output": [done]}}]
    for i, event in enumerate(events):
        yield event["type"], {**event, "sequence_number": i}


def anthropic_messages():
    message = {"id": "m", "type": "message", "role": "assistant", "model": "m", "content": [], "stop_reason": None, "stop_sequence": None,
               "usage": {"input_tokens": 1, "output_tokens": 1}}
    events = [{"type": "message_start", "message": message},
              {"type": "content_block_start", "index": 0, "content_block": {"type": "thinking", "thinking": "", "signature": ""}},
              {"type": "content_block_delta", "index": 0, "delta": {"type": "thinking_delta", "thinking": "Người dùng chào mình."}},
              {"type": "content_block_stop", "index": 0},
              {"type": "content_block_start", "index": 1, "content_block": {"type": "text", "text": ""}}, {"type": "ping"},
              *({"type": "content_block_delta", "index": 1, "delta": {"type": "text_delta", "text": piece}} for piece in PIECES),
              {"type": "content_block_stop", "index": 1},
              {"type": "message_delta", "delta": {"stop_reason": "end_turn", "stop_sequence": None}, "usage": {"output_tokens": 9}},
              {"type": "message_stop"}]
    for event in events:
        yield event["type"], event


def gemini():
    yield None, {"candidates": [{"content": {"role": "model", "parts": [{"text": "Người dùng chào mình.", "thought": True}]}}]}
    for piece in PIECES:
        yield None, {"candidates": [{"content": {"role": "model", "parts": [{"text": piece}]}}]}
    yield None, {"candidates": [{"finishReason": "STOP", "index": 0}], "usageMetadata": {"totalTokenCount": 2}}


ANSWERS = {"/v1/chat/completions": openai_chat, "/v1/responses": openai_responses, "/v1/messages": anthropic_messages}


@pytest.fixture()
def server():
    """Writes an answer; ``server.stall`` is after how many events it falls silent, ``server.left`` is set when the client hangs up."""
    class Handler(BaseHTTPRequestHandler):
        def do_POST(self):
            self.rfile.read(int(self.headers["content-length"]))
            self.send_response(200)
            self.send_header("content-type", "text/event-stream")
            self.end_headers()
            try:
                for i, (name, data) in enumerate(ANSWERS.get(self.path.split("?")[0], gemini)()):
                    if i == server.stall:
                        for _ in range(500):  # keep the line alive, as real servers do, until somebody hangs up
                            self.wfile.write(b": wait\n\n")
                            self.wfile.flush()
                            time.sleep(0.02)
                    line = data if isinstance(data, str) else json.dumps(data, ensure_ascii=False)
                    self.wfile.write((f"event: {name}\n" * bool(name) + f"data: {line}\n\n").encode())
                    self.wfile.flush()
                    time.sleep(0.002)
            except (ConnectionError, OSError):
                server.left.set()

        def log_message(self, *args):
            pass

    server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
    server.stall, server.left = None, threading.Event()
    server.daemon_threads, server.handle_error = True, lambda *_: None
    threading.Thread(target=server.serve_forever, daemon=True).start()
    server.url = f"http://127.0.0.1:{server.server_port}"
    yield server
    server.shutdown()
    server.server_close()


def ask(client: str, url: str, asynchronous: bool = False):
    """The stream of an answer, exactly as the documentation of each client asks for it."""
    say = [{"role": "user", "content": "Chào"}]
    if client.startswith("openai"):
        openai = pytest.importorskip("openai")
        api = (openai.AsyncOpenAI if asynchronous else openai.OpenAI)(base_url=f"{url}/v1", api_key="none", max_retries=0)
        return {"openai chat": lambda: api.chat.completions.create(model="m", messages=say, stream=True),
                "openai chat helper": lambda: api.chat.completions.stream(model="m", messages=say),
                "openai responses": lambda: api.responses.create(model="m", input="Chào", stream=True),
                "openai responses helper": lambda: api.responses.stream(model="m", input="Chào")}[client]()
    if client.startswith("anthropic"):
        anthropic = pytest.importorskip("anthropic")
        api = (anthropic.AsyncAnthropic if asynchronous else anthropic.Anthropic)(base_url=url, api_key="none", max_retries=0)
        if client == "anthropic":
            return api.messages.create(model="m", messages=say, max_tokens=99, stream=True)
        return api.messages.stream(model="m", messages=say, max_tokens=99)
    genai = pytest.importorskip("google.genai")
    api = genai.Client(api_key="none", http_options={"base_url": url})
    in_use.append(api)  # it closes its connections when nobody holds it any more
    return (api.aio if asynchronous else api).models.generate_content_stream(model="gemini-m", contents="Chào")


in_use: list = []
CLIENTS = ["openai chat", "openai chat helper", "openai responses", "openai responses helper", "anthropic", "anthropic helper", "gemini"]


@pytest.fixture(scope="module")
def whole(tts):
    return tts.speak(TEXT).samples


@pytest.mark.parametrize("client", CLIENTS)
def test_the_stream_goes_in_as_it_is(tts, server, whole, client):
    chunks = list(tts.stream(ask(client, server.url)))
    np.testing.assert_allclose(np.concatenate(chunks), whole, atol=0.02)  # every word once, and no thought
    assert soon(lambda: not our_threads())


@pytest.mark.parametrize("client", CLIENTS)
def test_the_asynchronous_one_too(tts, server, whole, client):
    async def main():
        chunks = [c async for c in tts.astream(ask(client, server.url, asynchronous=True))]
        np.testing.assert_allclose(np.concatenate(chunks), whole, atol=0.02)

    asyncio.run(main())
    assert soon(lambda: not our_threads())


def test_the_text_stream_of_anthropic(tts, server, whole):
    with ask("anthropic helper", server.url) as stream:
        np.testing.assert_allclose(np.concatenate(list(tts.stream(stream.text_stream))), whole, atol=0.02)


@pytest.mark.parametrize("client", CLIENTS)
def test_who_stops_listening_hangs_up(tts, server, client):
    """The language model does not go on writing for nobody, not even while it keeps us waiting."""
    server.stall = 24
    chunks = tts.stream(ask(client, server.url))
    next(chunks)
    assert not server.left.is_set()
    chunks.close()
    assert server.left.wait(5) and soon(lambda: not our_threads())


@pytest.mark.parametrize("client", CLIENTS)
def test_an_asynchronous_listener_hangs_up(tts, server, client):
    server.stall = 24

    async def main():
        chunks = tts.astream(ask(client, server.url, asynchronous=True))
        await anext(chunks)
        await chunks.aclose()
        assert await asyncio.to_thread(server.left.wait, 5)

    asyncio.run(main())
    assert soon(lambda: not our_threads())


def test_the_error_of_the_client_arrives_unchanged(tts):
    openai = pytest.importorskip("openai")
    api = openai.OpenAI(base_url="http://127.0.0.1:9/v1", api_key="none", max_retries=0, timeout=2)
    with pytest.raises(openai.APIConnectionError):
        list(tts.stream(api.chat.completions.stream(model="m", messages=[{"role": "user", "content": "Chào"}])))
