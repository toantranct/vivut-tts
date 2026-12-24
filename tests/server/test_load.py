"""Many at once, clients that go away, and a queue that is full."""
from __future__ import annotations

import hashlib
import http.client
import json
import threading
import time
from concurrent.futures import ThreadPoolExecutor

import pytest

LONG = "Xin chào quý khách, đơn hàng của quý khách sẽ được giao vào sáng mai. " * 55  # about 3,900 characters, 4 minutes of speech
SPEECH, CLOUD, GEMINI = "/v1/audio/speech", "/v1/text:synthesize", "/v1beta/models/vivut-1.0:generateContent"
BODIES = {
    SPEECH: {"model": "tts-1", "voice": "nova", "input": "Xin chào."},
    CLOUD: {"input": {"text": "Xin chào."}, "voice": {"languageCode": "vi-VN"}, "audioConfig": {"audioEncoding": "MP3"}},
    GEMINI: {"contents": [{"parts": [{"text": "Xin chào."}]}], "generationConfig": {"responseModalities": ["AUDIO"]}},
}


class Client:
    """A request whose answer is read when and as far as we like."""

    def __init__(self, server, body, path=SPEECH):
        self.connection = http.client.HTTPConnection("127.0.0.1", server.port, timeout=60)
        self.connection.request("POST", path, json.dumps(body).encode(), {"content-type": "application/json"})

    def answer(self):
        return self.connection.getresponse()

    def hang_up(self) -> None:
        self.connection.sock.close()
        self.connection.close()


def long_one(server) -> Client:
    return Client(server, {"model": "tts-1", "voice": "nova", "input": LONG, "response_format": "pcm"})


def test_who_hangs_up_stops_the_work(server, until):
    """Not only the sending: the thread that makes the sound is gone long before it would have been ready."""
    began = time.monotonic()
    client = long_one(server)
    answer = client.answer()
    whole = len(answer.read())
    needed = time.monotonic() - began
    client = long_one(server)
    first = client.answer().read1(1000)
    assert first and server.health()["speaking"] == 1
    client.hang_up()
    began = time.monotonic()
    assert until(lambda: server.health()["speaking"] == 0) and time.monotonic() - began < max(0.3, needed / 3)
    assert whole > 10_000_000 and not server.service.jobs._running


def test_who_reads_slowly_waits_alone(serve, until, monkeypatch):
    """What a client does not take is not made either, and its place is free for others."""
    from vivut.server import jobs

    monkeypatch.setattr(jobs, "ROOM", 1 << 18)
    with serve(parallel=1, queue=0) as server:
        body, work = {"model": "tts-1", "voice": "nova", "input": LONG, "response_format": "pcm"}, server.service.jobs
        slow = []
        for _ in range(2):
            slow.append(Client(server, body))
            assert until(lambda: work.held > jobs.ROOM and server.health()["speaking"] == 0)  # it pauses
        assert server.ask(SPEECH, BODIES[SPEECH]).status == 200  # there is one place, and it is free
        assert len(work._running) == 2 and work.held < 1_500_000
        first, second = (client.answer().read() for client in slow)
        assert first == second and len(first) > 10_000_000  # and still everybody gets everything
        assert until(lambda: not work._running and work.held == 0)


def test_there_is_an_end_to_what_is_held(serve, until, monkeypatch):
    """Answers in one piece cannot pause. There can be so many of them that nobody reads, and then no more."""
    from vivut.server import jobs

    monkeypatch.setattr(jobs, "MOST_HELD", 12_000_000)
    body = {**BODIES[CLOUD], "input": {"text": LONG[:1800]}, "audioConfig": {"audioEncoding": "LINEAR16"}}
    with serve() as server:
        held = [Client(server, body, CLOUD) for _ in range(3)]  # 7 MB each
        assert until(lambda: server.service.jobs.held > 12_000_000, 60)
        refused = server.ask(SPEECH, BODIES[SPEECH])
        assert refused.status == 429 and refused.headers["retry-after"] and "slowly" in refused.json["error"]["message"]
        for client in held:
            client.hang_up()
        assert until(lambda: server.service.jobs.held == 0) and server.ask(SPEECH, BODIES[SPEECH]).status == 200


def test_a_slow_line_is_no_reason_to_break_off(serve):
    """The answer takes much longer than ``stall``, but something of it is taken all the time."""
    body = {**BODIES[CLOUD], "input": {"text": LONG[:1800]}, "audioConfig": {"audioEncoding": "LINEAR16"}}
    with serve(stall=2.5) as server:
        answer, size, began = Client(server, body, CLOUD).answer(), 0, time.monotonic()
        while data := answer.read(300_000):
            size += len(data)
            time.sleep(0.2)
        assert size == int(answer.headers["content-length"]) > 6_000_000 and time.monotonic() - began > 4


def test_who_hangs_up_before_the_first_sound(serve, until):
    with serve(parallel=1) as server:
        first, second = long_one(server), long_one(server)
        assert until(lambda: server.health()["waiting"] == 1)
        second.hang_up()  # in the queue
        assert until(lambda: server.health()["waiting"] == 0) and server.health()["speaking"] == 1
        first.hang_up()
        assert until(lambda: server.health()["speaking"] == 0)


def test_a_full_queue(serve, until):
    """The next one gets 429 at once, in the words of every service, and is told when to come again."""
    with serve(parallel=1, queue=2, patience=30) as server:
        busy = long_one(server)
        waiting = [Client(server, BODIES[SPEECH]) for _ in range(2)]
        assert until(lambda: server.health()["waiting"] == 2)
        answers = {path: server.ask(path, body) for path, body in BODIES.items()}
        answers["/v1beta/interactions"] = server.ask("/v1beta/interactions", {"model": "vivut-1.0", "input": "Xin chào."})
        for answer in answers.values():
            assert answer.status == 429 and 1 <= int(answer.headers["retry-after"]) <= 30
        error = answers[SPEECH].json["error"]
        assert (error["type"], error["code"]) == ("rate_limit_error", "slow_down")
        assert answers[CLOUD].json["error"]["status"] == answers[GEMINI].json["error"]["status"] == "RESOURCE_EXHAUSTED"
        assert answers["/v1beta/interactions"].json["error"]["code"] == "rate_limit_exceeded"
        assert server.ask("/v1/models").status == 200  # what needs no voice is answered anyway
        busy.hang_up()
        assert [w.answer().status for w in waiting] == [200, 200]  # now it is their turn


def test_patience_has_an_end(serve):
    with serve(parallel=1, patience=0.3) as server:
        busy = long_one(server)
        began = time.monotonic()
        answer = server.ask(SPEECH, BODIES[SPEECH])
        assert answer.status == 429 and 0.25 < time.monotonic() - began < 8
        busy.hang_up()


def test_a_client_that_reads_slowly_keeps_nobody_waiting(serve, until):
    """The sound is made at full speed and waits for it; the place is free long before."""
    with serve(parallel=1) as server:
        slow = long_one(server)
        answer = slow.answer()
        size = len(answer.read1(1000))
        assert until(lambda: server.health()["speaking"] == 0, 20)
        assert server.ask(SPEECH, BODIES[SPEECH]).status == 200
        assert size + len(answer.read()) > 10_000_000  # and it gets everything


def test_a_client_that_takes_nothing_is_given_up(serve, until):
    with serve(stall=0.5) as server:
        client = long_one(server)
        client.answer().read1(1000)
        assert until(lambda: server.health()["speaking"] == 0, 20)
        time.sleep(1.5)
        with pytest.raises((http.client.HTTPException, OSError)):
            answer = client.connection.sock
            answer.settimeout(5)
            total = 0
            while data := answer.recv(1 << 20):
                total += len(data)
            raise http.client.IncompleteRead(b"") if total < 10_000_000 else AssertionError("it got everything")


TEXTS = ["Xin chào.", "Hẹn gặp lại bạn lúc 7h30 ngày 25/12 nhé!", "[vui] Vui quá! [cười] Tuyệt vời.", "Giá 85,5 triệu đồng, tăng 2%.", "Bạn tên là gì?"]


def kinds():
    """Requests of all sorts."""
    for i in range(1000):
        text, voice = TEXTS[i % 5], ("nova", "onyx", "coral", "echo")[i % 4]
        yield [
            (SPEECH, {"model": "tts-1", "voice": voice, "input": text, "response_format": ("mp3", "wav", "opus", "pcm")[i // 4 % 4]}),
            (SPEECH, {"model": "tts-1", "voice": voice, "input": text, "stream_format": "sse", "speed": 1.3}),
            (CLOUD, {"input": {"ssml": f"<speak>{text}<break time='300ms'/></speak>"}, "voice": {"languageCode": "vi-VN"},
                     "audioConfig": {"audioEncoding": "MULAW", "sampleRateHertz": 8000, "pitch": 2}}),
        ][i % 3]


def ask_all(server, count: int, clients: int = 16) -> tuple[dict[str, set[str]], float]:
    """The different sounds for each kind of request, and the seconds that it took."""
    found: dict[str, set[str]] = {}
    lock, asked = threading.Lock(), list(kinds())[:count]

    def work(which: int) -> None:
        connection = http.client.HTTPConnection("127.0.0.1", server.port, timeout=60)
        for path, body in asked[which::clients]:
            sent = json.dumps(body).encode()
            connection.request("POST", path, sent, {"content-type": "application/json"})
            answer = connection.getresponse()
            data = answer.read()
            assert answer.status == 200, data[:300]
            if body.get("response_format") == "opus":  # every Ogg stream has a number of its own
                data = b"%d" % len(data)
            with lock:
                found.setdefault(f"{path} {sent.decode()}", set()).add(hashlib.md5(data).hexdigest())
        connection.close()

    began = time.monotonic()
    with ThreadPoolExecutor(clients) as pool:
        list(pool.map(work, range(clients)))
    return found, time.monotonic() - began


def test_sixteen_clients_hear_the_same_as_one(server):
    many, _ = ask_all(server, 180)
    one, _ = ask_all(server, 180, clients=1)
    assert many == one and all(len(sounds) == 1 for sounds in many.values()) and len(many) > 50


def test_threads_and_places_are_given_back(server, until):
    ask_all(server, 60)
    assert until(lambda: not [t for t in threading.enumerate() if t.name == "vivut-speech"])
    assert server.health()["speaking"] == server.health()["waiting"] == 0


def test_queue_by_itself():
    """The turns without a server: order, and nobody is lost when some give up."""
    import asyncio

    from vivut.server.errors import Refused
    from vivut.server.jobs import Turns

    async def play():
        turns, order = Turns(2, 10, 5), []

        async def one(i: int, hold: float):
            since = await turns.take()
            order.append(i)
            await asyncio.sleep(hold)
            turns.give_back(since)

        tasks = [asyncio.create_task(one(i, 0.02)) for i in range(12)]
        await asyncio.sleep(0.01)
        assert turns.busy == 2 and turns.waiting == 10
        with pytest.raises(Refused):
            await turns.take()
        tasks[5].cancel()
        await asyncio.gather(*tasks, return_exceptions=True)
        assert order == [i for i in range(12) if i != 5] and turns.busy == turns.waiting == 0
        # Given up in the very moment in which it is its turn.
        since = await turns.take(), await turns.take()
        late = asyncio.create_task(turns.take())
        await asyncio.sleep(0)
        turns.give_back(since[0])
        late.cancel()
        await asyncio.gather(late, return_exceptions=True)
        assert turns.busy == 1
        turns.give_back(since[1])
        assert turns.busy == 0

    asyncio.run(play())
