"""WebSocket /v1/stream: words in, sound out, and silence at once."""
from __future__ import annotations

import json
import os
import socket
import struct
import time

import numpy as np
import pytest
from websockets.exceptions import ConnectionClosed, InvalidStatus
from websockets.sync.client import connect

ANSWER = "Chào bạn. Hôm nay Hà Nội có nắng, nhiệt độ khoảng 25 độ, buổi chiều có thể mưa nhỏ. Bạn nhớ mang theo ô khi ra ngoài nhé!"


class Talk:
    """A client that is easy to use in a test."""

    def __init__(self, server, query: str = "", **options):
        self.socket = connect(f"{server.ws}/v1/stream{query}", max_size=None, **options)
        self.ready = self.hear()

    def __enter__(self):
        return self

    def __exit__(self, *_):
        self.socket.close()

    def say(self, kind: str, **data) -> None:
        self.socket.send(json.dumps({"type": kind, **data}))

    def hear(self, timeout: float = 30):
        """The next message: a dictionary, or bytes."""
        message = self.socket.recv(timeout)
        return message if isinstance(message, bytes) else json.loads(message)

    def utterance(self) -> tuple[dict, bytes, dict]:
        """Everything of the next one."""
        start, sound = self.hear(), []
        assert start["type"] == "start", start
        while isinstance(message := self.hear(), bytes):
            sound.append(message)
        return start, b"".join(sound), message


@pytest.fixture()
def talk(server):
    with Talk(server) as t:
        yield t


def bare(tts, text, **how) -> bytes:
    sound = np.concatenate(list(tts.live(**how).finish(text)))
    return np.rint(np.clip(sound, -1, 1) * 32767).astype("<i2").tobytes()


def test_greeting(talk):
    assert talk.ready["type"] == "ready" and talk.ready["sample_rate"] == 24000
    assert [v["id"] for v in talk.ready["voices"]] == ["mai-anh", "duc-tri", "kim-thanh", "adam"]


def test_words_in_sound_out(talk, tts):
    """Written fast enough, the pieces of a text sound exactly like the whole text."""
    for i in range(0, len(ANSWER), 3):
        talk.say("text", text=ANSWER[i : i + 3])
    talk.say("end")
    start, sound, end = talk.utterance()
    assert start == {"type": "start", "id": "1", "format": "pcm", "sample_rate": 24000, "voice": "mai-anh", "mood": "neutral"}
    ours, expected = (np.frombuffer(x, "<i2").astype(int) for x in (sound, bare(tts, ANSWER)))
    assert len(ours) == len(expected) and np.abs(ours - expected).max() < 200
    assert end == {"type": "end", "id": "1", "samples": len(ours), "seconds": round(len(ours) / 24000, 3)}


def test_sound_comes_before_the_text_is_complete(talk):
    talk.say("text", text=ANSWER[:60])
    assert talk.hear()["type"] == "start" and isinstance(talk.hear(), bytes)
    talk.say("text", text=ANSWER[60:], end=True)


def test_late_words(talk):
    """After "flush" what is there is said at once, and the sentence goes on when more words come."""
    needed: dict[bool, list[float]] = {False: [], True: []}
    for flush in (False, True) * 4:
        talk.say("text", text="Dạ, ")
        if flush:
            talk.say("flush")
        began = time.monotonic()
        assert talk.hear()["type"] == "start" and isinstance(talk.hear(), bytes)
        needed[flush].append(time.monotonic() - began)
        talk.say("text", text="để mình xem nhé. ", end=True)
        assert isinstance(talk.hear(), bytes)
        while isinstance(message := talk.hear(), bytes):
            pass
        assert message["type"] == "end"
    assert min(needed[True]) < min(needed[False]) - 0.1, needed


def test_several_utterances_keep_their_order(talk, tts):
    for voice, text in (("adam", "Một hai ba."), ("mai-anh", "Bốn năm sáu.")):
        talk.say("start", id=voice, voice=voice)
        talk.say("text", text=text, end=True)
    talk.say("text", text="Bảy tám chín.", end=True)
    found = [talk.utterance() for _ in range(3)]
    assert [(s["id"], s["voice"]) for s, _, _ in found] == [("adam", "adam"), ("mai-anh", "mai-anh"), ("3", "mai-anh")]
    lengths = [len(sound) for _, sound, _ in found]
    assert lengths == [len(bare(tts, t, voice=v)) for v, t in (("adam", "Một hai ba."), ("mai-anh", "Bốn năm sáu."), ("mai-anh", "Bảy tám chín."))]


def test_interruption(talk):
    """What has been heard is told, by the reports of the client; the rest is forgotten."""
    talk.say("text", text="Vâng ạ.", end=True)
    _, _, end = talk.utterance()
    talk.say("text", text=ANSWER, end=True)
    talk.utterance()
    talk.say("text", text="Câu sau nữa.", end=True)
    talk.utterance()
    talk.say("played", id="1", seconds=end["seconds"])
    talk.say("played", id="2", seconds=2.0)
    talk.say("cancel")
    answer = talk.hear()
    assert answer["type"] == "cancelled" and answer["id"] == "2" and answer["dropped"] == ["3"]
    assert ANSWER.startswith(answer["heard"]) and 8 < len(answer["heard"]) < 60
    talk.say("cancel")  # there is nothing left, and still an answer
    assert talk.hear() == {"type": "cancelled", "id": None, "heard": "", "dropped": []}
    talk.say("text", text="Vâng ạ.", end=True)
    start, sound, _ = talk.utterance()
    assert start["id"] == "4" and len(sound) == 2 * end["samples"]


def test_interruption_at_any_moment(talk):
    """Also just when a piece of sound has been sent, and although the text was never complete."""
    for i in range(150):
        talk.say("text", text="Xin chào các bạn. Hôm nay ")
        time.sleep(i % 30 / 1000)
        talk.say("cancel")
        while not isinstance(message := talk.hear(), dict) or message["type"] != "cancelled":
            pass
    talk.say("text", text="Vâng ạ.", end=True)
    assert talk.utterance()[2]["type"] == "end"


def test_an_id_can_be_a_number(talk):
    talk.say("start", id=7)
    talk.say("text", text=ANSWER, end=True)
    assert talk.utterance()[0]["id"] == "7"
    talk.say("played", id=7, seconds=3.0)
    talk.say("cancel")
    answer = talk.hear()
    assert answer["id"] == "7" and len(answer["heard"]) > 20


def test_not_too_many_wait(talk, server, until):
    """A client that only begins utterances cannot fill the memory."""
    talk.say("text", text="Xin chào ")  # this one is not complete, so the others have to wait
    assert talk.hear()["type"] == "start"
    for _ in range(150):
        talk.say("start")
    errors = [m for m in (talk.hear() for _ in range(3)) if isinstance(m, dict) and m["type"] == "error"]
    talk.say("cancel")
    while not isinstance(answer := talk.hear(), dict) or answer["type"] != "cancelled":
        if isinstance(answer, dict) and answer["type"] == "error":
            errors.append(answer)
    assert errors and all(e["code"] == "busy" and "100 utterances" in e["message"] for e in errors)
    talk.say("text", text="Vâng ạ.", end=True)
    assert talk.utterance()[2]["type"] == "end"


def test_interruption_by_the_clock(talk):
    talk.say("text", text=ANSWER, end=True)
    talk.utterance()
    time.sleep(1.0)
    talk.say("cancel")
    heard = talk.hear()["heard"]
    assert ANSWER.startswith(heard) and 4 < len(heard) < 40


def test_interruption_while_words_come(talk, server, until):
    talk.say("text", text=ANSWER[:70])
    assert talk.hear()["type"] == "start"
    talk.say("cancel")
    while isinstance(message := talk.hear(), bytes):
        pass
    assert message["type"] == "cancelled" and message["id"] == "1"
    assert until(lambda: not server.service.jobs._running)  # its thread is gone, although the text never ended
    talk.say("text", text="Vâng ạ.", end=True)
    assert talk.utterance()[0]["id"] == "2"


@pytest.mark.parametrize(("query", "start", "kind", "head"), [
    ("?format=mp3", {}, "mp3", b"\xff"), ("", {"format": "opus"}, "opus", b"OggS"), ("?format=mp3", {"format": "wav", "sample_rate": 16000}, "wav", b"RIFF"),
    ("?format=flac&voice=adam&mood=neutral&speed=1.2&pitch=-2", {}, "flac", b"fLaC")])
def test_settings(server, query, start, kind, head):
    with Talk(server, query) as t:
        if start:
            t.say("start", **start)
        t.say("text", text="Vâng ạ.", end=True)
        begin, sound, _ = t.utterance()
        assert begin["format"] == kind and sound.startswith(head) and begin["sample_rate"] == start.get("sample_rate", 24000)
        if "adam" in query:
            assert (begin["voice"], begin["mood"]) == ("adam", "neutral")


def test_moods(talk, moods):
    talk.say("start", mood=moods[0].vietnamese)
    talk.say("text", text="Vâng ạ.", end=True)
    talk.say("start", instructions=f"a {moods[-1].english} voice")
    talk.say("text", text="Vâng ạ.", end=True)
    assert [talk.utterance()[0]["mood"] for _ in range(2)] == [moods[0].id, moods[-1].id]


def test_for_telephones(talk):
    talk.say("start", format="mulaw")
    talk.say("text", text="Alo, tôi nghe đây.", end=True)
    start, sound, end = talk.utterance()
    assert start["sample_rate"] == 8000 and len(sound) == end["samples"] == round(8000 * end["seconds"])


@pytest.mark.parametrize(("message", "words"), [
    ("nonsense", "JSON object"), ("[1]", "JSON object"), ("{}", "JSON object"), ('{"type": "sing"}', "Unknown type"), ('{"type": "text", "text": 5}', "string"),
    ('{"type": "start", "voice": "nobody"}', "Unknown voice"), ('{"type": "start", "mood": "xyz"}', "no mood"), ('{"type": "start", "foo": 1}', "Unknown setting"),
    ('{"type": "start", "speed": 9}', "speed"), ('{"type": "start", "speed": "fast"}', "speed"), ('{"type": "start", "pitch": 11}', "pitch"),
    ('{"type": "start", "format": "midi"}', "format"), ('{"type": "start", "format": "opus", "sample_rate": 44100}', "opus"),
    (json.dumps({"type": "start", "instructions": "a" * 4097}), "4096 characters")])
def test_errors_leave_the_connection_open(talk, message, words):
    talk.socket.send(message)
    answer = talk.hear()
    assert answer["type"] == "error" and answer["code"] == "invalid_request" and words in answer["message"]
    talk.say("text", text="Vâng ạ.", end=True)
    assert talk.utterance()[2]["type"] == "end"


def test_nothing_to_say(talk):
    for text in ("", "  ", "\n"):
        talk.say("text", text=text)
    talk.say("end")
    talk.say("flush")
    talk.say("played", samples=5)
    talk.say("text", text="...", end=True)
    _, sound, end = talk.utterance()
    assert end["type"] == "end" and not sound


def test_an_utterance_without_end(talk):
    """A language model that repeats itself for ever is told so. What was said until then stays."""
    talk.say("text", text="a" * 20_001)
    messages = [talk.hear(), talk.hear()]
    assert {m["type"] for m in messages} == {"start", "error"} and any("20000 characters" in m.get("message", "") for m in messages)
    talk.say("cancel")
    assert talk.hear()["type"] == "cancelled"


def test_a_client_that_vanishes(server, until, caplog):
    """Its thread, its place and its words are gone, whatever it was doing, and nobody writes a stack trace about it."""
    for how in range(30):
        t = Talk(server)
        if how % 5:
            t.say("text", text=ANSWER, end=how % 5 > 1)
        if how % 5 in (1, 2):
            t.hear()
        if how % 5 == 4:
            t.say("cancel")
        # Without a goodbye, half of them with a reset. Only to close it would do nothing on Linux, as long as the other
        # thread of the client reads.
        if how % 2:
            t.socket.socket.setsockopt(socket.SOL_SOCKET, socket.SO_LINGER, struct.pack("hh" if os.name == "nt" else "ii", 1, 0))
        t.socket.socket.shutdown(socket.SHUT_RDWR)
        t.socket.socket.close()
    until(lambda: server.health()["conversations"] == 0 and not server.service.jobs._running)
    assert (server.health()["conversations"], [job.thread.name for job in server.service.jobs._running]) == (0, [])
    assert not [r for r in caplog.records if r.name.startswith(("uvicorn", "vivut")) and r.levelname == "ERROR"]


def test_limit_of_connections(serve):
    with serve(conversations=2) as server, Talk(server), Talk(server):
        with pytest.raises(ConnectionClosed) as e:
            Talk(server)
        assert e.value.rcvd.code == 1013


def test_who_says_nothing_makes_room(serve, monkeypatch):
    """The places are for those who talk. Somebody who is being spoken to is not silent."""
    from vivut.server import conversation

    monkeypatch.setattr(conversation, "OUSTED", 0.5)
    with serve(conversations=2) as server, Talk(server) as quiet, Talk(server) as busy:
        busy.say("text", text=ANSWER, end=True)
        busy.utterance()  # some seconds of speech, which take a while to be heard
        time.sleep(0.8)
        with Talk(server) as late:
            with pytest.raises(ConnectionClosed) as e:
                quiet.hear()
            assert e.value.rcvd.code == 1013 and "need this place" in e.value.rcvd.reason
            for talk in (late, busy):
                talk.say("text", text="Vâng ạ.", end=True)
                assert talk.utterance()[2]["type"] == "end"


def test_silence_has_an_end(serve, until, monkeypatch):
    from vivut.server import conversation

    monkeypatch.setattr(conversation, "SILENT", 0.6)
    with serve() as server, Talk(server) as talk:
        for _ in range(4):
            time.sleep(0.3)
            talk.say("flush")
        with pytest.raises(ConnectionClosed):
            talk.hear()
        assert until(lambda: server.health()["conversations"] == 0)


def test_who_may_come(serve):
    with serve(api_key="geheim") as server:
        for query in ("?key=geheim", "?api_key=geheim"):
            with Talk(server, query):
                pass
        with Talk(server, additional_headers={"authorization": "Bearer geheim"}):
            pass
        for query in ("", "?key=falsch"):
            with pytest.raises(InvalidStatus) as e:
                Talk(server, query)
            assert e.value.response.status_code == 403
    with serve() as server, pytest.raises(InvalidStatus):  # a page of another site
        Talk(server, origin="https://example.com")
    with serve(cors=("https://example.com",)) as server, Talk(server, origin="https://example.com"):
        pass
