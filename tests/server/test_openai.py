"""POST /v1/audio/speech and GET /v1/models, as OpenAI describes them."""
from __future__ import annotations

import base64
import http.client
import io
import json
import wave

import numpy as np
import pytest
import soundfile

TEXT = "Xin chào quý khách, đơn hàng 1234 sẽ được giao lúc 9 giờ sáng mai."
ASK = {"model": "gpt-4o-mini-tts", "voice": "nova", "input": TEXT}
TYPES = {"mp3": "audio/mpeg", "opus": "audio/opus", "aac": "audio/aac", "flac": "audio/flac", "wav": "audio/wav", "pcm": "audio/pcm"}


def speak(server, **more):
    answer = server.ask("/v1/audio/speech", {**ASK, **more})
    assert answer.status == 200, answer.body
    return answer


def samples(server, **more) -> np.ndarray:
    return np.frombuffer(speak(server, response_format="pcm", **more).body, "<i2").astype(np.float32) / 32767


@pytest.fixture(scope="module")
def expected(tts):
    """What the package itself says."""
    return np.concatenate(list(tts.live(voice="mai-anh").finish(TEXT)))


@pytest.mark.parametrize("text", ["a [nghỉ 3600000ms]", "[nghỉ 3600000ms] a", "[nghỉ 999999999ms]", "a [nghỉ 99999999999999ms]", "a [nghỉ 3600000ms] a"])
def test_a_pause_lasts_ten_seconds_at_most(server, text):
    """Wherever it stands. In the middle the package may not take such a tag for a pause at all."""
    answer = server.ask("/v1/audio/speech", {"model": "tts-1", "voice": "nova", "input": text, "response_format": "pcm"})
    assert answer.status == 200 and len(answer.body) / 48000 < 12


def test_the_sound_is_that_of_the_package(server, tts, expected):
    assert np.array_equal(samples(server), np.rint(expected * 32767).astype("<i2").astype(np.float32) / 32767)
    assert np.abs(expected - tts.speak(TEXT, voice="mai-anh").samples).max() < 0.02  # in other pieces, so rounded in another way


@pytest.mark.parametrize("kind", ["mp3", "opus", "flac", "wav"])
def test_formats(server, expected, kind):
    answer = speak(server, response_format=kind)
    assert answer.headers["content-type"] == TYPES[kind]
    sound, rate = soundfile.read(io.BytesIO(answer.body))
    assert len(sound) / rate == pytest.approx(len(expected) / 24000, abs=0.1)


def test_mp3_is_the_usual_format(server):
    answer = speak(server)
    assert answer.headers["content-type"] == "audio/mpeg" and answer.body[0] == 0xFF
    assert speak(server, response_format=None, speed=None, instructions=None, stream_format=None).body == answer.body


def test_aac(server):
    pytest.importorskip("av")
    answer = speak(server, response_format="aac")
    assert answer.headers["content-type"] == "audio/aac" and answer.body[:2] == b"\xff\xf1"


def test_aac_says_what_is_missing(server, monkeypatch):
    import sys

    monkeypatch.setitem(sys.modules, "av", None)
    answer = server.ask("/v1/audio/speech", {**ASK, "response_format": "aac"})
    assert answer.status == 400 and "vivut[aac]" in answer.json["error"]["message"] and answer.json["error"]["param"] == "response_format"


def test_a_stream_begins_with_the_first_sound(server):
    """The bytes come in several parts, and the first of them long before the last."""
    connection = http.client.HTTPConnection("127.0.0.1", server.port, timeout=30)
    body = json.dumps({**ASK, "input": " ".join([TEXT] * 25), "response_format": "mp3"}).encode()
    connection.request("POST", "/v1/audio/speech", body, {"content-type": "application/json"})
    answer = connection.getresponse()
    assert answer.getheader("transfer-encoding") == "chunked"
    first = answer.read1(1 << 20)
    assert 500 < len(first) and server.health()["speaking"] == 1  # it is still being made
    assert len(answer.read()) > 10 * len(first)
    connection.close()


def test_events(server, expected):
    answer = speak(server, stream_format="sse", response_format="pcm")
    assert answer.headers["content-type"].startswith("text/event-stream")
    events = [json.loads(part.removeprefix("data: ")) for part in answer.body.decode().split("\n\n") if part]
    *deltas, done = events
    assert all(set(e) == {"type", "audio"} and e["type"] == "speech.audio.delta" for e in deltas) and len(deltas) > 1
    assert b"".join(base64.b64decode(e["audio"]) for e in deltas) == speak(server, response_format="pcm").body
    usage = done["usage"]
    assert done["type"] == "speech.audio.done" and set(done) == {"type", "usage"}
    assert usage["total_tokens"] == usage["input_tokens"] + usage["output_tokens"] and usage["output_tokens"] == pytest.approx(20 * len(expected) / 24000, abs=1)


def test_moods(server, moods):
    first, last = moods[0], moods[-1]
    by_words = speak(server, instructions=f"Speak in a {first.english} tone.")
    assert by_words.headers["x-vivut-mood"] == first.id and by_words.body == speak(server, mood=first.vietnamese).body != speak(server).body
    assert speak(server, instructions=first.english, mood=last.vietnamese).body == speak(server, mood=last.id).body


def test_voice_and_speed(server, expected):
    assert speak(server, voice={"id": "duc-tri"}).headers["x-vivut-voice"] == "duc-tri"
    assert len(speak(server, instructions="very slowly", response_format="pcm").body) > 1.2 * len(speak(server, response_format="pcm").body)
    for speed in (0.25, 0.5, 1.5, 4.0):
        assert len(samples(server, speed=speed)) == pytest.approx(len(expected) / speed, rel=0.25)


@pytest.mark.parametrize(("change", "status", "param", "code"), [
    ({"input": None}, 400, "input", "missing_required_parameter"), ({"model": None}, 400, "model", "missing_required_parameter"),
    ({"voice": None}, 400, "voice", "missing_required_parameter"), ({"voice": {}}, 400, "id", "missing_required_parameter"),
    ({"input": ""}, 400, "input", "empty_string"), ({"input": "a" * 4097}, 400, "input", "string_above_max_length"),
    ({"input": 5}, 400, "input", "invalid_type"), ({"input": "你好，今天天气很好"}, 400, "input", "unsupported_language"),
    ({"model": "whisper-1"}, 404, "model", "model_not_found"), ({"voice": "nobody"}, 400, "voice", "invalid_value"),
    ({"voice": ["nova"]}, 400, "voice", "invalid_type"), ({"response_format": "ogg"}, 400, "response_format", "invalid_value"),
    ({"speed": 0.2}, 400, "speed", "decimal_below_min_value"), ({"speed": 4.1}, 400, "speed", "decimal_above_max_value"),
    ({"speed": "fast"}, 400, "speed", "invalid_type"), ({"speed": True}, 400, "speed", "invalid_type"),
    ({"stream_format": "xyz"}, 400, "stream_format", "invalid_value"), ({"mood": "xyz"}, 400, "mood", "invalid_value"),
    ({"language": "vi"}, 400, "language", "unknown_parameter"),
])
def test_errors(server, change, status, param, code):
    answer = server.ask("/v1/audio/speech", {k: v for k, v in {**ASK, **change}.items() if v is not None})
    error = answer.json["error"]
    assert answer.status == status and set(error) == {"message", "type", "param", "code"}
    assert (error["type"], error["param"], error["code"]) == ("invalid_request_error", param, code)
    assert answer.headers["x-request-id"].startswith("req_")


@pytest.mark.parametrize("body", [b"", b"nonsense", b"[1]", b"5", b'{"input": "a"', b"[" * 100_000, b'{"a":' * 50_000])
def test_what_is_no_json(server, body):
    answer = server.ask("/v1/audio/speech", body)
    assert answer.status == 400 and answer.json["error"]["code"] == "invalid_json"


def test_a_body_in_another_code_page(server):
    """curl on Windows sends Vietnamese like this."""
    answer = server.ask("/v1/audio/speech", '{"input": "Xin chào"}'.encode("cp1258"))
    assert answer.status == 400 and "UTF-8" in answer.json["error"]["message"]


@pytest.mark.parametrize("text", ["...", "👍", "?!", " \n\t ", "\u200b", "\x00\x07", "a\\ud83d", "a", "1" * 200, "ạ" * 300, "Xin\u0000chào", "[vui]", "[nghỉ 1s]", "`" * 50])
def test_strange_texts_are_answered(server, text):
    body = b'{"model": "tts-1", "voice": "nova", "response_format": "pcm", "input": %s}' % json.dumps(text).replace("\\\\ud83d", "\\ud83d").encode()
    answer = server.ask("/v1/audio/speech", body)
    assert answer.status == 200 and len(answer.body) >= 4800


def test_models(server):
    listed = server.ask("/v1/models").json
    names = [m["id"] for m in listed["data"]]
    assert listed["object"] == "list" and names[0] == listed["first_id"] == "vivut-1.0" and names[-1] == listed["last_id"] and not listed["has_more"]
    assert {"tts-1", "tts-1-hd", "gpt-4o-mini-tts"} <= set(names)
    assert all(m["object"] == "model" and isinstance(m["created"], int) and m["owned_by"] == "vivut" and m["shutdown_date"] is None for m in listed["data"])
    page = server.ask("/v1/models?limit=2").json
    assert page["has_more"] and [m["id"] for m in page["data"]] == names[:2]
    rest = server.ask(f"/v1/models?after={page['last_id']}").json
    assert [m["id"] for m in rest["data"]] == names[2:]
    assert [m["id"] for m in server.ask("/v1/models?order=asc").json["data"]] == names[::-1]
    assert server.ask("/v1/models/tts-1").json["id"] == "tts-1" and server.ask("/v1/models/whisper-1").status == 404
    for query in ("limit=0", "limit=x", "order=up", "after=nothing"):
        assert server.ask(f"/v1/models?{query}").status == 400


def test_voices_for_programs_with_a_menu(server):
    voices = server.ask("/v1/audio/voices").json["voices"]
    assert [v["id"] for v in voices] == ["mai-anh", "duc-tri", "kim-thanh", "adam"] and all(v["name"] for v in voices)


def test_the_length_of_a_wav_stream_is_unknown(server):
    """As with OpenAI: 0xFFFFFFFF. The wave module of Python and others read it."""
    data = speak(server, response_format="wav").body
    assert data[40:44] == b"\xff" * 4
    with wave.open(io.BytesIO(data)) as w:
        assert w.getframerate() == 24000 and len(w.readframes(1 << 30)) == len(data) - 44
