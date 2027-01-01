"""Requests that nobody would write on purpose. Every one gets an answer in time: sound, or an error that says why."""
from __future__ import annotations

import copy
import itertools
import json
import random
import socket
import time
from concurrent.futures import ThreadPoolExecutor

import pytest
from conftest import until

from vivut.server.errors import Refused
from vivut.server.google_common import dialogue, our_tags, split_prompt
from vivut.server.manner import understand
from vivut.server.names import Names, is_speech_model, mood_id
from vivut.server.speaker import check_script, moments_of
from vivut.server.ssml import BadSsml, Line, pitch_of, rate_of, read_ssml, say_as, seconds, volume_of

SEED = 20261224
SAID = {"model": "tts-1", "voice": "nova", "input": "Xin chào.", "response_format": "pcm", "speed": 1, "instructions": "vui"}
CLOUD = {"input": {"ssml": "<speak>Một <break time='1s'/> <prosody rate='slow'>hai</prosody> <say-as interpret-as='date' format='dmy'>1-2-2026</say-as></speak>"},
         "voice": {"languageCode": "vi-VN", "name": "vi-VN-Wavenet-A"}, "audioConfig": {"audioEncoding": "MP3", "pitch": 1, "speakingRate": 1.1}}
TURNS = {"input": {"prompt": "vui", "multiSpeakerMarkup": {"turns": [{"speaker": "A", "text": "Chào anh."}, {"speaker": "B", "text": "<laugh> Chào."}]}},
         "voice": {"languageCode": "vi-VN", "modelName": "gemini-2.5-flash-tts", "multiSpeakerVoiceConfig": {
             "speakerVoiceConfigs": [{"speakerAlias": "A", "speakerId": "Kore"}, {"speakerAlias": "B", "speakerId": "Puck"}]}}, "audioConfig": {"audioEncoding": "MP3"}}
CONTENT = {"contents": [{"role": "user", "parts": [{"text": "Joe: Chào.\nJane: <laugh> Ừ.", "speechMetadata": {"style": "vui"}}]}],
           "generationConfig": {"responseModalities": ["AUDIO"], "speechConfig": {"voiceConfig": {"voice": "Kore"}}, "responseFormat": {"audio": {"mimeType": "AUDIO_L16"}}}}
INTERACTION = {"model": "vivut-1.0", "input": [{"type": "user_input", "content": [{"type": "text", "text": "Chào."}]}], "response_format": {"type": "audio"},
               "generation_config": {"speech_config": [{"voice": "Kore"}]}}
ASKED = [("/v1/audio/speech", SAID), ("/v1beta1/text:synthesize", TURNS), ("/v1beta1/text:synthesize", CLOUD), ("/v1/text:synthesize", CLOUD), ("/v1beta/models/vivut-1.0:generateContent", CONTENT),
         ("/v1beta/models/gemini-2.5-flash-preview-tts:streamGenerateContent", CONTENT), ("/v1beta/interactions", INTERACTION), ("/v1/normalize", {"text": "Giá 5tr"})]
ODD = [None, True, False, 0, -1, 1e308, 10**40, 0.1, "", " ", "\x00", "\ud800", "\u202e\u0301\u0301", "👨‍👩‍👧‍👦", "NaN", "a" * 300, "1" * 150, "<", "<speak>", "[vui", "[nghỉ 9999999s]",
       "𝕏" * 50, "ạ̣̣̣", "%s%n{}", "../../etc/passwd", [], {}, [[]], {"id": 1}, {"text": None}, [None], "\\", "`" * 99, "🇻🇳" * 40, "ﷺ" * 20, "-" * 400, "1/0", "9" * 40 + "%"]


def places(value, path=()):
    """All places in a request where something could stand instead."""
    yield path
    for key, inner in value.items() if isinstance(value, dict) else enumerate(value) if isinstance(value, list) else ():
        yield from places(inner, (*path, key))


def spoiled(body, chance: random.Random):
    body = copy.deepcopy(body)
    for _ in range(chance.randint(1, 3)):
        path = chance.choice([p for p in places(body) if p])
        holder = body
        for key in path[:-1]:
            holder = holder[key]
        what = chance.random()
        if what < 0.7:
            holder[path[-1]] = copy.deepcopy(chance.choice(ODD))
        elif what < 0.85 and isinstance(holder, dict):
            del holder[path[-1]]
            if not holder and holder is body:
                return body
        elif isinstance(holder[path[-1]], str) and len(holder[path[-1]]) > 1:
            text = list(holder[path[-1]])
            text[chance.randrange(len(text))] = chance.choice("<>&\"'{}[]\x01ạ/ \n")
            holder[path[-1]] = "".join(text)
        else:
            holder[path[-1]] = [holder[path[-1]]] * 3
    return body


def test_spoiled_requests(server):
    chance = random.Random(SEED)
    asked = [(path, spoiled(body, chance)) for _ in range(120) for path, body in ASKED]

    def ask(which) -> tuple[int, float, object]:
        path, body = which
        began = time.monotonic()
        answer = server.ask(path, json.dumps(body).encode())
        if answer.status != 200:
            error = answer.json["error"]  # always the form of the interface, always with words
            assert error["message"], which
        return answer.status, time.monotonic() - began, which

    with ThreadPoolExecutor(8) as pool:
        results = list(pool.map(ask, asked))
    statuses = [status for status, _, _ in results]
    assert set(statuses) <= {200, 400, 404}, [r for r in results if r[0] not in (200, 400, 404)][:3]
    assert 100 < statuses.count(200) < len(statuses) - 100  # both kinds are there
    slowest = max(results, key=lambda r: r[1])
    assert slowest[1] < 45, slowest  # generous, since the computer may be slow and busy
    assert until(lambda: server.health()["speaking"] == 0)  # an answer is there a moment before its work has ended


@pytest.mark.parametrize("data", [
    b"\r\n\r\n", b"GET\r\n\r\n", b"\x16\x03\x01\x02\x00\x01\x00\x01\xfc\x03\x03", b"POST /v1/audio/speech HTTP/1.1\r\nHost: localhost\r\nContent-Length: -5\r\n\r\n",
    b"POST /v1/audio/speech HTTP/1.1\r\nHost: localhost\r\nTransfer-Encoding: chunked\r\n\r\nzz\r\n", b"GET / HTTP/9.9\r\nHost: localhost\r\n\r\n",
    b"GET /%00%ff%zz?%=&& HTTP/1.1\r\nHost: localhost\r\n\r\n", b"GET / HTTP/1.1\r\nHost: localhost\r\n" + b"A: b\r\n" * 20_000 + b"\r\n", b"X" * 200_000])
def test_what_is_no_http(server, data):
    with socket.create_connection(("127.0.0.1", server.port), timeout=5) as s:
        try:
            s.sendall(data)
            s.shutdown(socket.SHUT_WR)
            while s.recv(4096):
                pass
        except OSError:
            pass  # hanging up is an answer, too
    assert server.health()["status"] == "ok"


@pytest.mark.parametrize("path", ["/" + "a" * 5000, "/v1/models/" + "%2F" * 100, "/v1beta/models/x:y:z", "/v1beta/models/:generateContent", "/v1//audio/speech", "/v1/audio/speech/",
                                  "/..%2f..%2fetc/passwd", "/%F0%9F%98%80", "/v1/models/%00", "/?lang=" + "x" * 3000])
def test_strange_addresses(server, path):
    for method, body in (("GET", None), ("POST", {}), ("PUT", {}), ("DELETE", None)):
        assert server.ask(path, body, method).status in (200, 307, 400, 404, 405, 414, 431)


def test_a_spoiled_conversation(server):
    from test_conversation import Talk

    chance = random.Random(SEED)
    kinds = ["text", "end", "flush", "cancel", "played", "start"]
    with Talk(server) as talk:
        for _ in range(400):
            message = {"type": chance.choice(kinds), **{chance.choice(["text", "id", "samples", "seconds", "voice", "speed", "pitch", "format", "end", "mood"]):
                                                        copy.deepcopy(chance.choice([*ODD, "Xin chào. ", "mai-anh", "mp3", 24000])) for _ in range(chance.randint(0, 3))}}
            talk.socket.send(json.dumps(message))
        talk.say("cancel")
        talk.say("start", id="last", voice="adam", mood="neutral")
        talk.say("text", text="Vâng ạ.", end=True)
        seen = []
        while not (isinstance(message := talk.hear(30), dict) and message["type"] == "end" and message["id"] == "last"):
            seen.append(message if isinstance(message, bytes) else message["type"])
        assert "cancelled" in seen and "error" in seen
    assert server.health()["status"] == "ok"


UNITS = ["a", "1", "ạ", " ", "\n", "\t", "\u0301", ".", ". ", "!", ":", "-", "+", "/", "|", "*", "\"", "(", "[", "]", "[]", "<", "<a>", "&", "1/", "1.", "1:", "1 ", "a.", " a", "Joe", "Joe:", "Joe: ",
         "\nJoe", "\nJoe ", ". Joe", "say ", "đọc ", "not ", "don't ", "very ", "not very ", "sad ", "cực kỳ ", "chậm ", "vui ", "<laugh>", "[laugh", "[a b] ", "[nghỉ 1ms]", "[nghỉ 1ms", " [nghỉ 1ms] ", "-tts", "-"]


def test_no_text_takes_long(tts):
    """These read texts while all others wait. A pattern that tries everything would need minutes for some of them."""
    names = Names(tts.voices)
    line = Line("", names.voices[0])
    readers = {
        "understand": understand, "our_tags": our_tags, "split_prompt": split_prompt, "check_script": check_script, "find": names.find, "seconds": seconds,
        "is_speech_model": is_speech_model, "is_speech_model gpt-": lambda t: is_speech_model("gpt-" + t), "mood_id": mood_id,
        "rate_of": rate_of, "volume_of": volume_of, "pitch_of": pitch_of, "dialogue": lambda t: dialogue(t, ["Joe", "Joe Jane"]),
        "moments_of": lambda t: list(moments_of(line._replace(text=t, marks=((0, "a"), (len(t) // 2, "b"), (len(t), "c"))), (), 0)),
        "read_ssml": lambda t: read_ssml("<speak>" + t.replace("&", "&amp;").replace("<", "&lt;") + "</speak>", names, line),
        "an attribute": lambda t: read_ssml(f"<speak><break time={json.dumps(t.translate({34: 39, 38: 43, 60: 43}))}/></speak>", names, line),
        "sentences": lambda t: read_ssml("<speak>" + "<s>a</s>" * (len(t) // 8) + "</speak>", names, line),
        **{f"say-as {kind}": lambda t, kind=kind: say_as(t, kind, "hms") for kind in (
            "cardinal", "ordinal", "characters", "fraction", "date", "time", "duration", "telephone", "unit", "currency")},
    }
    slowest = []
    for (name, read), unit, end in itertools.product(readers.items(), UNITS, ("", "!")):
        text = (unit * 20_000)[:20_000] + end
        began = time.process_time()
        try:
            read(text)
        except (Refused, BadSsml):
            pass
        slowest.append((time.process_time() - began, name, unit + "..." + end))
    assert max(slowest)[0] < 0.5, sorted(slowest)[-5:]


def test_many_parts_are_read_while_others_are_served(server):
    """Thousands of parts, each with the same long instruction, or thousands of speakers."""
    many = {"contents": [{"parts": [{"text": "Xin chào."}, *[{"text": "", "speechMetadata": {"style": "vui"}}] * 9000]}],
            "systemInstruction": {"parts": [{"text": "not " * 1000}]}, "generationConfig": {"responseModalities": ["AUDIO"]}}
    turns = {"input": {"prompt": "not " * 1000, "multiSpeakerMarkup": {"turns": [{"speaker": "A", "text": "."}] * 4000}},
             "voice": {"languageCode": "vi-VN", "modelName": "gemini-2.5-flash-tts",
                       "multiSpeakerVoiceConfig": {"speakerVoiceConfigs": [{"speakerAlias": "A", "speakerId": "Kore"}]}}}
    longest = []
    with ThreadPoolExecutor(2) as pool:
        answers = [pool.submit(server.ask, "/v1beta/models/vivut-1.0:generateContent", many), pool.submit(server.ask, "/v1beta1/text:synthesize", turns)]
        while not all(a.done() for a in answers):
            began = time.monotonic()
            server.health()
            longest.append(time.monotonic() - began)
    assert answers[0].result().status == 200 and max(longest) < 2, (max(longest), answers[1].result().body[:200])
    crowd = [{"speakerAlias": f"A{i}", "speakerId": "Kore"} for i in range(9)]
    turns["voice"]["multiSpeakerVoiceConfig"]["speakerVoiceConfigs"] = crowd
    assert server.ask("/v1beta1/text:synthesize", turns).status == 400


def test_nobody_writes_into_the_log(server, caplog):
    caplog.set_level("INFO", "vivut.server")
    assert server.ask("/v1/a%0A10:00:00%20GET%20/admin%20200%1b%5B2J%C3%BA").status == 404
    mine = lambda: [r.getMessage() for r in caplog.records if r.name == "vivut.server"]  # noqa: E731
    for _ in range(500):  # the line is written when the answer has gone
        if mine():
            break
        time.sleep(0.01)
    (line,) = mine()
    assert line.startswith("GET /v1/a%0A10:00:00%20GET%20/admin%20200%1b%5B2J%C3%BA 404 ") and line.isprintable()
