"""The server with ViVút Pro. A tiny model with random weights babbles here: what counts is what the server makes of it."""
from __future__ import annotations

import json
import re
import wave
from io import BytesIO

import numpy as np
import pytest

from vivut import ViVut

websockets = pytest.importorskip("websockets.sync.client")

TEXT = "Chào bạn, hẹn 5 giờ chiều nhé. See you at the station at 5 pm!"
ASK = {"model": "gpt-4o-mini-tts", "voice": "nova", "input": TEXT, "response_format": "pcm"}


@pytest.fixture(scope="module")
def babbler(tiny_pro):
    return ViVut(model=tiny_pro)


@pytest.fixture(scope="module")
def pro_server(serve, babbler):
    with serve(babbler) as running:
        yield running


def pcm(server, **more):
    answer = server.ask("/v1/audio/speech", {**ASK, **more})
    assert answer.status == 200, answer.body
    return answer


def test_it_says_which_model_it_is(pro_server):
    assert pro_server.health()["model"] == "vivut-pro-1.0"
    assert pro_server.ask("/v1/models").json["first_id"] == "vivut-pro-1.0" and pro_server.ask("/v1/models/vivut-pro-1.0").status == 200
    assert pro_server.ask("/v1beta/models").json["models"][0]["displayName"] == "ViVut-Pro-1.0"
    assert [v["id"] for v in pro_server.ask("/v1/audio/voices").json["voices"]] == ["bao-trang", "tien-dat"]


def test_names_of_other_services_have_a_voice_of_their_sex(pro_server):
    for name, voice in (("nova", "bao-trang"), ("coral", "bao-trang"), ("ash", "tien-dat"), ("Bảo Trang", "bao-trang"), ("tien-dat", "tien-dat")):
        assert pcm(pro_server, voice=name).headers["x-vivut-voice"] == voice
    answer = pro_server.ask("/v1/audio/speech", {**ASK, "voice": "mai-anh"})
    assert answer.status == 400 and "'bao-trang', 'tien-dat'" in answer.json["error"]["message"]


def test_wishes(pro_server, babbler):
    first = pcm(pro_server, seed=3)
    assert first.body == pcm(pro_server, seed=3).body != pcm(pro_server).body and first.headers["x-vivut-mood"] == "neutral"
    expected = np.concatenate(list(babbler.live(voice="bao-trang", seed=3).finish(TEXT)))
    assert np.array_equal(np.frombuffer(first.body, "<i2"), np.rint(np.clip(expected, -1, 1) * 32767).astype("<i2"))
    assert pcm(pro_server, seed=3, pace=2).body != first.body != pcm(pro_server, seed=3, liveliness=-3.0).body


def test_moods_and_sounds_as_with_the_light_edition(pro_server, babbler):
    usual = pcm(pro_server, seed=3)
    happy = pcm(pro_server, seed=3, mood="vui")
    assert happy.headers["x-vivut-mood"] == "vui" and happy.body != usual.body
    assert pcm(pro_server, seed=3, instructions="Speak in a cheerful tone.").body == happy.body == pcm(pro_server, seed=3, input=f"[vui] {TEXT}").body
    assert len(pcm(pro_server, seed=3, input=f"[cười] {TEXT}").body) > len(usual.body) + 2 * 2400
    assert pro_server.ask("/v1/audio/voices").json["voices"][0]["moods"] == list(babbler.voices[0].moods)


@pytest.mark.parametrize(("change", "param", "told"), [
    ({"pace": 9}, "pace", "from -3 to 3"), ({"liveliness": "a lot"}, "liveliness", "expected a decimal, but got a string"), ({"seed": 1.5}, "seed", "expected an integer"),
    ({"seed": -2}, "seed", "0 or more"), ({"mood": "hungry"}, "mood", "hungry"), ({"pace": True}, "pace", "but got a boolean"),
])
def test_wrong_wishes(pro_server, change, param, told):
    answer = pro_server.ask("/v1/audio/speech", {**ASK, **change})
    error = answer.json["error"]
    assert answer.status == 400 and error["param"] == param and told in error["message"]


def test_the_light_edition_refuses_them(server):
    answer = server.ask("/v1/audio/speech", {**ASK, "pace": 1})
    assert answer.status == 400 and answer.json["error"]["param"] == "pace" and "Only ViVút Pro has a pace" in answer.json["error"]["message"]
    assert server.ask("/v1/audio/speech", {**ASK, "pace": 0, "seed": 5}).status == 200


def test_both_languages(pro_server):
    ask = {"input": {"text": "See you at 5 pm."}, "voice": {"languageCode": "en-US", "ssmlGender": "MALE"}, "audioConfig": {"audioEncoding": "LINEAR16"}}
    answer = pro_server.ask("/v1/text:synthesize", ask)
    assert answer.status == 200 and answer.headers["x-vivut-voice"] == "tien-dat"
    answer = pro_server.ask("/v1/text:synthesize", {**ask, "voice": {"languageCode": "fr-FR"}})
    assert answer.status == 400 and "ViVút Pro speaks Vietnamese and English" in answer.json["error"]["message"]
    assert pro_server.ask("/v1/normalize", {"text": "I need 2 tickets"}).json["normalized"] == "I need two tickets"


def test_ssml_and_dialogues(pro_server):
    ssml = "<speak>Chào bạn.<break time='1s'/><voice name='tien-dat'>Vâng ạ.</voice><prosody rate='slow' pitch='+2st'>Từ từ thôi.</prosody></speak>"
    ask = {"input": {"ssml": ssml}, "voice": {"languageCode": "vi-VN"}, "audioConfig": {"audioEncoding": "LINEAR16"}}
    import base64

    sound = base64.b64decode(pro_server.ask("/v1/text:synthesize", ask).json["audioContent"])
    with wave.open(BytesIO(sound)) as f:
        assert f.getnframes() / f.getframerate() > 1.5


def test_a_conversation(pro_server):
    with websockets.connect(f"{pro_server.ws}/v1/stream?voice=tien-dat&seed=4") as talk:
        ready = json.loads(talk.recv(10))
        assert ready["model"] == "vivut-pro-1.0" and [v["id"] for v in ready["voices"]] == ["bao-trang", "tien-dat"]
        for word in TEXT.split(" "):
            talk.send(json.dumps({"type": "text", "text": f"{word} "}))
        talk.send(json.dumps({"type": "end"}))
        start, sound = json.loads(talk.recv(10)), b""
        while isinstance(message := talk.recv(20), bytes):
            sound += message
        end = json.loads(message)
        assert start["voice"] == "tien-dat" and end["type"] == "end" and len(sound) == 2 * end["samples"] > 48_000
        talk.send(json.dumps({"type": "start", "pace": 7}))
        assert "pace must be a number from -3 to 3" in json.loads(talk.recv(10))["message"]
        talk.send(json.dumps({"type": "start", "pace": 1, "liveliness": -1, "seed": 9}))
        talk.send(json.dumps({"type": "text", "text": "Xong rồi.", "end": True}))
        assert json.loads(talk.recv(10))["type"] == "start"


def test_the_page_and_the_description(pro_server, server):
    page = pro_server.ask("/?lang=en").body.decode()
    data = json.loads(re.search(r'<script type="application/json" id="data">(.*?)</script>', page)[1])
    assert "nova" in data["voices"][0]["names"][0] and "ash" in data["voices"][1]["names"][0]
    assert "mai-anh" not in page and "ViVút Pro reads Vietnamese, English" in page and "ViVút reads Vietnamese only" not in page
    light = server.ask("/?lang=en").body.decode()
    assert "ViVút reads Vietnamese only" in light and "ViVút Pro" not in light
    speech = pro_server.ask("/openapi.json").json["paths"]["/v1/audio/speech"]["post"]["requestBody"]["content"]["application/json"]["schema"]
    assert {"pace", "liveliness", "seed"} <= set(speech["properties"]) and "mood" in speech["properties"]
    speech = server.ask("/openapi.json").json["paths"]["/v1/audio/speech"]["post"]["requestBody"]["content"]["application/json"]["schema"]
    assert "pace" not in speech["properties"] and "mood" in speech["properties"]


def test_settings(tiny_pro, monkeypatch):
    from vivut.server import Settings
    from vivut.server.cli import _parser, _voice

    assert Settings.read({"VIVUT_EDITION": "pro"}).edition == "pro" and Settings().edition == ""
    with pytest.raises(ValueError, match="VIVUT_EDITION.*light, pro"):
        Settings(edition="max")
    args = vars(_parser(Settings()).parse_args(["--edition", "pro", "--voice", "gia-huy"]))
    assert args["edition"] == "pro"
    assert _voice(Settings(model=str(tiny_pro), voice="tien-dat")).voice.id == "tien-dat"
    assert Settings.read(Settings(edition="pro", port=1).environment()) == Settings(edition="pro", port=1)
