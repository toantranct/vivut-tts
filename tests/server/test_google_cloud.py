"""text:synthesize and voices of Google Cloud Text-to-Speech, v1 and v1beta1."""
from __future__ import annotations

import base64
import io
import wave

import numpy as np
import pytest
import soundfile

ASK = {"input": {"text": "Xin chào Việt Nam."}, "voice": {"languageCode": "vi-VN", "name": "vi-VN-Wavenet-A"}, "audioConfig": {"audioEncoding": "LINEAR16"}}


def ask(server, version="v1", **more):
    body = {k: {**ASK.get(k, {}), **v} if isinstance(v, dict) and k != "input" else v for k, v in {**ASK, **more}.items()}
    return server.ask(f"/{version}/text:synthesize", body)


def sound(server, **more):
    answer = ask(server, **more)
    assert answer.status == 200, answer.body
    return base64.b64decode(answer.json["audioContent"])


def seconds(data: bytes) -> float:
    with wave.open(io.BytesIO(data)) as w:
        return w.getnframes() / w.getframerate()


def pitch(data: bytes) -> float:
    """The middle of the pitch of a voice in Hz, by its waves."""
    x = np.frombuffer(data[44:], "<i2").astype(np.float64)
    out = []
    for i in range(0, len(x) - 1200, 600):
        part = x[i : i + 1200] - x[i : i + 1200].mean()
        c = np.correlate(part, part, "full")[1199:]
        k = 48 + int(np.argmax(c[48:400]))
        if c[0] > 1e8 and c[k] > 0.6 * c[0]:
            out.append(24000 / k)
    return float(np.median(out))


@pytest.mark.parametrize(("encoding", "head", "rate"), [
    ("LINEAR16", b"RIFF", 24000), ("MP3", b"\xff", 24000), ("OGG_OPUS", b"OggS", 24000), ("MULAW", b"RIFF", 24000), ("ALAW", b"RIFF", 24000),
    ("LINEAR16", b"RIFF", 8000), ("MP3", b"\xff", 44100), ("OGG_OPUS", b"OggS", 16000), ("MULAW", b"RIFF", 8000), (2, b"\xff", 24000)])
def test_encodings(server, encoding, head, rate):
    data = sound(server, audioConfig={"audioEncoding": encoding, "sampleRateHertz": rate})
    assert data.startswith(head)
    x, found = soundfile.read(io.BytesIO(data))
    assert found == rate and 0.8 < len(x) / found < 2


def test_pcm_has_no_head(server):
    assert sound(server, audioConfig={"audioEncoding": "PCM"}) == sound(server)[44:]


def test_bit_rates_of_mp3(server):
    small = len(sound(server, audioConfig={"audioEncoding": "MP3"}))
    large = len(sound(server, version="v1beta1", audioConfig={"audioEncoding": "MP3_64_KBPS"}))
    assert large == pytest.approx(2 * small, rel=0.1)
    assert ask(server, audioConfig={"audioEncoding": "MP3_64_KBPS"}).status == 400  # only in v1beta1


def test_rate_pitch_and_volume(server):
    usual = sound(server)
    assert seconds(sound(server, audioConfig={"speakingRate": 2})) == pytest.approx(seconds(usual) / 2, rel=0.25)
    assert seconds(sound(server, audioConfig={"speakingRate": 0.25})) == pytest.approx(4 * seconds(usual), rel=0.25)
    for steps in (-4, 4):
        moved = sound(server, audioConfig={"pitch": steps})
        assert 12 * np.log2(pitch(moved) / pitch(usual)) == pytest.approx(steps, abs=0.4)
        assert len(moved) == len(usual)
    assert sound(server, audioConfig={"pitch": 20}) == sound(server, audioConfig={"pitch": 10})  # as it is written in the table
    loud, usual = (np.frombuffer(d[44:], "<i2").astype(float) for d in (sound(server, audioConfig={"volumeGainDb": -6.0206}), usual))
    assert np.sqrt(np.mean(loud**2)) == pytest.approx(np.sqrt(np.mean(usual**2)) / 2, rel=0.01)


def test_voices(server):
    listed = server.ask("/v1/voices?languageCode=vi-VN").json["voices"]
    assert listed == server.ask("/v1/voices").json["voices"] == server.ask("/v1beta1/voices?languageCode=vi").json["voices"]
    assert listed[0] == {"languageCodes": ["vi-VN"], "name": "vi-VN-ViVut-mai-anh", "ssmlGender": "FEMALE", "naturalSampleRateHertz": 24000}
    assert server.ask("/v1/voices?languageCode=en-US").json == {}
    for voice in listed:  # what is listed can be used
        assert ask(server, voice={"name": voice["name"]}).headers["x-vivut-voice"] == voice["name"].removeprefix("vi-VN-ViVut-")
    assert ask(server, voice={"name": None, "ssmlGender": "MALE"}).headers["x-vivut-voice"] == "duc-tri"


def test_ssml(server):
    plain = seconds(sound(server, input={"ssml": "<speak>Một hai ba.</speak>"}))
    assert seconds(sound(server, input={"ssml": "<speak>Một <break time='2s'/>hai ba.</speak>"})) == pytest.approx(plain + 2, abs=0.5)
    answer = ask(server, version="v1beta1", input={"ssml": "<speak><mark name='a'/>Một hai ba. <break time='1s'/><mark name='b'/>Bốn.</speak>"},
                 enableTimePointing=["SSML_MARK"]).json
    a, b = answer["timepoints"]
    assert (a["markName"], b["markName"]) == ("a", "b") and a["timeSeconds"] < 0.1 and plain + 0.6 < b["timeSeconds"] < plain + 1.2
    assert answer["audioConfig"]["audioEncoding"] == "LINEAR16"


@pytest.mark.parametrize("rate", [0.25, 1, 3])  # the first and the last are beyond what the model can do itself
def test_marks_are_where_the_sound_is(server, rate):
    """Silence of a second or two, twice: each mark is where the voice begins again, or where it has stopped."""
    ssml = "<speak>Một hai ba <mark name='stop'/><break time='2s'/><mark name='go'/>bốn năm. <break time='1s'/><voice name='vi-VN-ViVut-adam'><mark name='adam'/>Bốn.</voice></speak>"
    answer = ask(server, version="v1beta1", input={"ssml": ssml}, enableTimePointing=["SSML_MARK"], audioConfig={"speakingRate": rate}).json
    sounds = np.frombuffer(base64.b64decode(answer["audioContent"])[44:], "<i2").astype(float)
    loud = np.array([np.abs(sounds[i : i + 240]).max() > 600 for i in range(0, len(sounds), 240)])  # every 10 ms
    edges = np.flatnonzero(np.diff(loud.astype(int))) / 100
    first, second = sorted(sorted(zip(edges, edges[1:]), key=lambda gap: gap[0] - gap[1])[:2])  # the two longest gaps
    times = {m["markName"]: m["timeSeconds"] for m in answer["timepoints"]}
    assert list(times) == ["stop", "go", "adam"] and 1.9 < first[1] - first[0] < 2.9 and 0.9 < second[1] - second[0] < 1.8
    assert times["stop"] == pytest.approx(first[0], abs=0.15 / min(rate, 1)) and times["go"] == pytest.approx(first[1], abs=0.1 / min(rate, 1))
    assert times["adam"] == pytest.approx(second[1], abs=0.1 / min(rate, 1))


def test_what_a_document_says_about_its_encoding(server):
    """It came inside of JSON, so it is text already. .NET writes utf-16 by habit."""
    plain = sound(server, input={"ssml": "<speak>Xin chào.</speak>"})
    for name in ("utf-16", "ISO-8859-1", "x-nonsense", "UTF-8"):
        assert sound(server, input={"ssml": f'<?xml version="1.0" encoding="{name}"?><speak>Xin chào.</speak>'}) == plain


def test_elements_together_stay_in_the_limits(server):
    """Rates and volumes multiply inside of each other. Neither gets out of what the interface allows."""
    def length(inner, **config):
        return seconds(sound(server, input={"ssml": f"<speak>{inner}</speak>"}, audioConfig=config))

    slowest, fastest = length("Xin chào.", speakingRate=0.25), length("Xin chào.", speakingRate=4)
    slow, fast = "<prosody rate='1%'>" * 20 + "Xin chào." + "</prosody>" * 20, "<prosody rate='900%'>" * 20 + "Xin chào." + "</prosody>" * 20
    assert length(slow) == length("<prosody rate='0.0001%'>Xin chào.</prosody>") == slowest
    assert length(fast) == length("<prosody rate='99999%'>Xin chào.</prosody>") == fastest
    assert length("<prosody rate='1000%'>Một <break time='60s'/> hai</prosody>") == pytest.approx(60, abs=2)
    for volume in ("+9999dB", "-9999dB"):
        data = np.frombuffer(sound(server, input={"ssml": f"<speak><prosody volume='{volume}'>Xin chào.</prosody></speak>"})[44:], "<i2")
        assert (np.abs(data).max() > 20_000) == (volume[0] == "+")
    assert ask(server, input={"ssml": f"<speak><prosody rate='{'9' * 400}%'>Xin chào.</prosody></speak>"}).status == 400


def test_an_answer_in_one_piece_has_a_limit(server, monkeypatch):
    """5,000 digits at a quarter of the speed are an hour of speech."""
    from vivut.server import jobs

    monkeypatch.setattr(jobs, "MOST_AT_ONCE", 1 << 20)
    long = {"text": "Xin chào quý khách, đơn hàng của quý khách sẽ được giao vào sáng mai. " * 12}
    for encoding in ("LINEAR16", "PCM"):
        answer = ask(server, input=long, audioConfig={"audioEncoding": encoding})
        assert answer.status == 400 and "larger than 1 MB" in answer.json["error"]["message"], answer.body[:200]
    assert ask(server, input=long, audioConfig={"audioEncoding": "MP3"}).status == 200


def test_dialogues_and_prompts(server, moods):
    cast = {"multiSpeakerVoiceConfig": {"speakerVoiceConfigs": [{"speakerAlias": "A", "speakerId": "Kore"}, {"speakerAlias": "B", "speakerId": "Puck"}]}}
    turns = {"multiSpeakerMarkup": {"turns": [{"speaker": "A", "text": "Chào anh."}, {"speaker": "B", "text": "Chào em."}]}}
    voice = {"name": None, "modelName": "gemini-2.5-flash-tts", **cast}
    assert sound(server, input=turns, voice=voice) == sound(server, input={"text": "A: Chào anh.\nB: Chào em."}, voice=voice)
    assert ask(server, input={"text": "Thật à?", "prompt": f"Say it in a {moods[0].english} way"}).headers["x-vivut-mood"] == moods[0].id
    assert ask(server, input={"text": "Không có ai nói."}, voice=voice).status == 400
    assert ask(server, input={"multiSpeakerMarkup": {"turns": []}}, voice=voice).status == 400


@pytest.mark.parametrize(("change", "words"), [
    ({"voice": {"languageCode": "en-US", "name": None}}, "Vietnamese only"), ({"voice": {"name": "en-US-Neural2-A"}}, "does not exist"),
    ({"voice": {"voiceClone": {"voiceCloningKey": "x"}}}, "voice_clone"), ({"voice": {"foo": 1}}, "Unknown name"),
    ({"input": {}}, "Exactly one"), ({"input": {"text": "a", "ssml": "<speak>a</speak>"}}, "Exactly one"), ({"input": {"text": "ạ" * 2000}}, "5000 bytes"),
    ({"input": {"ssml": "<speak>a"}}, "Invalid SSML"), ({"input": {"ssml": "xin chào"}}, "Invalid SSML"),
    ({"input": {"text": "a", "customPronunciations": {"pronunciations": [{"phrase": "a"}]}}}, "not supported"),
    ({"audioConfig": {"audioEncoding": "MP9"}}, "Invalid value"), ({"audioConfig": {"audioEncoding": None}}, "must be set"),
    ({"audioConfig": {"speakingRate": 9}}, "range"), ({"audioConfig": {"pitch": -21}}, "range"), ({"audioConfig": {"volumeGainDb": 17}}, "range"),
    ({"audioConfig": {"sampleRateHertz": 100}}, "8000"), ({"audioConfig": {"audioEncoding": "OGG_OPUS", "sampleRateHertz": 44100}}, "not supported"),
    ({"audioConfig": {"effectsProfileId": ["my-shower"]}}, "does not exist"),
])
def test_errors(server, change, words):
    answer = ask(server, **change)
    error = answer.json["error"]
    assert answer.status == error["code"] == 400 and error["status"] == "INVALID_ARGUMENT" and words in error["message"], error
