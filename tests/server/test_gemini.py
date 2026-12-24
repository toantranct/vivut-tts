"""generateContent, streamGenerateContent and interactions of Gemini."""
from __future__ import annotations

import base64
import json

import numpy as np
import pytest

TEXT = "Chúc bạn một ngày tốt lành. Hẹn gặp lại bạn vào ngày mai nhé!"


def generate(server, parts, model="gemini-3.8-flash-tts", method="generateContent", **config):
    body = {"contents": [{"role": "user", "parts": parts}], "generationConfig": {
        "responseModalities": ["AUDIO"], "speechConfig": {"voiceConfig": {"voice": "Kore"}}, **config}}
    return server.ask(f"/v1beta/models/{model}:{method}", body)


def data_of(answer):
    assert answer.status == 200, answer.body
    (part,) = answer.json["candidates"][0]["content"]["parts"]
    return part["inlineData"]["mimeType"], base64.b64decode(part["inlineData"]["data"])


def test_libraries_that_ask_at_v1(server):
    """google-genai 3 does. OpenAI has a list of models at the same address, and Cloud Text-to-Speech one of voices."""
    genai = {"x_goog_api_client": "google-genai-sdk/3.12.0 gl-python/3.12.1", "x_goog_api_key": "none"}
    names = [m["name"] for m in server.ask("/v1/models", **genai).json["models"]]
    assert names == [m["name"] for m in server.ask("/v1beta/models").json["models"]] and "models/vivut-1.0" in names
    assert server.ask("/v1/models").json["object"] == "list"
    assert server.ask("/v1/models/vivut-1.0", **genai).json["name"] == "models/vivut-1.0"
    assert server.ask("/v1/models/nothing", **genai).json["error"]["status"] == "NOT_FOUND"
    assert server.ask("/v1/models/nothing").json["error"]["type"] == "invalid_request_error"
    assert server.ask("/v1/voices", **genai).json == server.ask("/v1beta/voices").json != server.ask("/v1/voices", x_goog_api_key="none").json
    said = server.ask("/v1/interactions", {"model": "vivut-1.0", "input": "Xin chào."}, **genai)
    assert said.status == 200 and said.json["status"] == "completed"
    assert server.ask("/v1/interactions", {"model": "gpt-6", "input": "a"}).json["error"]["code"] == "model_not_found"
    assert server.ask("/v1/interactions/v1_1").json["error"]["code"] == "not_found"


def test_one_answer(server, tts):
    answer = generate(server, [{"text": TEXT}])
    kind, data = data_of(answer)
    expected = np.rint(np.concatenate(list(tts.live().finish(TEXT))) * 32767).astype("<i2").tobytes()
    assert kind == "audio/wav" and data[:4] == b"RIFF" and data[44:] == expected
    body = answer.json
    assert body["candidates"][0]["finishReason"] == "STOP" and body["modelVersion"] == "vivut-1.0"
    assert body["usageMetadata"]["totalTokenCount"] == body["usageMetadata"]["promptTokenCount"] + body["usageMetadata"]["candidatesTokenCount"]


def test_earlier_models_give_bare_samples_and_take_a_prompt(server):
    """Programs for them put their own WAV head before the samples."""
    kind, said = data_of(generate(server, [{"text": f"Say slowly: {TEXT}"}], "gemini-2.5-flash-preview-tts"))
    assert kind == "audio/L16;codec=pcm;rate=24000"
    _, by_style = data_of(generate(server, [{"text": TEXT, "speechMetadata": {"style": "slowly"}}]))
    assert said == by_style[44:]
    usual, read = (len(data_of(generate(server, [{"text": text}]))[1]) for text in (TEXT, f"Say slowly: {TEXT}"))
    assert len(by_style) > 1.1 * usual and read > usual + 15_000  # Gemini 3.8 reads every word


def test_streams(server):
    whole = data_of(generate(server, [{"text": TEXT}]))[1][44:]
    events = generate(server, [{"text": TEXT}], method="streamGenerateContent?alt=sse")
    assert events.headers["content-type"].startswith("text/event-stream")
    pieces = [json.loads(e.removeprefix("data: ")) for e in events.body.decode().split("\r\n\r\n") if e]
    listed = generate(server, [{"text": TEXT}], method="streamGenerateContent").json
    for found in (pieces, listed):
        parts = [p["candidates"][0]["content"]["parts"][0]["inlineData"] for p in found]
        assert len(parts) > 2 and {p["mimeType"] for p in parts} == {"audio/L16;codec=pcm;rate=24000"}
        assert b"".join(base64.b64decode(p["data"]) for p in parts) == whole
        assert all(p["data"] for p in parts)  # programs take the data of every piece without looking
        assert ["finishReason" in p["candidates"][0] for p in found] == [False] * (len(found) - 1) + [True]
        assert "usageMetadata" in found[-1]


def test_two_speakers(server):
    cast = {"speechConfig": {"multiSpeakerVoiceConfig": {"speakerVoiceConfigs": [
        {"speaker": s, "voiceConfig": {"prebuiltVoiceConfig": {"voiceName": v}}} for s, v in (("Joe", "Puck"), ("Jane", "Kore"))]}}}
    turns = [{"text": "Hôm nay thế nào?", "speech_metadata": {"speaker": "Joe"}}, {"text": "Cũng ổn anh ạ.", "speech_metadata": {"speaker": "Jane"}}]
    _, by_parts = data_of(generate(server, turns, **cast))
    _, by_names = data_of(generate(server, [{"text": "TTS the following conversation:\nJoe: Hôm nay thế nào?\nJane: Cũng ổn anh ạ."}],
                                   "gemini-2.5-flash-preview-tts", **cast))
    assert by_parts[44:] == by_names
    assert generate(server, [{"text": "Không có tên ai."}], **cast).status == 400


@pytest.mark.parametrize(("form", "kind", "size"), [
    ({"mimeType": "AUDIO_L16", "sampleRate": 16000}, "audio/L16;codec=pcm;rate=16000", 2 * 16000), ({"mimeType": "AUDIO_MULAW"}, "audio/mulaw", 8000),
    ({"mimeType": "AUDIO_ALAW", "sampleRate": 16000}, "audio/alaw", 16000), ({"mimeType": "AUDIO_MP3", "bitRate": 64000}, "audio/mp3", 8000)])
def test_formats(server, form, kind, size):
    usual = len(data_of(generate(server, [{"text": TEXT}]))[1]) / 48000
    found, data = data_of(generate(server, [{"text": TEXT}], responseFormat={"audio": form}))
    assert found == kind and len(data) == pytest.approx(usual * size, rel=0.05)


@pytest.mark.parametrize(("body", "status", "words"), [
    ({}, 400, "contents is not specified"), ({"contents": [{"parts": [{"text": " "}]}]}, 400, "must not be empty"),
    ({"contents": [{"parts": [{"text": "a"}]}], "generationConfig": {"responseModalities": ["TEXT"]}}, 400, "response modalities"),
    ({"contents": [{"role": "user", "parts": [{"text": "a"}]}, {"role": "model", "parts": [{"text": "b"}]}]}, 400, "Multiturn"),
    ({"contents": [{"parts": [{"inlineData": {"mimeType": "image/png", "data": ""}}]}]}, 400, "text only"),
    ({"contents": [{"parts": [{"text": "a"}]}], "generationConfig": {"speechConfig": {"languageCode": "en-US"}}}, 400, "Vietnamese only"),
    ({"contents": [{"parts": [{"text": "a"}]}], "generationConfig": {"speechConfig": {"voiceConfig": {"voice": "Nobody"}}}}, 400, "does not exist"),
    ({"contents": [{"parts": [{"text": "a"}]}], "foo": 1}, 400, "Unknown name"),
])
def test_errors(server, body, status, words):
    answer = server.ask("/v1beta/models/gemini-3.8-flash-tts:generateContent", body)
    assert answer.status == answer.json["error"]["code"] == status and words in answer.json["error"]["message"]


def test_what_is_not_there(server):
    for path in ("models/gemini-4-neon:generateContent", "models/gemini-3.8-flash-tts:countTokens", "models/tts-1:generateContent"):
        answer = server.ask(f"/v1beta/{path}", {"contents": [{"parts": [{"text": "a"}]}]})
        assert answer.status == 404 and answer.json["error"]["status"] == "NOT_FOUND"


# interactions


def interact(server, **more):
    return server.ask("/v1beta/interactions", {"model": "gemini-3.8-flash-tts", "input": TEXT, "response_format": {"type": "audio"}, **more})


def test_interaction(server):
    answer = interact(server, generation_config={"speech_config": [{"voice": "Kore"}]})
    body = answer.json
    (step,) = body["steps"]
    (sound,) = step["content"]
    assert body["object"] == "interaction" and body["status"] == "completed" and step["type"] == "model_output"
    assert (sound["type"], sound["mime_type"], sound["sample_rate"], sound["channels"]) == ("audio", "audio/wav", 24000, 1)
    assert base64.b64decode(sound["data"]) == data_of(generate(server, [{"text": TEXT}]))[1]
    assert body["usage"]["total_tokens"] == body["usage"]["total_input_tokens"] + body["usage"]["total_output_tokens"]


def test_input_in_all_its_forms(server):
    content = {"type": "text", "text": TEXT, "annotations": [{"type": "speech_metadata", "style": "speaking slowly"}]}
    answers = [interact(server, input=form) for form in (content, [content], [{"type": "user_input", "content": [content]}])]
    sounds = {a.json["steps"][0]["content"][0]["data"] for a in answers}
    assert len(sounds) == 1 and len(sounds.pop()) > 1.1 * len(interact(server).json["steps"][0]["content"][0]["data"])


def test_interaction_as_a_stream(server):
    answer = interact(server, stream=True)
    events = [dict(line.split(": ", 1) for line in e.split("\n")) for e in answer.body.decode().split("\n\n") if e]
    kinds = [e["event"] for e in events]
    assert kinds[:3] == ["interaction.created", "interaction.status_update", "step.start"] and kinds[-3:] == ["step.stop", "interaction.completed", "done"]
    assert set(kinds[3:-3]) == {"step.delta"} and events[-1]["data"] == "[DONE]"
    assert all(json.loads(e["data"])["event_type"] == e["event"] for e in events[:-1])
    deltas = [json.loads(e["data"])["delta"] for e in events[3:-3]]
    assert {d["mime_type"] for d in deltas} == {"audio/l16"}
    assert b"".join(base64.b64decode(d["data"]) for d in deltas) == data_of(generate(server, [{"text": TEXT}]))[1][44:]


def test_interaction_with_two_speakers(server):
    said = [{"type": "text", "text": t, "annotations": [{"type": "speech_metadata", "speaker": s}]} for s, t in (("Joe", "Chào Jane."), ("Jane", "Chào Joe."))]
    cast = {"speech_config": {"speakers": [{"speaker": "Joe", "voice": "Puck"}, {"speaker": "Jane", "voice": "Kore"}]}}
    assert interact(server, input=said, generation_config=cast).status == 200


@pytest.mark.parametrize(("change", "status", "code"), [
    ({"model": "nothing"}, 404, "model_not_found"), ({"input": []}, 400, "invalid_request"), ({"input": [{"type": "image"}]}, 400, "invalid_request"),
    ({"response_format": {"type": "text"}}, 400, "invalid_request"), ({"background": True}, 400, "invalid_request"), ({"foo": 1}, 400, "invalid_request"),
    ({"response_format": {"type": "audio", "mime_type": "audio/midi"}}, 400, "invalid_request"), ({"input": "你好，今天天气很好"}, 400, "invalid_request")])
def test_errors_of_interactions(server, change, status, code):
    answer = interact(server, **change)
    assert answer.status == status and set(answer.json["error"]) == {"code", "message"} and answer.json["error"]["code"] == code


def test_nothing_is_stored(server):
    number = interact(server).json["id"]
    assert server.ask(f"/v1beta/interactions/{number}").status == 404


def test_voices_and_models(server):
    assert [v["id"] for v in server.ask("/v1beta/voices").json["voices"]] == ["mai-anh", "duc-tri", "kim-thanh", "adam"]
    assert [v["id"] for v in server.ask("/v1beta/voices?gender=male&accent=southern").json["voices"]] == ["adam"]
    assert not server.ask("/v1beta/voices?language_code=en-US").json["voices"]
    assert server.ask("/v1beta/models").json["models"][0]["name"] == "models/vivut-1.0"
    assert server.ask("/v1beta/models/gemini-3.8-flash-tts").json["name"] == "models/gemini-3.8-flash-tts"
