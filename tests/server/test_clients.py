"""The real client libraries of OpenAI and Google, with nothing changed but the address.

They are optional: pip install openai google-cloud-texttospeech google-genai. No key is used, and nothing leaves this
computer: the tests talk to a server that they start themselves.
"""
from __future__ import annotations

import base64
import html
import io
import re
import shutil
import subprocess
import sys
import wave
from pathlib import Path

import pytest

import vivut.server

TEXT = "Chúc bạn một ngày tốt lành. Hẹn gặp lại vào ngày mai nhé!"


def seconds(data: bytes) -> float:
    with wave.open(io.BytesIO(data)) as w:
        return w.getnframes() / w.getframerate()


# OpenAI


@pytest.fixture(scope="module")
def openai(server):
    lib = pytest.importorskip("openai")
    with lib.OpenAI(base_url=f"{server.url}/v1", api_key="not-needed", max_retries=0) as client:
        yield client


def test_openai_create(openai, tmp_path):
    speech = openai.audio.speech.create(model="gpt-4o-mini-tts", voice="coral", input=TEXT, instructions="Speak in a cheerful and positive tone.")
    speech.write_to_file(tmp_path / "speech.mp3")
    assert (tmp_path / "speech.mp3").read_bytes() == speech.content and speech.content[0] == 0xFF


def test_openai_streams(openai, tmp_path):
    ask = {"model": "tts-1", "voice": {"id": "mai-anh"}, "input": TEXT * 5}
    with openai.audio.speech.with_streaming_response.create(**ask, response_format="pcm") as response:
        pieces = list(response.iter_bytes())
    assert len(pieces) > 3 and sum(map(len, pieces)) > 15 * 48000
    with openai.audio.speech.with_streaming_response.create(**ask, stream_format="sse") as response:
        lines = [line for line in response.iter_lines() if line]
    assert '"speech.audio.delta"' in lines[0] and '"speech.audio.done"' in lines[-1]


def test_openai_models(openai):
    assert "vivut-1.0" in [m.id for m in openai.models.list()] and openai.models.retrieve("tts-1").id == "tts-1"


def test_openai_errors(openai):
    import openai as lib

    for wrong, error, param in (({"voice": "nobody"}, lib.BadRequestError, "voice"), ({"model": "nothing"}, lib.NotFoundError, "model"),
                                ({"input": "a" * 5000}, lib.BadRequestError, "input")):
        with pytest.raises(error) as e:
            openai.audio.speech.create(**{"model": "tts-1", "voice": "nova", "input": "Xin chào", **wrong})
        assert e.value.param == param and e.value.code and e.value.request_id


def test_openai_is_told_to_wait(serve, until):
    """Its library waits as long as Retry-After says and tries again by itself."""
    lib = pytest.importorskip("openai")
    from test_load import long_one

    with serve(parallel=1, queue=0) as server, lib.OpenAI(base_url=f"{server.url}/v1", api_key="x", max_retries=0) as client:
        busy = long_one(server)
        assert until(lambda: server.health()["speaking"] == 1)
        with pytest.raises(lib.RateLimitError) as e:
            client.audio.speech.create(model="tts-1", voice="nova", input="Xin chào")
        assert int(e.value.response.headers["retry-after"]) >= 1
        busy.hang_up()
        assert client.with_options(max_retries=3).audio.speech.create(model="tts-1", voice="nova", input="Xin chào").content


def test_openai_with_the_key(serve):
    lib = pytest.importorskip("openai")
    with serve(api_key="geheim") as server:
        assert lib.OpenAI(base_url=f"{server.url}/v1", api_key="geheim").models.list().data
        with pytest.raises(lib.AuthenticationError):
            lib.OpenAI(base_url=f"{server.url}/v1", api_key="falsch", max_retries=0).models.list()


# Google Cloud


def cloud(server, version: str = "v1"):
    pytest.importorskip("google.cloud.texttospeech")
    from importlib import import_module

    from google.auth.credentials import AnonymousCredentials

    lib = import_module(f"google.cloud.texttospeech_{version}")
    transport = import_module(f"google.cloud.texttospeech_{version}.services.text_to_speech.transports.rest").TextToSpeechRestTransport
    return lib, lib.TextToSpeechClient(transport=transport(host=f"127.0.0.1:{server.port}", url_scheme="http", credentials=AnonymousCredentials()))


def test_google_cloud(server):
    tts, client = cloud(server)
    voices = client.list_voices(language_code="vi-VN").voices
    assert [(v.name, v.ssml_gender.name) for v in voices][:2] == [("vi-VN-ViVut-mai-anh", "FEMALE"), ("vi-VN-ViVut-duc-tri", "MALE")]
    voice = tts.VoiceSelectionParams(language_code="vi-VN", ssml_gender=tts.SsmlVoiceGender.FEMALE)
    usual = tts.AudioConfig(audio_encoding=tts.AudioEncoding.LINEAR16)
    fast = tts.AudioConfig(audio_encoding=tts.AudioEncoding.LINEAR16, speaking_rate=2, pitch=2, volume_gain_db=3, sample_rate_hertz=16000)
    a, b = (client.synthesize_speech(input=tts.SynthesisInput(text=TEXT), voice=voice, audio_config=c).audio_content for c in (usual, fast))
    assert seconds(b) == pytest.approx(seconds(a) / 2, rel=0.2)
    paused = client.synthesize_speech(input=tts.SynthesisInput(ssml=f"<speak>{TEXT}<break time='2s'/></speak>"), voice=voice, audio_config=usual)
    assert seconds(paused.audio_content) == pytest.approx(seconds(a) + 2, abs=0.2)


def test_google_cloud_errors_and_marks(server):
    tts, client = cloud(server)
    from google.api_core.exceptions import BadRequest

    with pytest.raises(BadRequest, match="Vietnamese only"):
        client.synthesize_speech(input=tts.SynthesisInput(text="Hello"), voice=tts.VoiceSelectionParams(language_code="en-US"),
                                 audio_config=tts.AudioConfig(audio_encoding=tts.AudioEncoding.MP3))
    beta, client = cloud(server, "v1beta1")
    answer = client.synthesize_speech(request=beta.SynthesizeSpeechRequest(
        input=beta.SynthesisInput(ssml="<speak>Đi từ <mark name='a'/>đây.</speak>"), voice=beta.VoiceSelectionParams(language_code="vi-VN"),
        audio_config=beta.AudioConfig(audio_encoding=beta.AudioEncoding.MP3_64_KBPS), enable_time_pointing=[beta.SynthesizeSpeechRequest.TimepointType.SSML_MARK]))
    assert [p.mark_name for p in answer.timepoints] == ["a"] and answer.timepoints[0].time_seconds > 0.1


# Gemini


@pytest.fixture(scope="module")
def gemini(server):
    genai = pytest.importorskip("google.genai")
    return genai.Client(api_key="not-needed", http_options={"base_url": server.url, "api_version": "v1beta"})


SPOKEN = {"response_modalities": ["AUDIO"], "speech_config": {"voice_config": {"voice": "Kore"}}}


def test_gemini_generate(gemini):
    contents = [{"role": "user", "parts": [{"text": TEXT, "speech_metadata": {"style": "cheerful and friendly"}}]}]
    answer = gemini.models.generate_content(model="gemini-3.8-flash-tts", contents=contents, config=SPOKEN)
    whole = answer.candidates[0].content.parts[0].inline_data
    assert whole.mime_type == "audio/wav" and seconds(whole.data) > 2 and answer.usage_metadata.total_token_count
    # The code of the documentation, and that of programs which do not look for empty pieces.
    pieces = [p.candidates[0].content.parts[0].inline_data.data
              for p in gemini.models.generate_content_stream(model="gemini-3.8-flash-lite-tts", contents=contents, config=SPOKEN)]
    assert b"".join(pieces) == whole.data[44:]


def test_gemini_interactions(gemini):
    ask = {"model": "gemini-3.8-flash-tts", "input": TEXT, "response_format": {"type": "audio"}, "generation_config": {"speech_config": [{"voice": "Kore"}]}}
    whole = base64.b64decode(gemini.interactions.create(**ask).output_audio.data)
    pieces = [base64.b64decode(e.delta.data) for e in gemini.interactions.create(**ask, stream=True) if e.event_type == "step.delta"]
    assert seconds(whole) > 2 and b"".join(pieces) == whole[44:]


def test_gemini_voices_models_and_errors(gemini):
    from google.genai import errors

    assert [v.id for v in gemini.voices.list(language_code=["vi-VN"], gender=["male"]).voices] == ["duc-tri", "adam"]
    assert "models/vivut-1.0" in [m.name for m in gemini.models.list()]
    with pytest.raises(errors.ClientError) as e:
        gemini.models.generate_content(model="gemini-3.8-flash-tts", contents="a", config={**SPOKEN, "speech_config": {"voice_config": {"voice": "Nobody"}}})
    assert e.value.code == 400 and e.value.status == "INVALID_ARGUMENT"


# The examples on the page, as they are printed there

PAGE = Path(vivut.server.__file__).with_name("page.html").read_text(encoding="utf-8")
EXAMPLES = re.findall(r'data-name="([^"]+)"><pre><code data-run="(\w+)">(.*?)</code>', PAGE, re.S)
NEEDS = {"OpenAI, Python": "openai", "Google Cloud": "google.cloud.texttospeech", "Gemini": "google.genai", "WebSocket": "websockets"}


@pytest.mark.parametrize(("name", "kind", "code"), EXAMPLES, ids=[e[0] for e in EXAMPLES])
def test_examples_of_the_page(server, tmp_path, name, kind, code):
    if name in NEEDS:
        pytest.importorskip(NEEDS[name])
    code = html.unescape(re.sub(r"\[\[(.*?)\|\|(.*?)\]\]", r"\1", code)).replace("{{url}}", server.url).replace("{{host}}", f"127.0.0.1:{server.port}")
    code = code.replace("{{scheme}}", "http").replace("{{ws}}", server.ws)
    if kind == "python":
        (tmp_path / "example.py").write_text(code, encoding="utf-8")
        command = [sys.executable, "example.py"]
    elif kind == "javascript":
        if not shutil.which("node") or not (Path.cwd() / "node_modules/openai").exists():
            pytest.skip("needs node, and npm install openai where the tests are started")
        (tmp_path / "example.mjs").write_text(code, encoding="utf-8")
        shutil.copytree(Path.cwd() / "node_modules", tmp_path / "node_modules")
        command = ["node", "example.mjs"]
    else:
        if sys.platform == "win32" or not shutil.which("curl"):
            pytest.skip("curl on Windows sends other letters than those that are written, as the page says")
        command = ["sh", "-c", code]
    done = subprocess.run(command, cwd=tmp_path, capture_output=True, encoding="utf-8", timeout=120)
    assert done.returncode == 0, done.stderr
    (sound,) = [f for f in tmp_path.iterdir() if f.stem == "chao"]
    assert sound.stat().st_size > 3000
