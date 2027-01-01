"""The interface of Google Cloud Text-to-Speech: text:synthesize and voices, v1 and v1beta1.

Taken from Google's description of the interface (https://texttospeech.googleapis.com/$discovery/rest, revision
20261214) and its pages on SSML, limits, audio profiles, Chirp 3 HD and Gemini-TTS
(https://cloud.google.com/text-to-speech/docs, December 2026).

| Google | Here |
|---|---|
| audioEncoding | LINEAR16, MULAW and ALAW have the head of a WAV file, PCM has none |
| | MP3 (32 kbit/s), MP3_64_KBPS, OGG_OPUS; M4A needs PyAV |
| speakingRate 0.25 to 4 | the model from 0.5 to 2, beyond that its sound is stretched |
| pitch -20 to 20 | from -10 to 10; what lies beyond is taken as the nearest of these |
| volumeGainDb -96 to 16 | as asked; peaks bend instead of being cut off |
| sampleRateHertz | 8000 to 48000, if the encoding can have it |
| effectsProfileId | is known, but changes nothing |
| prompt | chooses a mood and a speed by the rules in manner.py |
| customPronunciations, voiceClone, customVoice | an error |
| other languages than vi | an error |
"""

from __future__ import annotations

import asyncio
from collections.abc import Generator
from typing import Any

from starlette.requests import Request
from starlette.responses import Response

from . import proto
from .encode import RATES, Unsupported, bytes_per_second, check, new_encoder
from .errors import Json
from .google_common import (
    SOUND,
    check_language,
    dialogue,
    find_voice,
    invalid,
    json_with,
    manner_for,
    our_tags,
    refuse,
    with_manner,
)
from .jobs import Stop
from .manner import understand
from .names import LANGUAGE, is_speech_model
from .service import Service, Speech, read_json, service_of
from .speaker import Moment, check_script, encoded, kept
from .ssml import BadSsml, Line, read_ssml

__all__ = ["refuse", "synthesize", "voices"]

LONGEST = 5000  # bytes of the text or of the SSML
MOST_SPEAKERS = 8  # Google allows two
ENCODINGS = ("AUDIO_ENCODING_UNSPECIFIED", "LINEAR16", "MP3", "OGG_OPUS", "MP3_64_KBPS", "MULAW", "ALAW", "PCM", "M4A")
GENDERS = ("SSML_VOICE_GENDER_UNSPECIFIED", "MALE", "FEMALE", "NEUTRAL")
PROFILES = (
    "wearable-class-device",
    "handset-class-device",
    "headphone-class-device",
    "small-bluetooth-speaker-class-device",
    "medium-bluetooth-speaker-class-device",
    "large-home-entertainment-class-device",
    "large-automotive-class-device",
    "telephony-class-application",
)
_KINDS: dict[str, tuple[str, float | None]] = {
    "LINEAR16": ("wav", None),
    "MP3": ("mp3", 32),
    "MP3_64_KBPS": ("mp3", 64),
    "OGG_OPUS": ("opus", 32),
    "MULAW": ("wav-mulaw", None),
    "ALAW": ("wav-alaw", None),
    "PCM": ("pcm", None),
    "M4A": ("m4a", 64),
}
_SPEAKERS = {"speaker_voice_configs": [{"speaker_alias": "string", "speaker_id": "string"}]}
REQUEST: proto.Message = {
    "input": {
        "text": "string",
        "ssml": "string",
        "markup": "string",
        "prompt": "string",
        "multi_speaker_markup": {"turns": [{"speaker": "string", "text": "string"}]},
        "custom_pronunciations": {"pronunciations": ["any"]},
    },
    "voice": {
        "language_code": "string",
        "name": "string",
        "ssml_gender": GENDERS,
        "model_name": "string",
        "custom_voice": "any",
        "voice_clone": "any",
        "multi_speaker_voice_config": _SPEAKERS,
    },
    "audio_config": {
        "audio_encoding": ENCODINGS,
        "speaking_rate": "number",
        "pitch": "number",
        "volume_gain_db": "number",
        "sample_rate_hertz": "integer",
        "effects_profile_id": ["string"],
    },
    "advanced_voice_options": "any",
}
REQUEST_BETA: proto.Message = {**REQUEST, "enable_time_pointing": [("TIMEPOINT_TYPE_UNSPECIFIED", "SSML_MARK")]}


def _in_range(config: dict[str, Any], name: str, low: float, high: float, unit: str = "") -> float:
    value = config.get(name, 0.0)
    if value and not low <= value <= high:
        raise invalid(f"{name} must be in the range [{low}, {high}]{unit}, not {value:g}.", f"audio_config.{name}")
    return value


def _lines(service: Any, ask: dict[str, Any], base: Line) -> list[Line]:
    """What is to be said, from one of the four forms of input."""
    given, voice = ask.get("input", {}), ask.get("voice", {})
    kinds = [k for k in ("text", "ssml", "markup", "multi_speaker_markup") if given.get(k)]
    if len(kinds) != 1:
        raise invalid(
            "Exactly one of `input.text`, `input.ssml`, `input.markup` and `input.multi_speaker_markup` must be set.",
            "input",
        )
    if given.get("custom_pronunciations", {}).get("pronunciations"):
        raise invalid(
            'Custom pronunciations are not supported. In SSML, <sub alias="..."> writes how a word is read.',
            "input.custom_pronunciations",
        )
    turns = [(t.get("speaker", ""), t.get("text", "")) for t in given.get("multi_speaker_markup", {}).get("turns", [])]
    if kinds[0] == "multi_speaker_markup" and not turns:
        raise invalid("`input.multi_speaker_markup.turns` must not be empty.", "input.multi_speaker_markup")
    source = given.get(kinds[0]) if not turns else "\n".join(text for _, text in turns)
    longest = service.settings.max_chars
    if len(source) > longest if longest else len(source.encode()) > LONGEST:
        limit = f"{longest} characters" if longest else f"{LONGEST} bytes"
        raise invalid(
            f"Either `input.text` or `input.ssml` is longer than the limit of {limit}. To fix, reduce the length of the "
            "text in this request.",
            "input",
        )
    if kinds[0] == "ssml":
        try:
            return read_ssml(source, service.speaker.names, base)
        except BadSsml as e:
            raise invalid(f"Invalid SSML. {e}", "input.ssml") from None
    check_script(source, "input")
    prompt = given.get("prompt", "")
    casts = voice.get("multi_speaker_voice_config", {}).get("speaker_voice_configs", [])
    if len(casts) > MOST_SPEAKERS or any(len(c.get("speaker_alias", "")) > 100 for c in casts):
        raise invalid(
            f"There can be {MOST_SPEAKERS} speakers at most, with names of 100 characters.",
            "voice.multi_speaker_voice_config",
        )
    cast = {
        c.get("speaker_alias", ""): find_voice(
            service.speaker.names, c.get("speaker_id", ""), "voice.multi_speaker_voice_config"
        )
        for c in casts
    }
    if cast and not turns:
        _, turns = dialogue(source, list(cast))
        if not turns:
            raise invalid(
                'The text has no turns of the speakers. Write them as "Name: words", one below the other.', "input.text"
            )
    if turns:
        for speaker, _ in turns:
            if speaker not in cast:
                raise invalid(
                    f"There is no voice for the speaker '{speaker[:64]}'.", "voice.multi_speaker_voice_config"
                )
        manners = {speaker: manner_for(speaker, prompt, list(cast)) for speaker in cast}
        return [
            with_manner(base._replace(text=our_tags(text), voice=cast[speaker]), manners[speaker])
            for speaker, text in turns
            if text.strip()
        ]
    text = our_tags(source) if kinds[0] == "markup" or voice.get("model_name") else source
    return [with_manner(base._replace(text=text), understand(prompt))]


async def synthesize(request: Request) -> Response:
    """POST /v1/text:synthesize and /v1beta1/text:synthesize"""
    service, body, beta = service_of(request), await read_json(request), "/v1beta1/" in request.url.path
    return await asyncio.to_thread(_synthesize, service, body, beta)


def _synthesize(service: Service, body: dict[str, Any], beta: bool) -> Response:
    ask = proto.read(body, REQUEST_BETA if beta else REQUEST)
    voice, config = ask.get("voice", {}), ask.get("audio_config", {})
    for name in ("custom_voice", "voice_clone"):
        if voice.get(name):
            raise invalid(
                f"voice.{name} is not supported. ViVút has {len(service.speaker.names.voices)} voices of its own.",
                f"voice.{name}",
            )
    if (model := voice.get("model_name")) and not is_speech_model(model):
        raise invalid(f"Model '{model[:64]}' does not exist.", "voice.model_name")
    if name := voice.get("name"):
        chosen = find_voice(service.speaker.names, name, "voice.name")
    else:
        gender = voice.get("ssml_gender", "").lower()
        chosen = service.speaker.names.by_gender(gender) if gender in ("male", "female") else service.speaker.voice
    check_language(voice.get("language_code", ""), "voice.language_code", service.speaker.pro)
    encoding = config.get("audio_encoding", ENCODINGS[0])
    if encoding not in _KINDS or encoding == "MP3_64_KBPS" and not beta:
        raise invalid(
            "audio_config.audio_encoding must be set to one of "
            + ", ".join(k for k in _KINDS if beta or k != "MP3_64_KBPS"),
            "audio_config.audio_encoding",
        )
    kind, kbps = _KINDS[encoding]
    rate = config.get("sample_rate_hertz") or 24000
    if kind == "opus" and rate not in RATES["opus"]:
        raise invalid(
            f"The sample rate {rate} is not supported for {encoding}, only {', '.join(map(str, RATES['opus']))}.",
            "audio_config.sample_rate_hertz",
        )
    for profile in config.get("effects_profile_id", []):
        if profile not in PROFILES:
            raise invalid(f"The effects profile '{profile[:64]}' does not exist.", "audio_config.effects_profile_id")
    base = service.speaker.line(
        voice=chosen,
        speed=_in_range(config, "speaking_rate", 0.25, 4.0) or 1.0,
        pitch=_in_range(config, "pitch", -20.0, 20.0, " semitones"),
        db=_in_range(config, "volume_gain_db", -96.0, 16.0, " dB"),
    )
    lines = _lines(service, ask, base)
    try:
        check(kind, rate)
    except Unsupported as e:
        raise invalid(f"{encoding}: {e}", "audio_config") from None
    marks = beta and "SSML_MARK" in ask.get("enable_time_pointing", [])

    def make(stopped: Stop) -> Generator[bytes, None, None]:
        moments: list[Moment] | None = [] if marks else None
        chunks = service.speaker.say(lines, stopped, moments)
        chunks = kept(chunks, stopped.keep, bytes_per_second(kind, rate, kbps))
        sound = b"".join(encoded(chunks, lambda: new_encoder(kind, rate, kbps=kbps, whole=True)))
        answer: dict[str, Any] = {"audioContent": SOUND}
        if beta:
            answer["timepoints"] = [{"markName": m.name, "timeSeconds": m.seconds} for m in moments or []]
            answer["audioConfig"] = {
                "audioEncoding": encoding,
                "speakingRate": base.speed,
                "pitch": base.pitch,
                "volumeGainDb": base.db,
                "sampleRateHertz": rate,
            }
        yield json_with(sound, answer)

    headers = {"x-vivut-voice": chosen.id, "x-vivut-mood": lines[0].mood or "neutral" if lines else "neutral"}
    return Speech(service, make, refuse, "application/json; charset=UTF-8", headers, whole=True)


async def voices(request: Request) -> Response:
    """GET /v1/voices and /v1beta1/voices"""
    speaker = service_of(request).speaker
    names, spoken = speaker.names, [LANGUAGE, *(["en-US"] if speaker.pro else [])]
    code = request.query_params.get("languageCode", request.query_params.get("language_code", "")).lower()
    if code and not any(code in (one.lower(), one[:2]) for one in spoken):
        return Json({})  # a list without entries, as Google writes it
    numbers = "enum-encoding=int" in request.url.query  # its own client libraries want this
    return Json(
        {
            "voices": [
                {
                    "languageCodes": spoken,
                    "name": names.cloud(v),
                    "naturalSampleRateHertz": 24000,
                    "ssmlGender": GENDERS.index(v.gender.upper()) if numbers else v.gender.upper(),
                }
                for v in names.voices
            ]
        }
    )
