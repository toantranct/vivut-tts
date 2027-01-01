"""The interface of Gemini for speech: generateContent, streamGenerateContent and interactions.

Taken from Google's description of the interface (https://generativelanguage.googleapis.com/$discovery/rest, v1beta,
revision 20261223) and its pages on speech generation, both for generateContent and for interactions, on errors,
streaming and voices (https://aistudio.google.com/docs/speech-generation, read on 24 December 2026).

* ``style`` of a part, ``systemInstruction`` and, for the models before Gemini 3.8, "Say cheerfully: ..." choose a mood
  and a speed by the rules in manner.py. The words before the colon are not read.
* <laugh>, <sigh>, <throat-clearing>, <breath>, <short pause> and <long pause> are heard, other vocal tags are left out.
* The sound is WAV (24 kHz, 16 bit) in one answer and bare L16 in a stream. Models before Gemini 3.8 always give L16.
* Nothing is stored: an interaction cannot be asked for again, continued, or run in the background.
* The numbers of tokens are estimates: one for each word and mark, 25 for a second of sound.
"""

from __future__ import annotations

import asyncio
import base64
import json
import re
import uuid
from collections.abc import Callable, Generator, Iterator
from datetime import datetime, timezone
from functools import lru_cache, partial
from typing import Any

from starlette.requests import Request
from starlette.responses import Response

from . import proto
from .encode import Encoder, Unsupported, bytes_per_second, check, new_encoder
from .errors import Json, Refused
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
    split_prompt,
    with_manner,
)
from .jobs import Stop
from .names import GEMINI_MODELS, LANGUAGE, MODELS, is_speech_model
from .openai_api import tokens
from .service import Service, Speech, read_json, service_of
from .speaker import Counter, check_script, clean, encoded, kept
from .ssml import Line

LONGEST = 8000  # characters; Google writes only of tokens
_CONTENT = {
    "role": "string",
    "parts": [
        {
            "text": "string",
            "speech_metadata": {"speaker": "string", "style": "string"},
            "thought": "boolean",
            "part_metadata": "any",
            "thought_signature": "any",
            "inline_data": "any",
            "file_data": "any",
        }
    ],
}
_VOICE = {"voice": "string", "prebuilt_voice_config": {"voice_name": "string"}}
_AUDIO = ("MIME_TYPE_UNSPECIFIED", "AUDIO_MP3", "AUDIO_OGG_OPUS", "AUDIO_L16", "AUDIO_WAV", "AUDIO_ALAW", "AUDIO_MULAW")
_CONFIG = {
    "response_modalities": ["string"],
    "speech_config": {
        "voice_config": _VOICE,
        "language_code": "string",
        "text_normalization": "string",
        "multi_speaker_voice_config": {"speaker_voice_configs": [{"speaker": "string", "voice_config": _VOICE}]},
    },
    "response_format": {
        "audio": {"mime_type": _AUDIO, "sample_rate": "integer", "bit_rate": "integer", "delivery": "string"},
        "image": "any",
        "text": "any",
    },
    # These steer how a language model chooses its words. There is nothing to choose here, and Google's newest models
    # ignore them, too.
    **{
        name: "any"
        for name in (
            "temperature",
            "top_p",
            "top_k",
            "seed",
            "max_output_tokens",
            "candidate_count",
            "stop_sequences",
            "presence_penalty",
            "frequency_penalty",
            "response_mime_type",
            "thinking_config",
            "media_resolution",
            "audio_timestamp",
            "response_logprobs",
            "logprobs",
            "enable_affective_dialog",
        )
    },
}
REQUEST: proto.Message = {
    "model": "string",
    "contents": [_CONTENT],
    "system_instruction": _CONTENT,
    "generation_config": _CONFIG,
    **{
        name: "any"
        for name in ("safety_settings", "tools", "tool_config", "labels", "store", "service_tier", "cache_control")
    },
}
# Name in requests -> (format here, media type in answers, usual rate)
_KINDS = {
    "AUDIO_WAV": ("wav", "audio/wav", 24000),
    "AUDIO_L16": ("pcm", "audio/L16;codec=pcm;rate={}", 24000),
    "AUDIO_MP3": ("mp3", "audio/mp3", 24000),
    "AUDIO_OGG_OPUS": ("opus", "audio/ogg_opus", 24000),
    "AUDIO_MULAW": ("mulaw", "audio/mulaw", 8000),
    "AUDIO_ALAW": ("alaw", "audio/alaw", 8000),
}
_BEFORE_3_8 = re.compile(r"gemini-(2|3\.[0-7]\b)")


def _model(name: str) -> str:
    name = name.removeprefix("models/")
    if not is_speech_model(name) or name.startswith(("tts-", "gpt-")):
        raise Refused(
            "not found",
            f"models/{name[:64]} is not found for API version v1beta, or is not supported for generateContent. "
            "Call ListModels to see the list of available models and their supported methods.",
        )
    return name


def _voice_name(config: dict[str, Any]) -> str:
    return config.get("voice") or config.get("prebuilt_voice_config", {}).get("voice_name", "")


def _script(
    service: Service,
    parts: list[tuple[str, str, str]],
    cast: dict[str, str],
    one: str,
    prompt: str,
    old: bool,
    field: str,
) -> list[Line]:
    """The lines for (text, speaker, style) of each part.

    ``cast`` has the voices of the speakers, ``one`` that of a single one.
    """
    names = service.speaker.names
    whole = "".join(text for text, _, _ in parts)
    longest = service.limit(LONGEST)
    if len(whole) > longest:
        raise invalid(f"The text has {len(whole)} characters. The limit is {longest}.", field)
    check_script(whole, field)
    if len(cast) > 2:
        raise invalid("The number of enabled_voices must equal 2.", "generation_config.speech_config")
    voices = {
        who: find_voice(names, name, "generation_config.speech_config") if name else service.speaker.voice
        for who, name in cast.items()
    }
    usual = find_voice(names, one, "generation_config.speech_config") if one else service.speaker.voice
    lines = []
    manner = lru_cache(maxsize=None)(lambda who, words: manner_for(who, words, list(voices)))  # often the same for all
    for text, speaker, style in parts:
        turns = [(speaker, text)]
        if voices and not speaker:  # "Joe: ... Jane: ..." in one text
            before, turns = dialogue(text, list(voices))
            style = style or before
            if not turns:
                raise invalid(
                    "The text has no turns of the speakers. Give each part a speaker in its speech_metadata.", field
                )
        elif old and not style:
            style, text = split_prompt(text)
            turns = [(speaker, text)]
        for who, words in turns:
            if voices and who not in voices:
                raise invalid(f"There is no voice for the speaker '{who[:64]}'.", "generation_config.speech_config")
            words = re.sub(r"\|[^|\n]*\|", " ", words) if voices else words  # what the other one says at the same time
            line = service.speaker.line(our_tags(words), voice=voices.get(who, usual))
            lines.append(with_manner(line, manner(who, style or prompt)))
    return lines


def _pcm_tail(sound: Iterator[bytes], size: int = 960) -> Iterator[tuple[bytes, bool]]:
    """The pieces, and whether it is the last one. For that the last 20 ms are always kept back."""
    kept = b""
    for data in sound:
        kept += data
        if len(kept) > size:
            yield kept[:-size], False
            kept = kept[-size:]
    yield kept, True


# generateContent


def _generate(service: Service, name: str, body: dict[str, Any]) -> tuple[list[Line], str, int, float | None]:
    ask = proto.read(body, REQUEST)
    contents, config = ask.get("contents", []), ask.get("generation_config", {})
    if not contents:
        raise invalid("* GenerateContentRequest.contents: contents is not specified\n", "contents")
    if len([c for c in contents if c.get("parts")]) > 1 or any(c.get("role") == "model" for c in contents):
        raise invalid(f"Multiturn chat is not enabled for models/{name}", "contents")
    wanted = [m.upper() for m in config.get("response_modalities", ["AUDIO"])]
    if wanted != ["AUDIO"]:
        raise invalid(
            f"The requested combination of response modalities ({', '.join(wanted) or 'TEXT'}) is not supported by the "
            "model. "
            f"models/{name} accepts the following combination of response modalities:\n* AUDIO\n",
            "generation_config.response_modalities",
        )
    speech = config.get("speech_config", {})
    language = speech.get("language_code", "")
    check_language(language, "generation_config.speech_config.language_code", service.speaker.pro)
    parts = []
    for part in contents[0].get("parts", []):
        if "inline_data" in part or "file_data" in part:
            raise invalid(f"models/{name} accepts text only.", "contents")
        if part.get("text") and not part.get("thought"):
            data = part.get("speech_metadata", {})
            parts.append((part.get("text", ""), data.get("speaker", ""), data.get("style", "")))
    if not any(text.strip() for text, _, _ in parts):
        raise invalid("* GenerateContentRequest.contents[0].parts: contents.parts must not be empty.\n", "contents")
    many = speech.get("multi_speaker_voice_config", {}).get("speaker_voice_configs", [])
    cast = {c.get("speaker", ""): _voice_name(c.get("voice_config", {})) for c in many}
    prompt = " ".join(p.get("text", "") for p in ask.get("system_instruction", {}).get("parts", []))
    old = bool(_BEFORE_3_8.match(name))
    lines = _script(service, parts, cast, _voice_name(speech.get("voice_config", {})), prompt, old, "contents")
    form = config.get("response_format", {}).get("audio", {})
    if form.get("delivery", "INLINE") not in ("INLINE", "DELIVERY_UNSPECIFIED"):
        raise invalid("Audio can only be delivered inline.", "generation_config.response_format")
    kind = form.get("mime_type", _AUDIO[0])
    if kind == _AUDIO[0]:
        kind = "AUDIO_L16" if old else "AUDIO_WAV"
    return lines, kind if form.get("mime_type") else f"{kind}?", form.get("sample_rate") or 0, form.get("bit_rate")


def _encoder(kind: str, rate: int, bits: float | None, whole: bool) -> Callable[[], Encoder]:
    try:
        check(kind, rate)
    except Unsupported as e:
        raise invalid(str(e), "generation_config.response_format") from None
    return partial(new_encoder, kind, rate, kbps=bits / 1000 if bits else None, whole=whole)


async def generate(request: Request) -> Response:
    """POST /v1beta/models/{model}:generateContent and :streamGenerateContent"""
    service, method = service_of(request), request.path_params["method"]
    name = _model(request.path_params["model"])
    if method not in ("generateContent", "streamGenerateContent"):
        raise Refused("not found", "Method not found.")
    stream = method.startswith("stream")
    lines, kind, rate, bits = await asyncio.to_thread(_generate, service, name, await read_json(request))
    if kind.endswith("?"):  # nobody asked for a format
        kind = "AUDIO_L16" if stream else kind[:-1]
    form, media, usual = _KINDS[kind]
    rate = rate or usual
    encoder, media = _encoder(form, rate, bits, not stream), media.format(rate)
    number = uuid.uuid4().hex[:22]

    def answer(data: bytes, counter: Counter, last: bool) -> bytes:
        part = {"inlineData": {"mimeType": media, "data": SOUND}}
        candidate: dict[str, Any] = {"content": {"parts": [part], "role": "model"}, "index": 0}
        out: dict[str, Any] = {
            "candidates": [candidate],
            "modelVersion": service.speaker.model,
            "responseId": number,
        }
        if last:
            candidate["finishReason"] = "STOP"
            heard, said = sum(tokens(line.text) for line in lines), round(25 * counter.samples / service.speaker.rate)
            out["usageMetadata"] = {
                "promptTokenCount": heard,
                "candidatesTokenCount": said,
                "totalTokenCount": heard + said,
                "promptTokensDetails": [{"modality": "TEXT", "tokenCount": heard}],
                "candidatesTokensDetails": [{"modality": "AUDIO", "tokenCount": said}],
            }
        return json_with(data, out)

    def make(stopped: Stop) -> Generator[bytes, None, None]:
        counter = Counter()
        chunks = counter.count(service.speaker.say(lines, stopped))
        if not stream:
            chunks = kept(chunks, stopped.keep, bytes_per_second(form, rate, bits and bits / 1000))
            yield answer(b"".join(encoded(chunks, encoder)), counter, True)
            return
        sound = encoded(chunks, encoder)
        begun = False
        try:
            for data, last in _pcm_tail(sound):
                text = answer(data, counter, last)
                yield (
                    b"data: " + text + b"\r\n\r\n"
                    if events
                    else (b",\r\n" if begun else b"[") + text + (b"]" if last else b"")
                )
                begun = True
        except Exception:
            if not begun:
                raise
            text = bytes(refuse(Refused("failed", "The server had an error while making speech.")).body)
            yield b"data: " + text + b"\r\n\r\n" if events else b",\r\n" + text + b"]"

    events = request.query_params.get("alt") == "sse"
    headers = {"x-vivut-voice": lines[0].voice.id, "x-vivut-mood": lines[0].mood or "neutral"}
    return Speech(
        service,
        make,
        refuse,
        "text/event-stream" if stream and events else "application/json; charset=UTF-8",
        headers,
        whole=not stream,
    )


# interactions


_ERRORS = {
    "invalid": (400, "invalid_request"),
    "no key": (401, "authentication"),
    "wrong key": (401, "authentication"),
    "forbidden": (403, "permission_denied"),
    "not found": (404, "not_found"),
    "wrong method": (404, "not_found"),
    "too slow": (504, "deadline_exceeded"),
    "too large": (400, "invalid_request"),
    "busy": (429, "rate_limit_exceeded"),
    "failed": (500, "api_error"),
    "closing": (503, "service_unavailable"),
}
_SPEECH = {"voice": "string", "language": "string", "speaker": "string"}
INTERACTION: proto.Message = {
    "model": "string",
    "input": "any",
    "response_format": "any",
    "stream": "boolean",
    "store": "boolean",
    "background": "boolean",
    "system_instruction": "string",
    "previous_interaction_id": "string",
    "agent": "string",
    "generation_config": {
        "speech_config": "any",
        "temperature": "any",
        "top_p": "any",
        "seed": "any",
        "max_output_tokens": "any",
        "thinking_level": "any",
        "thinking_summaries": "any",
    },
    **{
        name: "any"
        for name in ("tools", "labels", "cache_control", "response_modalities", "response_mime_type", "service_tier")
    },
}
_FORM = {"type": "string", "mime_type": "string", "sample_rate": "integer", "bit_rate": "integer", "delivery": "string"}
_MIME = {
    "audio/wav": "AUDIO_WAV",
    "audio/l16": "AUDIO_L16",
    "audio/mp3": "AUDIO_MP3",
    "audio/ogg_opus": "AUDIO_OGG_OPUS",
    "audio/mulaw": "AUDIO_MULAW",
    "audio/alaw": "AUDIO_ALAW",
}


def refuse_interaction(e: Refused) -> Response:
    """An error as in https://aistudio.google.com/docs/api-errors."""
    status, code = _ERRORS[e.kind]
    return Json(
        {"error": {"code": e.code if e.code == "model_not_found" else code, "message": e.message}}, status, e.headers
    )


def _said(content: Any) -> Iterator[tuple[str, str, str]]:
    """(text, speaker, style) of the input: a string, contents, or steps with contents."""
    for item in content if isinstance(content, list) else [content]:
        if isinstance(item, str):
            yield clean(item), "", ""
        elif not isinstance(item, dict):
            raise invalid("The input has to be a string, a content, or a list of contents or steps.")
        elif item.get("type") == "user_input" or "content" in item and "text" not in item:
            yield from _said(item.get("content", []))
        elif item.get("type", "text") == "text" and isinstance(item.get("text"), str):
            notes = item.get("annotations")
            notes = [a for a in notes if isinstance(a, dict)] if isinstance(notes, list) else []
            about = next((a for a in notes if a.get("type") == "speech_metadata"), {})
            yield clean(item["text"]), clean(str(about.get("speaker") or "")), clean(str(about.get("style") or ""))
        else:
            raise invalid(
                f"The value '{str(item.get('type'))[:64]}' is not supported for 'type' at 'input'. "
                "Supported values: 'text', 'user_input'."
            )


async def interact(request: Request) -> Response:
    """POST /v1beta/interactions"""
    service, body = service_of(request), await read_json(request)
    return await asyncio.to_thread(_interact, service, body)


def _interact(service: Service, body: dict[str, Any]) -> Response:
    ask = proto.read(body, INTERACTION)
    name = ask.get("model", "").removeprefix("models/")
    if ask.get("agent") or not name:
        raise invalid("A model is needed, and agents are not available. Set 'model' to 'vivut-1.0'.")
    if not is_speech_model(name) or name.startswith(("tts-", "gpt-")):
        raise Refused("not found", f"Model '{name[:64]}' not found.", code="model_not_found")
    for field in ("background", "previous_interaction_id"):
        if ask.get(field):
            raise invalid(f"'{field}' is not possible: this server stores nothing.")
    parts = [p for p in _said(ask.get("input", [])) if p[0].strip()]
    if not parts:
        raise invalid("The input has no text.")
    given = ask.get("response_format") or {}
    form = next(
        (
            f
            for f in (given if isinstance(given, list) else [given])
            if isinstance(f, dict) and f.get("type", "audio") == "audio"
        ),
        None,
    )
    if form is None:
        raise invalid('The model makes audio only. Set \'response_format\' to {"type": "audio"}.')
    form = proto.read(form, _FORM, "response_format")
    if form.get("delivery", "inline") != "inline":
        raise invalid("Audio can only be delivered inline.")
    if (mime := form.get("mime_type", "").lower()) and mime not in _MIME:
        raise invalid(
            f"The value '{mime[:64]}' is not supported for 'mime_type' at 'response_format'. "
            f"Supported values: {', '.join(map(repr, _MIME))}."
        )
    speech = ask.get("generation_config", {}).get("speech_config") or []  # a list of voices, or an object with speakers
    if isinstance(speech, dict) and "speakers" in speech:
        message = {"speakers": [_SPEECH], "text_normalization": "string"}
        speakers = proto.read(speech, message, "generation_config.speech_config").get("speakers", [])
    else:
        speakers = proto.read({"speech_config": speech}, {"speech_config": [_SPEECH]}, "generation_config")[
            "speech_config"
        ]
    for s in speakers:
        check_language(s.get("language", ""), "generation_config.speech_config", service.speaker.pro)
    cast = {s["speaker"]: s.get("voice", "") for s in speakers if s.get("speaker")} if len(speakers) > 1 else {}
    one = speakers[0].get("voice", "") if speakers and not cast else ""
    if not cast:  # one voice reads everything, whoever says it
        parts = [(text, "", style) for text, _, style in parts]
    old, stream = bool(_BEFORE_3_8.match(name)), bool(ask.get("stream"))
    lines = _script(service, parts, cast, one, ask.get("system_instruction", ""), old, "input")
    kind = _MIME[mime] if mime else "AUDIO_L16" if stream or old else "AUDIO_WAV"
    rate = form.get("sample_rate") or _KINDS[kind][2]
    encoder = _encoder(_KINDS[kind][0], rate, form.get("bit_rate"), not stream)
    media = next(m for m, k in _MIME.items() if k == kind)
    number = f"v1_{uuid.uuid4().hex}{uuid.uuid4().hex[:16]}"
    began = _now()

    def sound_of(data: str) -> dict[str, Any]:
        return {
            "type": "audio",
            "data": data,
            "mime_type": media,
            "sample_rate": rate,
            "channels": 1,
        }

    def interaction(status: str, counter: Counter | None = None, data: str | None = None) -> dict[str, Any]:
        out: dict[str, Any] = {
            "id": number,
            "object": "interaction",
            "model": name,
            "status": status,
            "created": began,
            "updated": _now(),
        }
        if data is not None:
            out["steps"] = [{"type": "model_output", "content": [sound_of(data)]}]
        if counter:
            heard, spoken = sum(tokens(line.text) for line in lines), round(25 * counter.samples / service.speaker.rate)
            out["usage"] = {
                "total_tokens": heard + spoken,
                "total_input_tokens": heard,
                "total_output_tokens": spoken,
                "total_cached_tokens": 0,
                "total_thought_tokens": 0,
                "total_tool_use_tokens": 0,
                "input_tokens_by_modality": [{"modality": "text", "tokens": heard}],
                "output_tokens_by_modality": [{"modality": "audio", "tokens": spoken}],
            }
        return out

    def make(stopped: Stop) -> Generator[bytes, None, None]:
        counter = Counter()
        chunks = counter.count(service.speaker.say(lines, stopped))
        if not stream:
            bits = form.get("bit_rate")
            chunks = kept(chunks, stopped.keep, bytes_per_second(_KINDS[kind][0], rate, bits and bits / 1000))
            data = b"".join(encoded(chunks, encoder))
            yield json_with(data, interaction("completed", counter, SOUND))
            return
        sound = encoded(chunks, encoder)
        begun = False
        try:
            for data in sound:
                head = (
                    b""
                    if begun
                    else b"".join(
                        (
                            _event("interaction.created", interaction=interaction("in_progress")),
                            _event("interaction.status_update", interaction_id=number, status="in_progress"),
                            _event("step.start", index=0, step={"type": "model_output"}),
                        )
                    )
                )
                yield head + _event("step.delta", index=0, delta=sound_of(base64.b64encode(data).decode()))
                begun = True
        except Exception:
            if not begun:
                raise
            yield (
                _event("error", error={"code": "api_error", "message": "The server had an error while making speech."})
                + _DONE
            )
            return
        yield (
            _event("step.stop", index=0)
            + _event("interaction.completed", interaction=interaction("completed", counter))
            + _DONE
        )

    headers = {"x-vivut-voice": lines[0].voice.id, "x-vivut-mood": lines[0].mood or "neutral"}
    return Speech(
        service,
        make,
        refuse_interaction,
        "text/event-stream" if stream else "application/json; charset=UTF-8",
        headers,
        whole=not stream,
    )


_DONE = b"event: done\ndata: [DONE]\n\n"


def _event(kind: str, **data: Any) -> bytes:
    return f"event: {kind}\ndata: {json.dumps({**data, 'event_type': kind}, separators=(',', ':'))}\n\n".encode()


def _now() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


async def no_interaction(_: Request) -> Response:
    """GET, POST and DELETE /v1beta/interactions/..."""
    raise Refused("not found", "Interaction not found. This server stores nothing.")


# voices and models


async def voices(request: Request) -> Response:
    """GET /v1beta/voices, with its filters."""
    query, found = request.query_params, []
    for v in service_of(request).speaker.names.voices:
        accent = {"north": "Northern", "south": "Southern"}.get(v.region, "")
        about = {
            "language_code": LANGUAGE,
            "region_code": "VN",
            "accent": accent,
            "gender": v.gender,
            "type": "prebuilt",
        }
        described = {
            "id": v.id,
            "display_name": v.name,
            **about,
            "description": f"A Vietnamese {'woman' if v.gender == 'female' else 'man'}"
            + (f" from the {v.region}." if v.region else "."),
        }
        filters = {name: {x.lower() for x in query.getlist(name)} for name in (*about, "pitch", "persona", "context")}
        if any(wanted and about.get(name, "").lower() not in wanted for name, wanted in filters.items()):
            continue
        if query.get("search", "").lower() in f"{v.name} {described['description']}".lower():
            found.append(described)
    return Json({"voices": found})


def _about_model(name: str) -> dict[str, Any]:
    return {
        "name": f"models/{name}",
        "baseModelId": name,
        "version": "1.0",
        "displayName": "ViVut-Pro-1.0" if name == MODELS["pro"] else "ViVut-1.0",
        "description": "Vietnamese speech, made by this server.",
        "inputTokenLimit": LONGEST,
        "outputTokenLimit": 16384,
        "supportedGenerationMethods": ["generateContent", "streamGenerateContent"],
    }


async def models(request: Request) -> Response:
    """GET /v1beta/models"""
    return Json({"models": [_about_model(n) for n in (service_of(request).speaker.model, *GEMINI_MODELS)]})


async def model(request: Request) -> Response:
    """GET /v1beta/models/{model}"""
    return Json(_about_model(_model(request.path_params["model"])))
