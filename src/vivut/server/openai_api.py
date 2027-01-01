"""The interface of OpenAI: "Create speech" and "List models".

Taken from OpenAI's specification (https://github.com/openai/openai-openapi, openapi.json of 23 December 2026) and its
guide (https://developers.openai.com/api/docs/guides/text-to-speech, read on 24 December 2026). The errors are worded
like those of its services. According to the same pages, OpenAI shuts down its own speech models on 6 January 2027.

What is different here:

* ``mood`` is one more parameter. ``instructions`` choose a mood and a speed by the rules in manner.py.
* With ViVút Pro there are also ``pace``, ``liveliness`` and ``seed``, as in the Python package.
* The numbers of tokens in ``usage`` are estimates: a token for each word and mark, and 20 for a second of sound.
"""

from __future__ import annotations

import base64
import json
import re
from collections.abc import Generator, Iterator
from typing import Any

import numpy as np
from starlette.requests import Request
from starlette.responses import Response

from .encode import Unsupported, bytes_per_second, check, new_encoder
from .errors import Json, Refused
from .jobs import Stop
from .manner import understand
from .names import CREATED, OPENAI_MODELS, OPENAI_VOICES, is_speech_model, mood_id
from .service import Speech, read_json, service_of
from .speaker import Counter, check_script, clean, encoded, kept

LONGEST = 4096  # characters of ``input`` and of ``instructions``
SLOWEST, FASTEST = 0.25, 4.0
FORMATS = {
    "mp3": "audio/mpeg",
    "opus": "audio/opus",
    "aac": "audio/aac",
    "flac": "audio/flac",
    "wav": "audio/wav",
    "pcm": "audio/pcm",
}
PARAMETERS = ("model", "input", "voice", "instructions", "response_format", "speed", "stream_format", "mood")
WISHES = ("pace", "liveliness", "seed")  # for ViVút Pro
_TYPES = {
    "invalid": "invalid_request_error",
    "not found": "invalid_request_error",
    "busy": "rate_limit_error",
    "failed": "server_error",
    "closing": "service_unavailable_error",
}
_CODES = {"busy": "slow_down", "closing": "server_is_overloaded", "failed": None}


def refuse(e: Refused) -> Response:
    error = {
        "message": e.message,
        "type": _TYPES.get(e.kind, "invalid_request_error"),
        "param": e.field,
        "code": e.code or _CODES.get(e.kind),
    }
    return Json({"error": error}, e.status, e.headers)


# Reading the parameters


def _wrong(field: str, code: str, message: str) -> Refused:
    return Refused("invalid", message, field=field, code=code)


def _listed(values: tuple[str, ...] | dict[str, Any]) -> str:
    *first, last = (f"'{v}'" for v in values)
    return f"{', '.join(first)}, and {last}"


def _kind(value: Any) -> str:
    names = {
        bool: "a boolean",
        int: "an integer",
        float: "a decimal",
        str: "a string",
        list: "an array",
        dict: "an object",
    }
    return "null" if value is None else names.get(type(value), "something else")


def _text(body: dict[str, Any], name: str, longest: int | None = None, required: bool = False) -> str:
    value = body.get(name)
    if value is None:
        if required:
            raise _wrong(name, "missing_required_parameter", f"Missing required parameter: '{name}'.")
        return ""
    if not isinstance(value, str):
        raise _wrong(
            name, "invalid_type", f"Invalid type for '{name}': expected a string, but got {_kind(value)} instead."
        )
    if longest and len(value) > longest:
        raise _wrong(
            name,
            "string_above_max_length",
            f"Invalid '{name}': string too long. Expected a string with maximum length "
            f"{longest}, but got a string with length {len(value)} instead.",
        )
    return clean(value)


def _choice(body: dict[str, Any], name: str, choices: Any, usual: str) -> str:
    value = _text(body, name) or usual
    if value not in choices:
        raise _wrong(
            name, "invalid_value", f"Invalid value: '{value[:64]}'. Supported values are: {_listed(tuple(choices))}."
        )
    return value


def _speed(body: dict[str, Any]) -> float:
    value = body.get("speed")
    if value is None:
        return 1.0
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise _wrong(
            "speed", "invalid_type", f"Invalid type for 'speed': expected a decimal, but got {_kind(value)} instead."
        )
    if not value >= SLOWEST:
        raise _wrong(
            "speed",
            "decimal_below_min_value",
            f"Invalid 'speed': decimal below minimum value. Expected a value >= {SLOWEST}, but got {value} instead.",
        )
    if value > FASTEST:
        raise _wrong(
            "speed",
            "decimal_above_max_value",
            f"Invalid 'speed': decimal above maximum value. Expected a value <= {FASTEST}, but got {value} instead.",
        )
    return float(value)


def _wishes(body: dict[str, Any]) -> tuple[tuple[str, float], ...]:
    """What only ViVút Pro knows. The package says which numbers are possible."""
    given = [(name, body[name]) for name in WISHES if body.get(name) is not None]
    for name, value in given:
        if isinstance(value, bool) or not isinstance(value, int if name == "seed" else (int, float)):
            kind = "an integer" if name == "seed" else "a decimal"
            raise _wrong(name, "invalid_type", f"Invalid type for '{name}': expected {kind}, but got {_kind(value)} instead.")
    return tuple(given)


def no_model(name: str) -> Refused:
    return Refused(
        "not found",
        f"The model '{name[:64]}' does not exist or you do not have access to it.",
        field="model",
        code="model_not_found",
    )


def tokens(text: str) -> int:
    """About as many as there are words and marks: nobody pays for them here."""
    return len(re.findall(r"\w+|[^\w\s]", text))


# The endpoints


async def speech(request: Request) -> Response:
    """POST /v1/audio/speech"""
    service, body = service_of(request), await read_json(request)
    for name in body:
        if name not in PARAMETERS + WISHES:
            raise _wrong(name[:64], "unknown_parameter", f"Unknown parameter: '{name[:64]}'.")
    model = _text(body, "model", required=True)
    if not is_speech_model(model):
        raise no_model(model)
    text = _text(body, "input", service.limit(LONGEST), required=True)
    if not text:
        raise _wrong(
            "input",
            "empty_string",
            "Invalid 'input': empty string. Expected a string with minimum length 1, but got an empty string instead.",
        )
    check_script(text, "input")
    names = service.speaker.names
    chosen = body.get("voice")
    if isinstance(chosen, dict):  # {"id": "..."}, for voices that people make themselves
        chosen = _text(chosen, "id", required=True)
    else:
        chosen = _text(body, "voice", required=True)
    voice = names.find(chosen)
    if voice is None:
        ours = tuple(v.id for v in names.voices)
        raise _wrong(
            "voice",
            "invalid_value",
            f"Invalid value: '{chosen[:64]}'. Supported values are: {_listed(ours + OPENAI_VOICES)}.",
        )
    kind = _choice(body, "response_format", FORMATS, "mp3")
    events = _choice(body, "stream_format", ("sse", "audio"), "audio") == "sse"
    manner = understand(_text(body, "instructions", LONGEST))
    mood = mood_id(_text(body, "mood")) if body.get("mood") else manner.mood if manner.mood in voice.moods else ""
    wishes = _wishes(body)
    line = service.speaker.line(
        text, voice=voice, mood=mood, speed=min(max(_speed(body) * manner.speed, SLOWEST), FASTEST), wishes=wishes
    )
    try:
        service.speaker.tts.live(voice=voice, mood=mood or None, **dict[str, Any](wishes))
    except ValueError as e:
        about = next((name for name, _ in wishes if name in str(e)), "mood")
        raise _wrong(about, "invalid_value", str(e)) from None
    # The head of a FLAC file has its length, and readers such as soundfile fail without it. It is for archives, so it is
    # sent when it is complete. All others leave piece by piece.
    whole = kind == "flac"
    try:
        check(kind)
    except Unsupported as e:
        raise _wrong("response_format", "unsupported_value", str(e)) from None

    def make(stopped: Stop) -> Generator[bytes, None, None]:
        counter = Counter()
        chunks: Iterator[np.ndarray] = counter.count(service.speaker.say([line], stopped))
        if whole:
            chunks = kept(chunks, stopped.keep, bytes_per_second(kind, service.speaker.rate))
        sound = encoded(chunks, lambda: new_encoder(kind, whole=whole))
        if not events:
            yield from sound
            return
        begun = False
        try:
            for data in sound:
                begun = True
                yield _event({"type": "speech.audio.delta", "audio": base64.b64encode(data).decode()})
        except Exception:
            if not begun:
                raise
            yield _event(
                {
                    "type": "error",
                    "error": {
                        "type": "server_error",
                        "code": None,
                        "param": None,
                        "message": "The server had an error while making speech.",
                    },
                }
            )
            return
        heard, said = tokens(text), round(20 * counter.samples / service.speaker.rate)
        yield _event(
            {
                "type": "speech.audio.done",
                "usage": {"input_tokens": heard, "output_tokens": said, "total_tokens": heard + said},
            }
        )

    headers = {"x-vivut-voice": voice.id, "x-vivut-mood": line.mood or "neutral"}
    media = "text/event-stream; charset=utf-8" if events else FORMATS[kind]
    return Speech(service, make, refuse, media, headers, whole=whole and not events)


def _event(data: dict[str, Any]) -> bytes:
    return f"data: {json.dumps(data, separators=(',', ':'))}\n\n".encode()


def _model(name: str) -> dict[str, Any]:
    return {"id": name, "object": "model", "created": CREATED, "owned_by": "vivut", "shutdown_date": None}


async def models(request: Request) -> Response:
    """GET /v1/models: ours, and the names of OpenAI that it answers to."""
    query = request.query_params
    names = [service_of(request).speaker.model, *OPENAI_MODELS]
    if (order := query.get("order", "desc")) not in ("asc", "desc"):
        raise _wrong(
            "order", "invalid_value", f"Invalid value: '{order[:64]}'. Supported values are: 'asc', and 'desc'."
        )
    if order == "asc":
        names.reverse()
    if after := query.get("after"):
        if after not in names:
            raise _wrong("after", "invalid_value", f"The model '{after[:64]}' is not in the list.")
        names = names[names.index(after) + 1 :]
    try:
        limit = int(query.get("limit", "10000"))
    except ValueError:
        limit = 0
    if not 1 <= limit <= 10000:
        raise _wrong("limit", "invalid_value", "Invalid 'limit': expected an integer from 1 to 10000.")
    shown = names[:limit]
    return Json(
        {
            "object": "list",
            "data": [_model(n) for n in shown],
            "first_id": shown[0] if shown else None,
            "last_id": shown[-1] if shown else None,
            "has_more": len(names) > limit,
        }
    )


async def model(request: Request) -> Response:
    """GET /v1/models/{model}"""
    name = request.path_params["model"]
    if not is_speech_model(name) or name.startswith("gemini"):
        raise no_model(name)
    return Json(_model(name))


async def voices(request: Request) -> Response:
    """GET /v1/audio/voices: not a part of OpenAI's interface, but programs with a menu of voices ask compatible
    servers for it, for example Open WebUI."""
    ours = service_of(request).speaker.names.voices
    return Json(
        {
            "voices": [
                {
                    "id": v.id,
                    "name": v.name,
                    "gender": v.gender,
                    "region": v.region,
                    "language": "vi-VN",
                    "moods": list(v.moods),
                }
                for v in ours
            ]
        }
    )
