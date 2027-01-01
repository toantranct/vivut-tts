"""The server in the words of OpenAPI 3.1, made from the same tables as the server itself."""

from __future__ import annotations

from functools import lru_cache
from typing import Any

from vivut import __version__

from . import gemini, google_cloud, openai_api
from .conversation import FORMATS, SETTINGS, WISHES
from .names import GEMINI_MODELS, MODEL, OPENAI_MODELS, OPENAI_VOICES, VOICES

OURS = tuple(VOICES)
SAID = "Xin chào! Hôm nay bạn thế nào?"


def _object(properties: dict[str, Any], *required: str, **more: Any) -> dict[str, Any]:
    return {"type": "object", "properties": properties, **({"required": list(required)} if required else {}), **more}


def _text(description: str = "", **more: Any) -> dict[str, Any]:
    return {"type": "string", **({"description": description} if description else {}), **more}


def _number(low: float, high: float, usual: float, description: str) -> dict[str, Any]:
    return {"type": "number", "minimum": low, "maximum": high, "default": usual, "description": description}


def _schema_of(kind: Any) -> dict[str, Any]:
    """The schema for a message of proto.py, with the names as Google's documentation writes them."""
    if isinstance(kind, dict):

        def camel(name: str) -> str:
            first, *rest = name.split("_")
            return first + "".join(w.title() for w in rest)

        return _object({camel(k): _schema_of(v) for k, v in kind.items()})
    if isinstance(kind, list):
        return {"type": "array", "items": _schema_of(kind[0])}
    if isinstance(kind, tuple):
        return {"type": "string", "enum": [k for k in kind if k and "UNSPECIFIED" not in k]}
    return {} if kind == "any" else {"type": kind}


def _speech(moods: tuple[str, ...], voices: tuple[str, ...], model: str, pro: bool) -> dict[str, Any]:
    wishes = {
        "pace": _number(-3, 3, 0, "Not in OpenAI's interface. How fast the voice reads by its own choice."),
        "liveliness": _number(-3, 3, 0, "Not in OpenAI's interface. How much the voice goes up and down."),
        "seed": {"type": "integer", "minimum": 0, "description": "Not in OpenAI's interface. The same one gives the same reading."},
    }
    return _object(
        {
            "model": _text("Any of these names is the same voice.", examples=[model, *OPENAI_MODELS]),
            "input": _text(
                "The text, Vietnamese" + (", English, or both." if pro else "."), minLength=1, maxLength=openai_api.LONGEST
            ),
            "voice": {
                "oneOf": [
                    _text("Ours, or a name of OpenAI or Google.", examples=[*voices, *OPENAI_VOICES]),
                    _object({"id": _text()}, "id"),
                ]
            },
            "instructions": _text(
                'Chooses the pace, and as an experiment a mood, by a few words such as "slowly" or "giọng buồn".',
                maxLength=openai_api.LONGEST,
            ),
            "response_format": {"type": "string", "enum": list(openai_api.FORMATS), "default": "mp3"},
            "speed": _number(openai_api.SLOWEST, openai_api.FASTEST, 1, "1 is the normal speed."),
            "stream_format": {"type": "string", "enum": ["audio", "sse"], "default": "audio"},
            **({"mood": _text("Not in OpenAI's interface. Experimental.", enum=list(moods))} if moods else {}),
            **(wishes if pro else {}),
        },
        "model",
        "input",
        "voice",
        additionalProperties=False,
    )


_ERRORS = {
    "OpenAIError": _object(
        {
            "error": _object(
                {
                    "message": _text(),
                    "type": _text(),
                    "param": {"type": ["string", "null"]},
                    "code": {"type": ["string", "null"]},
                }
            )
        }
    ),
    "GoogleError": _object(
        {
            "error": _object(
                {
                    "code": {"type": "integer"},
                    "message": _text(),
                    "status": _text(),
                    "details": {"type": "array", "items": {"type": "object"}},
                }
            )
        }
    ),
    "Error": _object({"error": _object({"code": _text(), "message": _text()})}),
}
_WHY = {
    400: "The request is wrong. The message tells what.",
    401: "No key, or a wrong one.",
    403: "No key, or a page of a site that is not allowed.",
    429: "Too many at once. Retry-After tells after how many seconds to try again.",
}


def _refusals(form: str, *codes: int) -> dict[str, Any]:
    out = {}
    for code in codes:
        out[str(code)] = {
            "description": _WHY[code],
            "content": {"application/json": {"schema": {"$ref": f"#/components/schemas/{form}"}}},
        }
        if code == 429:
            out["429"]["headers"] = {"Retry-After": {"schema": {"type": "integer"}, "description": "Seconds"}}
    return out


def _post(
    tag: str,
    summary: str,
    schema: Any,
    example: Any,
    answer: dict[str, Any],
    form: str,
    description: str = "",
    parameters: Any = (),
) -> dict[str, Any]:
    codes = (400, 401, 429) if form != "GoogleError" else (400, 403, 429)
    return {
        "post": {
            "tags": [tag],
            "summary": summary,
            **({"description": description} if description else {}),
            **({"parameters": list(parameters)} if parameters else {}),
            "requestBody": {"required": True, "content": {"application/json": {"schema": schema, "example": example}}},
            "responses": {"200": answer, **_refusals(form, *codes)},
        }
    }


def _get(
    tag: str,
    summary: str,
    parameters: Any = (),
    description: str = "",
    media: str = "application/json",
    free: bool = False,
) -> dict[str, Any]:
    return {
        "get": {
            "tags": [tag],
            "summary": summary,
            **({"description": description} if description else {}),
            **({"parameters": list(parameters)} if parameters else {}),
            **({"security": []} if free else {}),
            "responses": {"200": {"description": "OK", "content": {media: {}}}},
        }
    }


def _json(description: str, schema: Any = None) -> dict[str, Any]:
    return {"description": description, "content": {"application/json": {"schema": schema or {"type": "object"}}}}


def _in(place: str, name: str, schema: Any = None, description: str = "", example: Any = None) -> dict[str, Any]:
    return {
        "in": place,
        "name": name,
        "required": place == "path",
        "schema": schema or {"type": "string"},
        **({"description": description} if description else {}),
        **({"example": example} if example is not None else {}),
    }


@lru_cache(maxsize=4)
def describe(
    moods: tuple[str, ...], ours: tuple[str, ...] = OURS, name: str = MODEL, pro: bool = False
) -> dict[str, Any]:
    """``moods``, ``ours`` (the voices) and ``name`` are those of the model that is in use."""
    binary = {"type": "string", "format": "binary"}
    cloud = {
        "input": {"text": SAID},
        "voice": {"languageCode": "vi-VN", "name": "vi-VN-Wavenet-A"},
        "audioConfig": {"audioEncoding": "MP3"},
    }
    asked = {
        "contents": [{"role": "user", "parts": [{"text": SAID}]}],
        "generationConfig": {"responseModalities": ["AUDIO"], "speechConfig": {"voiceConfig": {"voice": "Kore"}}},
    }
    interaction = {
        "model": GEMINI_MODELS[0],
        "input": SAID,
        "response_format": {"type": "audio"},
        "generation_config": {"speech_config": [{"voice": "Kore"}]},
    }
    synthesize = _post(
        "Google Cloud Text-to-Speech",
        "Read a text or SSML",
        _schema_of(google_cloud.REQUEST),
        cloud,
        _json("The sound in base64", _object({"audioContent": _text(contentEncoding="base64")})),
        "GoogleError",
        f"At most {google_cloud.LONGEST} bytes of text. languageCode has to be vi-VN. Voices: those of /v1/voices, and "
        "the names of Google's Vietnamese voices.",
    )
    voices = _get("Google Cloud Text-to-Speech", "List the voices", [_in("query", "languageCode", example="vi-VN")])
    model = _in(
        "path", "model", description="Every name of a speech model of Gemini, or ours.", example=GEMINI_MODELS[0]
    )
    generated = {
        "description": "The sound in base64: WAV, or L16 for the models before Gemini 3.8",
        "content": {"application/json": {"schema": {"type": "object"}}},
    }
    paths: dict[str, Any] = {
        "/v1/audio/speech": _post(
            "OpenAI",
            "Create speech",
            _speech(moods, ours, name, pro),
            {"model": "gpt-4o-mini-tts", "voice": "nova", "input": SAID},
            {
                "description": "The sound, sent while it is being made",
                "headers": {
                    "x-vivut-voice": {"schema": {"type": "string"}, "description": "Who speaks"},
                    "x-vivut-mood": {"schema": {"type": "string"}, "description": "In which mood"},
                },
                "content": {
                    **{media: {"schema": binary} for media in openai_api.FORMATS.values()},
                    "text/event-stream": {
                        "schema": _text("Events speech.audio.delta with sound in base64, then speech.audio.done")
                    },
                },
            },
            "OpenAIError",
        ),
        "/v1/models": _get(
            "OpenAI",
            "List models",
            [
                _in("query", "limit", {"type": "integer", "minimum": 1, "maximum": 10000}),
                _in("query", "order", {"type": "string", "enum": ["asc", "desc"]}),
                _in("query", "after"),
            ],
        ),
        "/v1/models/{model}": _get("OpenAI", "Retrieve model", [_in("path", "model", example=name)]),
        "/v1/audio/voices": _get(
            "OpenAI",
            "List the voices",
            description="Not a part of OpenAI's interface. Programs with a menu of voices ask for it.",
        ),
        "/v1/text:synthesize": synthesize,
        "/v1beta1/text:synthesize": {
            "post": {**synthesize["post"], "summary": "Read a text or SSML, with the times of its marks"}
        },
        "/v1/voices": voices,
        "/v1beta1/voices": voices,
        "/v1beta/models/{model}:generateContent": _post(
            "Gemini", "Read a text", _schema_of(gemini.REQUEST), asked, generated, "GoogleError", parameters=[model]
        ),
        "/v1beta/models/{model}:streamGenerateContent": _post(
            "Gemini",
            "Read a text, piece by piece",
            _schema_of(gemini.REQUEST),
            asked,
            {
                "description": "Pieces of L16, 24 kHz, in base64",
                "content": {
                    "text/event-stream": {"schema": _text()},
                    "application/json": {"schema": {"type": "array", "items": {"type": "object"}}},
                },
            },
            "GoogleError",
            parameters=[
                model,
                _in(
                    "query",
                    "alt",
                    {"type": "string", "enum": ["sse", "json"]},
                    "sse for events, otherwise a JSON array",
                    "sse",
                ),
            ],
        ),
        "/v1beta/interactions": _post(
            "Gemini",
            "Create an interaction",
            _object(
                {
                    "model": _text(examples=list(GEMINI_MODELS)),
                    "input": {"description": "A text, contents, or steps with contents"},
                    "stream": {"type": "boolean"},
                    "response_format": _object(
                        {
                            "type": {"const": "audio"},
                            "mime_type": {"type": "string", "enum": list(gemini._MIME)},
                            "sample_rate": {"type": "integer"},
                            "bit_rate": {"type": "integer"},
                        }
                    ),
                    "generation_config": _object(
                        {
                            "speech_config": {
                                "description": '[{"voice": "Kore"}], or {"speakers": [...]} for two speakers'
                            }
                        }
                    ),
                },
                "model",
                "input",
            ),
            interaction,
            _json("An interaction with the sound in base64, or events if stream is true"),
            "Error",
        ),
        "/v1beta/voices": _get(
            "Gemini",
            "List the voices",
            [_in("query", n) for n in ("language_code", "region_code", "gender", "accent", "search")],
        ),
        "/v1beta/models": _get("Gemini", "List models"),
        "/v1beta/models/{model}": _get("Gemini", "Get a model", [model]),
        "/v1/stream": {
            "get": {
                "tags": ["ViVút"],
                "summary": "WebSocket: words of a language model in, sound out",
                "description": 'Send {"type": "text", "text": "..."}, then {"type": "end"}. Sound comes as binary messages '
                'between the messages "start" and "end". '
                '{"type": "cancel"} makes it silent and tells what has been heard. Also: flush, played, start.',
                "parameters": [
                    _in("query", n, {"type": "string", "enum": list(FORMATS)} if n == "format" else None)
                    for n in (*SETTINGS, *(WISHES if pro else ()))
                    if n != "id"
                ]
                + [_in("query", "key", description="The key, for browsers, which cannot send a header here.")],
                "responses": {"101": {"description": "Switching to the WebSocket protocol"}},
            }
        },
        "/v1/normalize": _post(
            "ViVút",
            "The words that will be read",
            _object({"text": _text(maxLength=20_000)}, "text"),
            {"text": "Giá 1,5tr/tháng, hẹn 7h30"},
            _json("The text in words", _object({"normalized": _text()})),
            "Error",
        ),
        "/health": _get("ViVút", "Whether the server is ready", free=True),
        "/openapi.json": _get("ViVút", "This description", free=True),
        "/": _get(
            "ViVút",
            "A page with examples, and a place to try it",
            [_in("query", "lang", {"type": "string", "enum": ["vi", "en"]})],
            media="text/html",
            free=True,
        ),
    }
    paths["/v1/interactions"] = paths["/v1beta/interactions"]
    return {
        "openapi": "3.1.0",
        "info": {
            "title": "ViVút",
            "version": __version__,
            "summary": "Vietnamese speech, compatible with OpenAI, Google Cloud Text-to-Speech and Gemini",
            "description": "The names of these services belong to their owners. This server is not connected with them.",
            "license": {"name": "Apache License 2.0", "identifier": "Apache-2.0"},
        },
        "security": [{}, {"bearer": []}, {"google": []}, {"query": []}],
        "tags": [{"name": n} for n in ("OpenAI", "Google Cloud Text-to-Speech", "Gemini", "ViVút")],
        "paths": paths,
        "components": {
            "schemas": _ERRORS,
            "securitySchemes": {
                "bearer": {
                    "type": "http",
                    "scheme": "bearer",
                    "description": "Only if the server has a key (VIVUT_API_KEY)",
                },
                "google": {"type": "apiKey", "in": "header", "name": "x-goog-api-key"},
                "query": {"type": "apiKey", "in": "query", "name": "key"},
            },
        },
    }
