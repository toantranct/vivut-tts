"""What is ViVút's own beside the WebSocket: the page, the health check, and the spoken form of a text."""

from __future__ import annotations

import json
import re
from functools import lru_cache
from pathlib import Path

from starlette.requests import Request
from starlette.responses import HTMLResponse, Response

from vivut import Voice, __version__, normalize

from .errors import Json, Refused
from .names import MODEL
from .service import read_json, service_of
from .speaker import clean

LONGEST = 20_000  # characters


def refuse(e: Refused) -> Response:
    return Json({"error": {"code": e.code or e.kind.replace(" ", "_"), "message": e.message}}, e.status, e.headers)


async def health(request: Request) -> Response:
    """GET /health: 200 when it can speak, 503 before that and while it shuts down."""
    service = service_of(request)
    ready = hasattr(service, "speaker") and not service.jobs.closing
    return Json(
        {
            "status": "ok" if ready else "unavailable",
            "version": __version__,
            "model": service.speaker.model if hasattr(service, "speaker") else MODEL,
            "speaking": service.jobs.turns.busy,
            "waiting": service.jobs.turns.waiting,
            "conversations": len(service.conversations),
        },
        200 if ready else 503,
        {"cache-control": "no-store"},
    )


async def spoken(request: Request) -> Response:
    """POST /v1/normalize: {"text": "Giá 1,5tr"} gives {"normalized": "..."}, the words that the voice would read."""
    service, body = service_of(request), await read_json(request)
    text = body.get("text", body.get("input"))
    if not isinstance(text, str):
        raise Refused("invalid", 'The body needs a "text", which is a string.', field="text")
    if len(text) > service.limit(LONGEST):
        raise Refused(
            "invalid", f"The text has {len(text)} characters. The limit is {service.limit(LONGEST)}.", field="text"
        )
    return Json({"normalized": await service.read(normalize, clean(text), "pro" if service.speaker.pro else "light")})


@lru_cache(maxsize=4)
def _page(language: str, pro: bool) -> str:
    """The page in one language. In the file both stand side by side: [[tiếng Việt||English]]. A line that is only true for
    one edition begins with <li class="light"> or <li class="pro">."""
    text = Path(__file__).with_name("page.html").read_text(encoding="utf-8")
    text = re.sub(rf'^<li class="{"light" if pro else "pro"}">.*\n', "", text, flags=re.M)
    return re.sub(r"\[\[(.*?)\|\|(.*?)\]\]", lambda m: m[1 if language == "vi" else 2], text, flags=re.S)


def _about(voice: Voice, language: str) -> str:
    sex, region = (
        {"female": ("nữ", "woman"), "male": ("nam", "man")}[voice.gender],
        {"north": ("miền Bắc", "North"), "south": ("miền Nam", "South")},
    )
    which = 0 if language == "vi" else 1
    return ", ".join([sex[which], *([region[voice.region][which]] if voice.region in region else [])])


async def page(request: Request) -> Response:
    """GET /: what there is, with examples, and a place to try it."""
    service = service_of(request)
    language = request.query_params.get("lang") or (
        "vi" if "vi" in request.headers.get("accept-language", "vi").lower() else "en"
    )
    language = "vi" if language == "vi" else "en"
    voices = [
        {
            "id": v.id,
            "name": v.name,
            "about": _about(v, language),
            "names": [", ".join(n.split()) for n in service.speaker.names.alike.get(v.id, ("",) * 3)],
        }
        for v in service.speaker.names.voices
    ]
    data = json.dumps({"voices": voices, "key": bool(service.settings.api_key)}, ensure_ascii=False).replace(
        "<", "\\u003c"
    )
    policy = (
        "default-src 'none'; script-src 'unsafe-inline'; style-src 'unsafe-inline'; img-src data:; media-src blob:; "
        "connect-src 'self' ws: wss:; base-uri 'none'; form-action 'none'; frame-ancestors 'none'"
    )
    page = _page(language, service.speaker.pro)
    if service.speaker.pro:  # the examples need a voice that there is
        page = page.replace("mai-anh", voices[0]["id"]).replace("vivut-1.0", service.speaker.model)
    return HTMLResponse(
        page.replace("{{data}}", data).replace("{{version}}", __version__),
        headers={"content-security-policy": policy, "referrer-policy": "no-referrer", "cache-control": "no-cache"},
    )


async def description(request: Request) -> Response:
    """GET /openapi.json"""
    from .openapi import describe

    speaker = service_of(request).speaker
    moods = tuple(dict.fromkeys(m for v in speaker.names.voices for m in v.moods))
    described = describe(moods, tuple(v.id for v in speaker.names.voices), speaker.model, speaker.pro)
    return Json({**described, "servers": [{"url": request.scope.get("root_path") or "/"}]})
