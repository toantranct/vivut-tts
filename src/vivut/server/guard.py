"""At the door: who may come in, and one line in the log for each, without texts, keys or addresses."""

from __future__ import annotations

import asyncio
import contextlib
import hmac
import logging
import re
import time
import uuid
from urllib.parse import parse_qs, quote

from starlette.datastructures import Headers, MutableHeaders
from starlette.responses import Response
from starlette.types import ASGIApp, Message, Receive, Scope, Send

from .errors import Refused
from .settings import Settings, name_of

log = logging.getLogger("vivut.server")
# Nothing in them is secret. Open WebUI asks for the voices without a key.
OPEN = ("/", "/health", "/openapi.json", "/v1/audio/voices")
_REST = 16 << 20, 2.0  # bytes and seconds of a request that is refused which are still taken in
_SITE = re.compile(r"https?://((?:\[[0-9a-f:.]+\]|[^/\\@:\[\]\s]+)(?::\d{1,5})?)")
_LOCAL = ("127.0.0.1", "localhost", "[::1]")
_SHOWN = "x-request-id, x-vivut-voice, x-vivut-mood, retry-after"


def place(scope: Scope) -> str:
    """The address as this application knows it: it can be mounted below a path of another one."""
    path, root = scope["path"], scope.get("root_path", "").rstrip("/")
    return (path[len(root) :] or "/") if root and f"{path}/".startswith(f"{root}/") else path


def key_of(scope: Scope) -> str | None:
    """The key as OpenAI, Google Cloud, Gemini or Azure send it. Browsers cannot give a WebSocket any header."""
    headers = Headers(scope=scope)
    word, _, token = headers.get("authorization", "").partition(" ")
    if word.lower() == "bearer" and token.strip():
        return token.strip()
    for name in ("x-goog-api-key", "api-key"):
        if headers.get(name):
            return headers[name]
    query = parse_qs(scope.get("query_string", b"").decode("latin-1"))
    return next((query[name][0] for name in ("key", "api_key") if name in query), None)


class Guard:
    """Checks the host, the origin and the key. Answers the questions that browsers ask first (CORS)."""

    def __init__(self, app: ASGIApp, settings: Settings):
        self.app, self.settings = app, settings

    async def __call__(self, scope: Scope, receive: Receive, send: Send) -> None:
        if scope["type"] not in ("http", "websocket"):
            return await self.app(scope, receive, send)
        began, status, size, first = time.perf_counter(), 0, 0, 0.0
        origin, number = self._origin(scope), f"req_{uuid.uuid4().hex}"
        complete = scope["type"] != "http" or scope["method"] in ("GET", "HEAD", "OPTIONS")  # the request is here

        async def heard() -> Message:
            nonlocal complete, status
            message = await receive()
            complete = complete or not message.get("more_body")
            if message["type"] == "websocket.disconnect":
                status = status or message.get("code", 0)
            return message

        async def rest() -> None:
            left = _REST[0]
            while not complete and left > 0:
                left -= len((await heard()).get("body", b""))

        async def watched(message: Message) -> None:
            nonlocal status, size, first
            if message["type"] == "http.response.start":
                status = message["status"]
                if not complete and status != 408:
                    # Who is still sending would see a broken connection instead of the answer.
                    with contextlib.suppress(asyncio.TimeoutError):
                        await asyncio.wait_for(rest(), _REST[1])
                headers = MutableHeaders(raw=message.setdefault("headers", []))
                headers["x-request-id"] = number
                headers["x-content-type-options"] = "nosniff"
                if origin:
                    headers["access-control-allow-origin"] = "*" if "*" in self.settings.cors else origin
                    headers["access-control-expose-headers"] = _SHOWN
                    headers.add_vary_header("origin")
            elif message["type"] == "http.response.body":
                size += len(message.get("body", b""))
                first = first or time.perf_counter()
            elif message["type"] == "websocket.send":
                size += len(message.get("bytes") or message.get("text") or "")
            elif message["type"] == "websocket.close":
                status = message.get("code", 1000)
            await send(message)

        try:
            refused = self._check(scope, origin)
            if refused:
                await self._refuse(scope, refused, heard, watched)
            elif scope["type"] == "http" and scope["method"] == "OPTIONS" and origin:
                await self._preflight(scope)(scope, heard, watched)
            else:
                await self.app(scope, heard, watched)
        finally:
            now = time.perf_counter()
            # As it was sent, "%0A" and not a new line: nobody can write lines of his own into the log.
            path = (scope.get("raw_path") or quote(scope["path"]).encode())[:200].decode("ascii", "backslashreplace")
            if scope["type"] == "http":
                log.info(
                    "%s %s %s %d bytes, first after %.0f ms, all after %.0f ms",
                    scope["method"][:16],
                    path,
                    status or "client gone",
                    size,
                    1000 * ((first or now) - began),
                    1000 * (now - began),
                )
            else:
                log.info("WebSocket %s closed %d, %d bytes in %.1f s", path, status, size, now - began)

    def _origin(self, scope: Scope) -> str:
        """The site of the page that asks, if it is a page of an allowed one; "" otherwise."""
        origin = Headers(scope=scope).get("origin", "")
        return origin if origin and ("*" in self.settings.cors or origin.lower() in self.settings.cors) else ""

    def _check(self, scope: Scope, allowed_origin: str) -> Refused | None:
        headers, known = Headers(scope=scope), self.settings.hosts
        host = headers.get("host", "").lower()
        name = name_of(host)
        if (self.settings.local or known) and name not in _LOCAL and name not in known and "*" not in known:
            # Some other name that points here: that of a proxy, or a trick to get around the rules of browsers.
            return Refused(
                "forbidden",
                f"This server answers only as {', '.join(('127.0.0.1', 'localhost', *known))}. "
                f"If {name[:100]!r} is another name of it, such as that of a proxy: vivut serve --allow-host NAME, "
                "or VIVUT_HOSTS=NAME",
            )
        origin = headers.get("origin", "").lower()
        if origin and not allowed_origin:
            site = _SITE.fullmatch(origin[:300])
            if not site or site[1] != host and name_of(site[1]) not in known:
                hint = f" To allow them: vivut serve --cors {origin}" if site or origin == "null" else ""
                return Refused("forbidden", f"Pages of other sites may not use this server.{hint}")
        if self.settings.api_key and place(scope) not in OPEN and scope.get("method") != "OPTIONS":
            key = key_of(scope)
            if key is None:
                return Refused(
                    "no key", "You didn't provide an API key. This server wants the key that is set in VIVUT_API_KEY."
                )
            if not hmac.compare_digest(key.encode("utf-8", "replace"), self.settings.api_key.encode()):
                return Refused("wrong key", "Incorrect API key provided.", code="invalid_api_key")
        return None

    async def _refuse(self, scope: Scope, refused: Refused, receive: Receive, send: Send) -> None:
        if scope["type"] == "websocket":
            await receive()
            await send({"type": "websocket.close", "code": 1008, "reason": refused.message[:120]})
            return
        from .app import refusal

        await refusal(scope, refused)(scope, receive, send)

    def _preflight(self, scope: Scope) -> Response:
        asked = Headers(scope=scope)
        headers = {
            "access-control-allow-methods": "GET, POST, OPTIONS",
            "access-control-max-age": "600",
            "access-control-allow-headers": asked.get("access-control-request-headers", "authorization, content-type"),
        }
        if asked.get("access-control-request-private-network") == "true":
            headers["access-control-allow-private-network"] = "true"
        return Response(status_code=204, headers=headers)
