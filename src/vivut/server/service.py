"""What the interfaces share: the voice, the turns, reading a request and sending an answer."""

from __future__ import annotations

import asyncio
import contextlib
import json
import logging
import threading
import traceback
from collections.abc import Callable
from functools import partial
from typing import Any, TypeVar

from anyio import fail_after  # asyncio.wait_for can swallow a cancellation until Python 3.11
from starlette.requests import ClientDisconnect, Request
from starlette.responses import Response
from starlette.types import Receive, Scope, Send

from vivut import ViVut

from .errors import Refused
from .jobs import Jobs, Make, Turns
from .settings import Settings
from .speaker import Speaker

log = logging.getLogger("vivut.server")
Refuse = Callable[[Refused], Response]
T = TypeVar("T")
READERS = 1  # long texts that are read at the same time, beside those that are spoken
SLICE = 1 << 18  # bytes that a client has to take within the time of ``stall``


class Service:
    """The voice and those who want to hear it."""

    speaker: Speaker

    def __init__(self, settings: Settings, tts: ViVut | None = None):
        self.settings, self._tts = settings, tts
        self.jobs = Jobs(settings.turns, settings.queue, settings.patience)
        self.readers = Turns(READERS, settings.queue, settings.patience)
        self.conversations: set[Any] = set()
        self._starting = asyncio.Lock()

    async def start(self) -> None:
        """Load the voice, once. A server does it before the first request. Inside of another application nobody
        may tell us that it starts; then the first request waits for the voice."""
        if not hasattr(self, "speaker"):
            async with self._starting:
                if not hasattr(self, "speaker"):
                    self.speaker = await asyncio.to_thread(self._load)

    def _load(self) -> Speaker:
        s = self.settings
        speaker = Speaker(
            self._tts or ViVut(s.voice or None, edition=s.edition or None, model=s.model or None, threads=s.threads)
        )
        # The first request of every kind would pay for what is loaded only then.
        from .encode import new_encoder
        from .speaker import encoded

        for kind in ("mp3", "opus"):
            for _ in encoded(speaker.say([speaker.line("Xin chào.")], threading.Event()), partial(new_encoder, kind)):
                pass
        with contextlib.suppress(ImportError):
            import av  # noqa: F401
        return speaker

    async def read(self, work: Callable[..., T], *arguments: Any) -> T:
        """Work on a long text, in a thread, one after the other. Python lets only one thread work at a time, so more of
        them would not be ready earlier, but keep everybody else waiting, the health check included."""
        since = await self.readers.take()
        done = asyncio.get_running_loop().run_in_executor(None, work, *arguments)

        def ended(done: asyncio.Future[T]) -> None:  # not before the thread is, also when the client has gone
            self.readers.give_back(since)
            if not done.cancelled():
                done.exception()  # nobody may be there any more who asks for it

        done.add_done_callback(ended)
        return await asyncio.shield(done)

    async def stop(self) -> None:
        await self.jobs.close()

    def limit(self, usual: int) -> int:
        """The longest text in characters or bytes: that of the interface, or that of the settings."""
        return self.settings.max_chars or usual


def service_of(request: Request) -> Service:
    return request.app.state.service


async def read_json(request: Request) -> dict[str, Any]:
    """The body of a request, if it is an object, comes in time and is not too large."""
    settings = service_of(request).settings
    data = bytearray()

    async def read() -> None:
        async for part in request.stream():
            data.extend(part)
            if len(data) > settings.max_body:
                raise Refused("too large", f"The request is larger than {settings.max_body} bytes.")

    if (coding := request.headers.get("content-encoding", "identity").lower()) != "identity":
        raise Refused("invalid", f"This server does not read compressed requests (content-encoding: {coding[:40]}).")
    size = request.headers.get("content-length", "")
    if size.isdigit() and int(size) > settings.max_body:
        raise Refused("too large", f"The request is larger than {settings.max_body} bytes.")
    try:
        with fail_after(settings.slow):
            await read()
    except TimeoutError:
        raise Refused("too slow", f"The request did not arrive within {settings.slow:g} seconds.") from None
    try:
        body = json.loads(bytes(data))
    except UnicodeDecodeError:
        raise Refused(
            "invalid",
            "We could not parse the JSON body of your request: it is not UTF-8. On Windows, put it into a file and "
            "use curl --data-binary @file.",
            code="invalid_json",
        ) from None
    except (ValueError, RecursionError):
        raise Refused("invalid", "We could not parse the JSON body of your request.", code="invalid_json") from None
    if not isinstance(body, dict):
        raise Refused("invalid", "The body of the request has to be a JSON object.", code="invalid_json")
    return body


def report(error: BaseException) -> Refused:
    """An error for the client. What it is about goes to the log, but not its message, which can hold a text."""
    if isinstance(error, Refused):
        return error
    if isinstance(error, ValueError):  # the engine tells what is wrong with a voice, a mood or a number
        return Refused("invalid", str(error))
    where = "".join(traceback.format_tb(error.__traceback__)[-4:])
    log.error("%s while making speech\n%s", type(error).__name__, where)
    return Refused("failed", "The server had an error while making speech.")


class Speech(Response):
    """An answer that is made while it is sent. It ends at once when the client is gone.

    ``make`` runs in a thread when it is its turn. Its first piece decides: if there is an error before it,
    the client gets that in the form of its interface, with the right status.
    """

    def __init__(
        self,
        service: Service,
        make: Make,
        refuse: Refuse,
        media_type: str,
        headers: dict[str, str] | None = None,
        whole: bool = False,
    ):
        self.service, self.make, self.refuse, self.whole = service, make, refuse, whole
        self.status_code, self.background = 200, None
        self.media_type = media_type
        self.init_headers(headers)

    def init_headers(self, headers: Any = None) -> None:
        pairs = {
            "content-type": self.media_type or "application/octet-stream",
            "cache-control": "no-store",
            **(headers or {}),
        }
        self.raw_headers = [(k.encode("latin-1"), v.encode("latin-1")) for k, v in pairs.items()]

    async def __call__(self, scope: Scope, receive: Receive, send: Send) -> None:
        work = asyncio.ensure_future(self._answer(scope, receive, send))
        gone = asyncio.ensure_future(self._gone(receive))
        try:
            await asyncio.wait({work, gone}, return_when=asyncio.FIRST_COMPLETED)
        finally:
            for task in (work, gone):
                if not task.done():
                    task.cancel()
            results = await asyncio.gather(work, gone, return_exceptions=True)
        if isinstance(results[0], Exception) and not isinstance(results[0], (OSError, ClientDisconnect)):
            raise results[0]

    @staticmethod
    async def _gone(receive: Receive) -> None:
        while (await receive())["type"] != "http.disconnect":
            pass

    async def _answer(self, scope: Scope, receive: Receive, send: Send) -> None:
        async with contextlib.aclosing(self.service.jobs.run(self.make)) as pieces:  # type: ignore[type-var]
            try:
                first = await anext(pieces, b"")
            except Exception as e:
                await self.refuse(report(e))(scope, receive, send)
                return
            headers = self.raw_headers
            if self.whole:
                headers = [*headers, (b"content-length", str(len(first)).encode())]
            await send({"type": "http.response.start", "status": 200, "headers": headers})
            try:
                await self._send(send, first, more=not self.whole)
                if self.whole:
                    return
                async for piece in pieces:
                    await self._send(send, piece)
            except OSError:  # TimeoutError is one, too
                raise ConnectionError("the client takes nothing any more") from None
            except Exception as e:
                # The status has been sent already. Without its end the client sees that the sound is not complete.
                report(e)
                raise ConnectionError("the sound broke off") from None
            await self._send(send, b"", more=False)

    async def _send(self, send: Send, data: bytes, more: bool = True) -> None:
        for start in range(0, len(data) or 1, SLICE):
            message = {
                "type": "http.response.body",
                "body": bytes(data[start : start + SLICE]),
                "more_body": more or start + SLICE < len(data),
            }
            with fail_after(self.service.settings.stall):
                await send(message)
