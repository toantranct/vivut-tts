"""WebSocket /v1/stream: the words of a language model go in, sound comes out while they are still being written.

The client sends JSON:

    {"type": "text", "text": "Xin chào, "}      the next words; the first ones begin an utterance
    {"type": "end"}                             the text of this utterance is complete; "end": true in its last text
                                                is the same
    {"type": "flush"}                           no words for a while: say now what is there
    {"type": "cancel"}                          be silent at once, also about what was still to come
    {"type": "played", "id": "1", "samples": 24000}   how much of an utterance has been heard ("seconds" is fine, too)
    {"type": "start", "voice": "adam"}          begins an utterance in another way: id, voice, mood, speed, pitch,
                                                instructions, format, sample_rate, and with ViVút Pro also pace,
                                                liveliness and seed. Without it the address decides:
                                                /v1/stream?voice=mai-anh&mood=vui&format=pcm

The server sends JSON, and the sound between "start" and "end" as binary messages:

    {"type": "ready", "voices": [...], ...}     once
    {"type": "start", "id": "1", "format": "pcm", "sample_rate": 24000, "voice": "mai-anh", "mood": "neutral"}
    {"type": "end", "id": "1", "samples": 52800, "seconds": 2.2}
    {"type": "cancelled", "id": "2", "heard": "Xin chào, mình", "dropped": ["3"]}      the answer to every "cancel"
    {"type": "error", "code": "invalid_request", "message": "..."}   the connection stays open

Utterances are spoken one after the other. Speech is made much faster than it is heard, so at an interruption most
of it has been sent already. The client throws away what it has not played yet and sends "cancel". No sound of before
comes after "cancelled", which tells what the listener has heard of the utterance that was interrupted ("heard" belongs
into the history of the language model; all utterances before it have been heard, of those in "dropped" nothing). The
server knows that by the clock, as if everything was played as soon as it came, and exactly if the client sends "played"
now and then.
"""

from __future__ import annotations

import asyncio
import contextlib
import json
import queue
import threading
import time
from collections import deque
from collections.abc import Generator, Iterable, Iterator
from typing import Any

import numpy as np
from anyio import fail_after, move_on_after
from starlette.websockets import WebSocket, WebSocketDisconnect

from .encode import LOWEST_RATE, Unsupported, check, new_encoder
from .errors import Refused
from .jobs import Places
from .manner import understand
from .names import mood_id
from .service import Service, report
from .speaker import FASTEST, SLOWEST, clean, encoded

FORMATS = ("pcm", "mulaw", "alaw", "wav", "mp3", "opus", "flac", "aac")
SETTINGS = ("id", "voice", "mood", "speed", "pitch", "instructions", "format", "sample_rate")
WISHES = {"pace": (-3, 3), "liveliness": (-3, 3), "seed": (0, 2**53)}  # what only ViVút Pro has
LONGEST = 20_000  # characters of one utterance
LONGEST_INSTRUCTIONS = 4096  # as in OpenAI's interface
MOST_WAITING = 100  # utterances of one connection
# What sending raises when nobody is there any more. TimeoutError is an OSError: nobody takes anything.
GONE = (OSError, RuntimeError, WebSocketDisconnect)
SILENT = 600.0  # seconds after which a connection is closed on which nobody says anything
OUSTED = 30.0  # the same when all places are taken and somebody else wants one
IDLE = 120.0  # seconds without a word after which an utterance that has not ended is ended


class Listener:
    """The ear at the other end: how much of all that was sent has been heard, by the clock and by its reports."""

    def __init__(self, rate: int):
        self.rate, self.sent, self.ends = rate, 0, 0.0  # samples; when all of them will have been heard

    def gets(self, samples: int) -> None:
        self.ends = max(self.ends, time.monotonic()) + samples / self.rate
        self.sent += samples

    def heard(self) -> int:
        return self.sent - int(max(self.ends - time.monotonic(), 0.0) * self.rate)

    def has_heard(self, samples: float) -> None:
        self.ends = time.monotonic() + max(self.sent - samples, 0.0) / self.rate


class Words(queue.Queue):
    """The words of a language model. To wait for them is no work, so somebody else may have the place."""

    def __init__(self, places: Places):
        super().__init__()
        self._places = places

    def get(self, block: bool = True, timeout: float | None = None) -> str | None:
        if not self.empty() or timeout == 0:  # nobody else takes them
            return super().get(block, timeout)
        with self._places.left():
            return super().get(block, timeout)


class Utterance:
    """One text, spoken while it arrives."""

    def __init__(self, service: Service, listener: Listener, number: str, ask: dict[str, Any]):
        def number_of(name: str, usual: float, low: float, high: float) -> float:
            value = ask.get(name, usual)
            with contextlib.suppress(TypeError, ValueError):
                if low <= float(value) <= high and not isinstance(value, bool):
                    return float(value)
            raise Refused("invalid", f"{name} must be a number from {low:g} to {high:g}.", field=name)

        speaker = service.speaker
        self.id = str(ask.get("id") or number)[:64]
        voice = speaker.names.find(str(ask["voice"])) if ask.get("voice") else speaker.voice
        if voice is None:
            raise Refused(
                "invalid",
                f"Unknown voice '{str(ask['voice'])[:64]}'. "
                f"Available: {', '.join(v.id for v in speaker.names.voices)}.",
                field="voice",
            )
        instructions = str(ask.get("instructions") or "")
        if len(instructions) > LONGEST_INSTRUCTIONS:
            raise Refused(
                "invalid", f"instructions can have {LONGEST_INSTRUCTIONS} characters at most.", field="instructions"
            )
        manner = understand(instructions)
        self.mood = mood_id(str(ask["mood"])) if ask.get("mood") else manner.mood if manner.mood in voice.moods else ""
        speed = number_of("speed", 1.0, SLOWEST, FASTEST) * manner.speed
        self.format = str(ask.get("format") or "pcm").lower()
        if self.format not in FORMATS:
            raise Refused(
                "invalid", f"There is no format '{self.format[:64]}'. Available: {', '.join(FORMATS)}.", field="format"
            )
        self.rate = int(
            number_of("sample_rate", LOWEST_RATE if self.format in ("mulaw", "alaw") else speaker.rate, 8000, 48000)
        )
        self.voice = voice.id
        wishes: dict[str, Any] = {name: number_of(name, 0, *limits) for name, limits in WISHES.items() if ask.get(name) is not None}
        if "seed" in wishes:
            if wishes["seed"] != int(wishes["seed"]):
                raise Refused("invalid", f"seed must be a whole number, not {wishes['seed']}.", field="seed")
            wishes["seed"] = int(wishes["seed"])
        try:
            check(self.format, self.rate)
            self.live = speaker.tts.live(
                voice=voice,
                mood=self.mood or None,
                speed=min(max(speed, SLOWEST), FASTEST),
                pitch=number_of("pitch", 0.0, -10.0, 10.0),
                **wishes,
            )
        except Unsupported as e:
            raise Refused("invalid", str(e), field="format") from None
        except ValueError as e:
            field = next((name for name in wishes if name in str(e)), "mood")
            raise Refused("invalid", str(e), field=field) from None
        self.listener, self.first = listener, 0  # what had been sent before it
        self.made = 0  # samples at 24 kHz
        self.pieces = Words(service.jobs.places)
        self.length, self.ended = 0, False
        self.last_word = time.monotonic()
        self.task: asyncio.Task[None] | None = None

    def add(self, text: str) -> None:
        self.length += len(text)
        if self.length > LONGEST:
            raise Refused(
                "invalid", f"An utterance can have {LONGEST} characters at most. Begin another one.", field="text"
            )
        self.last_word = time.monotonic()
        if text:
            self.pieces.put(clean(text))

    def end(self) -> None:
        self.ended = True
        self.pieces.put(None)

    def make(self, stopped: threading.Event) -> Generator[bytes, None, None]:
        self.first = self.listener.sent
        # Below 0 as long as the utterance before is still to be heard.
        chunks = self.live.follow(self.pieces, lambda: self.listener.heard() - self.first)
        yield from encoded(self._sent(chunks), lambda: new_encoder(self.format, self.rate))

    def _sent(self, chunks: Iterable[np.ndarray]) -> Iterator[np.ndarray]:
        for chunk in chunks:
            self.made += len(chunk)
            self.listener.gets(len(chunk))
            yield chunk

    @property
    def samples(self) -> int:
        """All that it has, at the rate of its format."""
        return round(self.made * self.rate / self.listener.rate)

    def heard(self) -> int:
        """Samples at 24 kHz."""
        return min(max(self.listener.heard() - self.first, 0), self.made) if self.made else 0


class Conversation:
    """One open connection."""

    KEPT = 16  # utterances that have been sent but not heard; more only come from clients that do not listen

    def __init__(self, socket: WebSocket, service: Service):
        self.socket, self.service = socket, service
        self.usual = {k: v for k, v in socket.query_params.items() if k in (*SETTINGS, *WISHES)}
        self.listener = Listener(service.speaker.rate)
        self.open: Utterance | None = None  # that gets the words
        self.now: Utterance | None = None  # that is being made
        self.waiting: deque[Utterance] = deque()  # to be made after it
        self.sent: deque[Utterance] = deque(maxlen=self.KEPT)  # and perhaps not heard yet
        self.count = 0
        self.last = time.monotonic()  # when the client said something
        self._more, self._sending = asyncio.Event(), asyncio.Lock()

    async def run(self) -> None:
        speaker = self.service.speaker
        await self.tell(
            "ready",
            model=speaker.model,
            sample_rate=speaker.rate,
            formats=FORMATS,
            voices=[
                {"id": v.id, "name": v.name, "gender": v.gender, "region": v.region, "moods": v.moods}
                for v in speaker.names.voices
            ],
        )
        mouth = asyncio.ensure_future(self._speak_all())
        try:
            while (message := await self._next())["type"] != "websocket.disconnect":
                try:
                    await self._on(message)
                except Refused as e:
                    await self.tell(
                        "error",
                        code="invalid_request" if e.kind == "invalid" else e.kind.replace(" ", "_"),
                        message=e.message,
                        param=e.field,
                    )
        finally:
            mouth.cancel()
            await self._silence()
            await asyncio.gather(mouth, return_exceptions=True)

    async def _next(self) -> Any:
        while True:
            with move_on_after(max(SILENT - self.silent, 0.01)):
                message = await self.socket.receive()
                self.last = time.monotonic()
                return message
            if self.silent >= SILENT:
                await self.leave("Nobody said anything for a long time.")
                return {"type": "websocket.disconnect"}

    @property
    def silent(self) -> float:
        """For how many seconds nobody has said anything, the voice included."""
        return 0.0 if self.now or self.waiting else time.monotonic() - max(self.last, self.listener.ends)

    async def leave(self, why: str) -> None:
        with contextlib.suppress(Exception), move_on_after(5):
            await self.socket.close(1013, why)

    async def tell(self, kind: str, **data: Any) -> None:
        await self._send({"type": "websocket.send", "text": json.dumps({"type": kind, **data}, ensure_ascii=False)})

    async def _send(self, message: dict[str, Any]) -> None:
        async with self._sending:
            with fail_after(self.service.settings.stall):
                await self.socket.send(message)

    # What the client says

    async def _on(self, message: Any) -> None:
        try:
            data = json.loads(message.get("text") or "")
            kind = data["type"]
        except (ValueError, KeyError, TypeError, RecursionError):
            raise Refused("invalid", 'Every message has to be a JSON object with a "type".') from None
        if kind == "text":
            text = data.get("text", "")
            if not isinstance(text, str):
                raise Refused("invalid", "text must be a string.", field="text")
            if self.open is None:
                if not text.strip() and not data.get("end"):
                    return  # nothing that could begin one
                self._begin({})
            assert self.open is not None
            self.open.add(text)
            if data.get("end"):
                self._end()
        elif kind == "start":
            self._end()
            known = (*SETTINGS, *(WISHES if self.service.speaker.pro else ()))
            unknown = [k for k in data if k not in (*known, "type")]
            if unknown:
                raise Refused(
                    "invalid",
                    f"Unknown setting '{unknown[0][:64]}'. There are: {', '.join(known)}.",
                    field=unknown[0][:64],
                )
            self._begin(data)
        elif kind == "flush":
            if self.open:
                self.open.pieces.put("")
        elif kind == "end":
            self._end()
        elif kind == "cancel":
            await self._cancel()
        elif kind == "played":
            self._played(data)
        else:
            raise Refused(
                "invalid",
                f"Unknown type '{str(kind)[:64]}'. There are: text, end, flush, cancel, played, start.",
                field="type",
            )

    def _begin(self, ask: dict[str, Any]) -> None:
        if len(self.waiting) >= MOST_WAITING:
            raise Refused("busy", f"{MOST_WAITING} utterances are waiting already. Let some of them end first.")
        self.count += 1
        settings = {**self.usual, **{k: v for k, v in ask.items() if v is not None}}
        self.open = Utterance(self.service, self.listener, str(self.count), settings)
        self.waiting.append(self.open)
        self._more.set()

    def _end(self) -> None:
        if self.open:
            self.open.end()
            self.open = None

    def _played(self, data: dict[str, Any]) -> None:
        known = [*self.sent, *([self.now] if self.now else [])]
        if "id" in data:
            about = next((u for u in known if u.id == str(data["id"])), None)
        else:
            about = next((u for u in known if u.heard() < u.made), None)
        if about is None:
            return  # a report that comes after all has been heard
        try:
            samples = (
                float(data["seconds"]) * self.listener.rate
                if "seconds" in data
                else (float(data["samples"]) * self.listener.rate / about.rate)
            )
        except (KeyError, TypeError, ValueError):
            raise Refused("invalid", "played needs samples or seconds.", field="samples") from None
        if 0 <= samples < float("inf"):
            self.listener.has_heard(about.first + min(samples, about.made))

    async def _cancel(self) -> None:
        interrupted, samples, dropped = None, 0, []
        for u in [*self.sent, *([self.now] if self.now else []), *self.waiting]:
            heard = u.heard()
            if u.made and heard >= u.made and u is not self.now:
                continue  # that one has been heard
            if interrupted is None:
                interrupted, samples = u, heard
            else:
                dropped.append(u.id)
        await self._silence()
        # For a long text this takes a moment, in which others are served.
        text = await asyncio.to_thread(interrupted.live.heard, samples) if interrupted and samples else ""
        await self.tell("cancelled", id=interrupted.id if interrupted else None, heard=text.strip(), dropped=dropped)

    async def _silence(self) -> None:
        """Forget everything that has not been heard."""
        now, self.open = self.now, None
        for u in self.waiting:
            u.pieces.put(None)
        self.waiting.clear()
        self.sent.clear()
        if now and now.task:
            now.pieces.put(None)  # its thread may be waiting for words
            now.task.cancel()
            await asyncio.gather(now.task, return_exceptions=True)
        self.listener.has_heard(self.listener.sent)

    # What it hears

    async def _speak_all(self) -> None:
        while True:
            while not self.waiting:
                self._more.clear()
                await self._more.wait()
            self.now = now = self.waiting.popleft()
            now.task = asyncio.ensure_future(self._speak(now))
            await asyncio.wait({now.task})
            self.now = None
            if not now.task.cancelled():
                self.sent.append(now)
                if now is self.open:  # it had an error
                    self.open = None

    async def _speak(self, now: Utterance) -> None:
        watch = asyncio.ensure_future(self._watch(now))
        try:
            await self.tell(
                "start", id=now.id, format=now.format, sample_rate=now.rate, voice=now.voice, mood=now.mood or "neutral"
            )
            async with contextlib.aclosing(self.service.jobs.run(now.make, turn=False)) as pieces:  # type: ignore[type-var]
                async for data in pieces:
                    await self._send({"type": "websocket.send", "bytes": data})
            await self.tell("end", id=now.id, samples=now.samples, seconds=round(now.samples / now.rate, 3))
        except asyncio.CancelledError:
            raise
        except GONE:
            with contextlib.suppress(Exception):
                await self.socket.close(1011)
        except Exception as e:
            await self.tell("error", code="server_error", message=report(e).message, id=now.id)
        finally:
            watch.cancel()
            now.pieces.put(None)  # its thread may be waiting for words

    @staticmethod
    async def _watch(now: Utterance) -> None:
        """End an utterance whose client has forgotten it."""
        while not now.ended:
            await asyncio.sleep(max(now.last_word + IDLE - time.monotonic(), 0.05))
            if time.monotonic() - now.last_word >= IDLE:
                now.end()


async def converse(socket: WebSocket) -> None:
    """The endpoint."""
    service: Service = socket.app.state.service
    await socket.accept()
    await service.start()
    talk, others = Conversation(socket, service), service.conversations
    if len(others) >= service.settings.conversations and others:
        quiet = max(others, key=lambda other: other.silent)
        if quiet.silent > OUSTED:
            others.discard(quiet)
            await quiet.leave("Others need this place. Connect again when there is something to say.")
    if len(others) >= service.settings.conversations or service.jobs.closing:
        await socket.close(1013, "All connections are taken. Please try again a little later.")
        return
    others.add(talk)
    try:
        await talk.run()
    except GONE:
        pass
    finally:
        others.discard(talk)
