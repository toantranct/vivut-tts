"""Work in threads for many at the same time: whose turn it is, and how it ends early."""

from __future__ import annotations

import asyncio
import contextlib
import threading
import time
from collections import deque
from collections.abc import AsyncIterator, Callable, Generator
from typing import Any, NamedTuple

from .errors import Refused

ROOM = 1 << 20  # bytes of one answer that may wait for its client: 20 seconds of PCM, more of everything else
MOST_HELD = 256 << 20  # bytes of all answers
Make = Callable[[threading.Event], Generator[bytes, None, None]]


class Turns:
    """At most ``parallel`` work at the same time, ``queue`` more may wait, and nobody longer than ``patience``."""

    def __init__(self, parallel: int, queue: int, patience: float):
        self.parallel, self.queue, self.patience = parallel, queue, patience
        self.busy = 0
        self._line: deque[asyncio.Future[bool]] = deque()
        self._usual = 0.2  # seconds that a turn takes, on average

    @property
    def waiting(self) -> int:
        return len(self._line)

    async def take(self) -> float:
        """Returns when it is our turn, with the time for ``give_back``."""
        if self.busy < self.parallel and not self._line:
            self.busy += 1
            return time.monotonic()
        if len(self._line) >= self.queue:
            raise self.refusal("All places in the queue are taken")
        loop = asyncio.get_running_loop()
        turn: asyncio.Future[bool] = loop.create_future()
        self._line.append(turn)
        timer = loop.call_later(self.patience, lambda: turn.done() or turn.set_result(False))
        try:
            ours = await turn
        except asyncio.CancelledError:
            if turn.done() and not turn.cancelled() and turn.result():  # it was given to us just now
                self._next()
            raise
        finally:
            timer.cancel()
            with contextlib.suppress(ValueError):
                self._line.remove(turn)
        if not ours:
            raise self.refusal(f"There was no free place within {self.patience:g} seconds")
        return time.monotonic()

    def give_back(self, since: float) -> None:
        self._usual += 0.1 * (time.monotonic() - since - self._usual)
        self._next()

    def _next(self) -> None:
        while self._line:
            turn = self._line.popleft()
            if not turn.done():
                turn.set_result(True)  # the place goes from one to the other
                return
        self.busy -= 1

    def refusal(self, why: str) -> Refused:
        wait = self._usual * (len(self._line) + 1) / self.parallel
        return Refused("busy", f"{why}. Please try again a little later.", retry_after=min(max(round(wait), 1), 30))


class _End(NamedTuple):
    error: BaseException | None


class Job:
    """A generator at work in a thread of its own. What it yields is taken in the event loop.

    Speech is made much faster than it is heard. When ``ROOM`` is full because the client takes it slowly, the thread
    pauses, and ``slow`` is called: the place can go to somebody else. From then on the client sets the pace.
    """

    def __init__(self, make: Make, slow: Callable[[], None], ended: Callable[[], None]):
        self.stopped, self._room = threading.Event(), threading.Event()
        self._room.set()
        self.held = 0  # bytes that have been made and not been sent
        self._loop, self._slow, self._ended = asyncio.get_running_loop(), slow, ended
        self._out: asyncio.Queue[bytes | _End] = asyncio.Queue()
        self.thread = threading.Thread(target=self._work, args=(make,), name="vivut-speech", daemon=True)
        self.thread.start()

    def stop(self) -> None:
        self.stopped.set()
        self._room.set()

    def _work(self, make: Make) -> None:
        error: BaseException | None = None
        try:
            with contextlib.closing(make(self.stopped)) as pieces:
                for piece in pieces:
                    if self.stopped.is_set():
                        break
                    self._tell(self._put, piece)
                    self._room.wait()
        except BaseException as e:
            error = e
        self._tell(self._finish, error)

    def _tell(self, function: Callable[..., None], *arguments: Any) -> None:
        with contextlib.suppress(RuntimeError):  # the loop has ended, so nobody listens any more
            self._loop.call_soon_threadsafe(function, *arguments)

    def _put(self, piece: bytes) -> None:
        self._out.put_nowait(piece)
        self.held += len(piece)
        if self.held > ROOM and self._room.is_set() and not self.stopped.is_set():
            self._room.clear()
            self._slow()

    def _finish(self, error: BaseException | None) -> None:
        self._out.put_nowait(_End(error))
        self._ended()

    async def pieces(self) -> AsyncIterator[bytes]:
        """What the generator yields, then its error if it had one. To leave early stops it."""
        try:
            while not isinstance(piece := await self._out.get(), _End):
                yield piece
                self.held -= len(piece)  # whoever asks for the next one has sent this one
                if self.held < ROOM // 2:
                    self._room.set()
            if piece.error is not None:
                raise piece.error
        finally:
            self.stop()


class Jobs:
    """All that is being spoken in this process."""

    def __init__(self, parallel: int, queue: int, patience: float):
        self.turns = Turns(parallel, queue, patience)
        self.closing = False
        self._running: set[Job] = set()  # whose threads are there
        self._open: set[Job] = set()  # which are still being sent

    @property
    def held(self) -> int:
        """Bytes that wait for clients."""
        return sum(job.held for job in self._open)

    async def run(self, make: Make, *, turn: bool = True) -> AsyncIterator[bytes]:
        """The pieces of ``make(stopped)``, which works in a thread as soon as it is its turn.

        ``turn=False`` is for work that mostly waits, such as for the words of a language model.
        """
        if self.closing:
            raise Refused("closing", "The server is shutting down.", retry_after=5)
        if turn and self.held > MOST_HELD:
            raise self.turns.refusal("Too much sound waits for clients that take it slowly")
        since = await self.turns.take() if turn else None

        def give_back() -> None:
            nonlocal since
            if since is not None:
                self.turns.give_back(since)
                since = None

        def ended() -> None:
            self._running.discard(job)
            give_back()

        try:
            job = Job(make, give_back, ended)
        except BaseException:  # no thread could be started
            give_back()
            raise
        self._running.add(job)
        self._open.add(job)
        try:
            async with contextlib.aclosing(job.pieces()) as pieces:  # type: ignore[type-var]
                async for piece in pieces:
                    yield piece
        finally:
            self._open.discard(job)

    async def close(self, seconds: float = 2.0) -> None:
        """Stop everything and wait for the threads, so that none is in the middle of the model when Python ends."""
        self.closing = True
        jobs = list(self._running)
        for job in jobs:
            job.stop()
        until = time.monotonic() + seconds
        while any(job.thread.is_alive() for job in jobs) and time.monotonic() < until:
            await asyncio.sleep(0.01)
