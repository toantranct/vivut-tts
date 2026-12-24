"""Work in threads for many at the same time: whose turn it is, and how it ends early."""

from __future__ import annotations

import asyncio
import contextlib
import threading
import time
from collections import deque
from collections.abc import AsyncIterator, Callable, Generator, Iterator
from typing import Any, NamedTuple

from .errors import Refused

ROOM = 1 << 20  # bytes of one answer that may wait for its client: 20 seconds of PCM, more of everything else
MOST_AT_ONCE = 64 << 20  # bytes of sound in an answer that leaves in one piece: 11 minutes of 48 kHz, 22 of 24 kHz
MOST_HELD = 256 << 20  # bytes of all answers, those that are not complete included


class Places:
    """So many threads may work at the same time. The others follow in the order in which they have come, and a place is
    only kept for a piece of the work, so everybody gets on."""

    def __init__(self, count: int):
        self._free, self._line, self._lock = count, deque[threading.Lock](), threading.Lock()

    def take(self) -> None:
        with self._lock:
            if self._free:
                self._free -= 1
                return
            mine = threading.Lock()
            mine.acquire()
            self._line.append(mine)
        mine.acquire()  # until somebody hands a place over

    def give_back(self) -> None:
        with self._lock:
            if self._line:
                self._line.popleft().release()
            else:
                self._free += 1

    @contextlib.contextmanager
    def left(self) -> Iterator[None]:
        """Somebody else may have the place while its owner waits for something."""
        self.give_back()
        try:
            yield
        finally:
            self.take()


class Stop(threading.Event):
    """Tells the work that nobody wants it any more. An answer that leaves in one piece tells ``keep`` how many bytes
    of it have come together; that refuses what the memory is not made for."""

    def __init__(self, places: Places, keep: Callable[[int], None]):
        super().__init__()
        self.places, self._keep = places, keep

    def keep(self, size: int) -> None:
        self._keep(size)
        with self.places.left():  # the next one in the line has its turn
            pass


Make = Callable[[Stop], Generator[bytes, None, None]]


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
    pauses, and ``slow`` is called: somebody else can be served. From then on the client sets the pace.
    """

    def __init__(
        self,
        make: Make,
        places: Places,
        slow: Callable[[], None],
        ended: Callable[[], None],
        check: Callable[[], None],
    ):
        self.stopped, self._places, self._room = Stop(places, self._keep), places, threading.Event()
        self._made = self._sent = 0  # bytes: the first is only changed by the thread, the second by the event loop
        self._kept = 0  # bytes of an answer in one piece that is not complete
        self._loop, self._slow, self._ended, self._check = asyncio.get_running_loop(), slow, ended, check
        self._out: asyncio.Queue[bytes | _End] = asyncio.Queue()
        self.thread = threading.Thread(target=self._work, args=(make,), name="vivut-speech", daemon=True)
        self.thread.start()

    @property
    def held(self) -> int:
        """Bytes in the memory: those that have not been sent, and those that wait for the rest of their answer."""
        return self._made - self._sent + self._kept

    def stop(self) -> None:
        self.stopped.set()
        self._room.set()

    def _keep(self, size: int) -> None:
        self._kept += size
        try:
            if self._kept > MOST_AT_ONCE:
                raise Refused(
                    "invalid",
                    f"The sound is larger than {MOST_AT_ONCE >> 20} MB. Ask for MP3 or Opus, for a lower sample rate, "
                    "or for less text.",
                )
            self._check()
        except Refused:
            self._kept = 0  # it is given up, so the others have the room at once
            raise

    def _work(self, make: Make) -> None:
        error: BaseException | None = None
        try:
            with contextlib.closing(make(self.stopped)) as pieces:
                while (piece := self._next(pieces)) is not None:
                    self._made += len(piece)
                    self._kept = 0
                    self._tell(self._out.put_nowait, piece)
                    if self._made - self._sent > ROOM:
                        self._tell(self._slow)
                        self._wait_for_room()
        except BaseException as e:
            error = e
        self._tell(self._finish, error)

    def _next(self, pieces: Generator[bytes, None, None]) -> bytes | None:
        self._places.take()
        try:
            return None if self.stopped.is_set() else next(pieces, None)
        finally:
            self._places.give_back()

    def _wait_for_room(self) -> None:
        while self._made - self._sent > ROOM // 2 and not self.stopped.is_set():
            self._room.clear()
            if self._made - self._sent > ROOM // 2 and not self.stopped.is_set():  # nothing has changed in between
                self._room.wait()

    def _tell(self, function: Callable[..., None], *arguments: Any) -> None:
        with contextlib.suppress(RuntimeError):  # the loop has ended, so nobody listens any more
            self._loop.call_soon_threadsafe(function, *arguments)

    def _finish(self, error: BaseException | None) -> None:
        self._out.put_nowait(_End(error))
        self._ended()

    async def pieces(self) -> AsyncIterator[bytes]:
        """What the generator yields, then its error if it had one. To leave early stops it."""
        try:
            while not isinstance(piece := await self._out.get(), _End):
                yield piece
                self._sent += len(piece)  # whoever asks for the next one has sent this one
                self._room.set()
            if piece.error is not None:
                raise piece.error
        finally:
            self.stop()


class Jobs:
    """All that is being spoken in this process."""

    def __init__(self, parallel: int, queue: int, patience: float):
        self.turns, self.places = Turns(parallel, queue, patience), Places(parallel)
        self.closing = False
        self._running: set[Job] = set()  # whose threads are there
        self._open: set[Job] = set()  # which are still being sent

    @property
    def held(self) -> int:
        """Bytes that wait for clients or for the rest of their answer."""
        return sum(job.held for job in list(self._open))  # a copy, since threads ask for it, too

    def _check(self) -> None:
        if self.held > MOST_HELD:
            raise self.turns.refusal("Too much sound waits for clients that take it slowly")

    async def run(self, make: Make, *, turn: bool = True) -> AsyncIterator[bytes]:
        """The pieces of ``make(stopped)``, which works in a thread as soon as it is its turn.

        ``turn=False`` is for work that mostly waits, such as for the words of a language model. It begins at once, and
        while it waits it has to leave its place.
        """
        if self.closing:
            raise Refused("closing", "The server is shutting down.", retry_after=5)
        if turn:
            self._check()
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
            job = Job(make, self.places, give_back, ended, self._check)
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
