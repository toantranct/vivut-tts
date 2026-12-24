"""HTTP as uvicorn speaks it, but silent connections cannot keep everybody else out.

One that does not send the head of a request in time is closed; uvicorn itself waits for ever. When there are many
connections, those go first that have been idle for the longest time. What the system cannot hold is not let in.
"""

from __future__ import annotations

import asyncio
import logging
import time
from typing import Any

from uvicorn.protocols.http.h11_impl import H11Protocol

log = logging.getLogger("vivut.server")


class PatientProtocol(H11Protocol):
    SECONDS = 10.0
    MANY, MOST = 800, 1000  # connections: from the first on idle ones make room, above the second nobody gets in
    JUST_NOW = 1.0  # seconds
    _told = -60.0  # when the log has been told of it
    _timer: asyncio.TimerHandle | None = None
    _last = 0.0  # when something came

    def connection_made(self, transport: Any) -> None:
        super().connection_made(transport)
        self._last = time.monotonic()
        self._watch()
        if len(self.connections) > self.MANY:
            self._make_room()
        if len(self.connections) > self.MOST:
            transport.abort()
            if self._last - PatientProtocol._told > 10:
                PatientProtocol._told = self._last
                log.warning("More than %d connections at the same time: nobody else is let in for now", self.MOST)

    @classmethod
    def hold(cls, most: int) -> None:
        cls.MANY, cls.MOST = most * 4 // 5, most

    def data_received(self, data: bytes) -> None:
        self._last = time.monotonic()
        super().data_received(data)
        self._watch()

    @property
    def _idle(self) -> bool:
        """Whether no request is being answered."""
        return getattr(getattr(self, "cycle", None), "response_complete", True)

    def _make_room(self) -> None:
        there = [c for c in self.connections if isinstance(c, PatientProtocol) and not c.transport.is_closing()]
        if len(there) > self.MANY:
            # Not the one that has just come: its request is on the way.
            idle = [c for c in there if c._idle and c._last < self._last - self.JUST_NOW]
            for c in sorted(idle, key=lambda c: c._last)[: self.MANY // 8]:
                c.transport.close()

    def connection_lost(self, exc: Exception | None) -> None:
        self._forget()
        super().connection_lost(exc)

    def _watch(self) -> None:
        """While no request is being answered, the next one has to come in time. Between two of them uvicorn's
        ``timeout_keep_alive`` counts, this is for the ones that have begun."""
        if not self._idle:
            self._forget()
        elif self._timer is None:
            self._timer = asyncio.get_running_loop().call_later(self.SECONDS, self._late)

    def _forget(self) -> None:
        if self._timer is not None:
            self._timer.cancel()
            self._timer = None

    def _late(self) -> None:
        self._timer, transport = None, self.transport
        if self._idle and transport.get_protocol() is self and not transport.is_closing():
            transport.close()
