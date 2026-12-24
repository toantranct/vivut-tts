"""HTTP as uvicorn speaks it, but silent connections cannot keep everybody else out.

One that does not send the head of a request in time is closed; uvicorn itself waits for ever. When there are many
connections, those go first that have been idle for the longest time.
"""

from __future__ import annotations

import asyncio
import time
from typing import Any

from uvicorn.protocols.http.h11_impl import H11Protocol


class PatientProtocol(H11Protocol):
    SECONDS = 10.0
    MANY = 800  # connections, below the ``limit_concurrency`` at which uvicorn refuses everybody
    _timer: asyncio.TimerHandle | None = None
    _last = 0.0  # when something came

    def connection_made(self, transport: Any) -> None:
        super().connection_made(transport)
        self._last = time.monotonic()
        self._watch()
        if len(self.connections) > self.MANY:
            self._make_room()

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
            for c in sorted((c for c in there if c._idle), key=lambda c: c._last)[: self.MANY // 8]:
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
