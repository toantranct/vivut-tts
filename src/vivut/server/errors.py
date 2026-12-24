"""What can go wrong, in one form. Every interface translates it into its own."""

from __future__ import annotations

from starlette.responses import JSONResponse

STATUS = {
    "invalid": 400,  # the request itself is wrong, or asks for what this voice cannot do
    "no key": 401,
    "wrong key": 401,
    "forbidden": 403,  # a page of another site, or a host name that is not ours
    "not found": 404,
    "wrong method": 405,
    "too slow": 408,  # the body did not arrive in time
    "too large": 413,
    "busy": 429,  # the queue is full, or it took too long
    "failed": 500,
    "closing": 503,
}


class Json(JSONResponse):
    """JSON is always UTF-8, but Windows PowerShell only believes it when it is told."""

    media_type = "application/json; charset=utf-8"


class Refused(Exception):
    """A request that gets no sound, and why."""

    def __init__(
        self,
        kind: str,
        message: str,
        *,
        field: str | None = None,
        code: str | None = None,
        retry_after: int | None = None,
    ):
        # Messages repeat what was wrong, and that can hold halves of characters.
        message, field = (
            message.encode("utf-8", "replace").decode(),
            field and field.encode("utf-8", "replace").decode(),
        )
        super().__init__(message)
        self.kind, self.message, self.field, self.code, self.retry_after = kind, message, field, code, retry_after

    @property
    def status(self) -> int:
        return STATUS[self.kind]

    @property
    def headers(self) -> dict[str, str]:
        if self.kind in ("too slow", "too large"):  # nobody reads the rest of the request
            return {"connection": "close"}
        return {"retry-after": str(self.retry_after)} if self.retry_after else {}
