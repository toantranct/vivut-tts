"""Messages of Google in JSON, read like Google reads them (https://protobuf.dev/programming-guides/json/).

Names may be written "speakingRate" or "speaking_rate", names of a list also as numbers, numbers as text. Unknown names
and wrong values are errors in the words that Google's services use.
"""

from __future__ import annotations

import re
from typing import Any

from .errors import Refused

# A message is {name: type}. A type is "string", "number", "integer", "boolean", "bytes", "any", a tuple of names (an
# enumeration; None for numbers that have no name), another message, or a list with one of these.
Message = dict[str, Any]


def snake(name: str) -> str:
    return re.sub(r"(?<=[a-z0-9])[A-Z]", lambda m: f"_{m[0].lower()}", name)


def read(data: Any, message: Message, path: str = "") -> dict[str, Any]:
    """The fields that are set, under their names in snake_case."""
    if not isinstance(data, dict):
        raise _bad(path, data)
    out = {}
    for key, value in data.items():
        name = snake(key)
        if name not in message:
            where = f" at '{path}'" if path else ""
            raise Refused(
                "invalid",
                f'Invalid JSON payload received. Unknown name "{key[:64]}"{where}: Cannot find field.',
                field=path or None,
            )
        if value is not None:
            out[name] = _value(value, message[name], f"{path}.{name}" if path else name)
    return out


def _value(value: Any, kind: Any, path: str) -> Any:
    if isinstance(kind, dict):
        return read(value, kind, path)
    if isinstance(kind, list):
        return [_value(v, kind[0], f"{path}[{i}]") for i, v in enumerate(value if isinstance(value, list) else [value])]
    if isinstance(kind, tuple):
        if isinstance(value, int) and not isinstance(value, bool) and 0 <= value < len(kind) and kind[value]:
            return kind[value]
        if isinstance(value, str) and value in kind:
            return value
        raise _bad(path, value)
    if kind == "any":
        return value
    if kind in ("string", "bytes"):
        if isinstance(value, str):
            return value.encode("utf-8", "ignore").decode("utf-8")
    elif kind == "boolean":
        if isinstance(value, bool):
            return value
    elif not isinstance(value, bool):
        try:
            number = float(value) if isinstance(value, (int, float, str)) else None
        except (ValueError, OverflowError):
            number = None
        if (
            number is not None
            and number == number
            and abs(number) < 1e300
            and (kind == "number" or number == int(number))
        ):
            return number if kind == "number" else int(number)
    raise _bad(path, value)


def _bad(path: str, value: Any) -> Refused:
    shown = (
        f'"{value[:64]}"'
        if isinstance(value, str)
        else "this value"
        if isinstance(value, (dict, list))
        else str(value)[:64]
    )
    return Refused("invalid", f"Invalid value at '{path or 'the request'}': {shown}", field=path or None)
