"""What can be set, on the command line or in the environment."""

from __future__ import annotations

import os
import re
from collections.abc import Iterable, Mapping
from dataclasses import dataclass, field, fields

from vivut.editions import NAMES
from vivut.engine.cores import usable_cores


def _listed(values: Iterable[str]) -> tuple[str, ...]:
    """Every entry can hold several, with commas or spaces between them. A slash at the end does not count."""
    values = (values,) if isinstance(values, str) else values
    return tuple(part.rstrip("/").lower() for value in values for part in value.replace(",", " ").split())


def name_of(host: str) -> str:
    """The name in "example.com:8040", "127.0.0.1" or "[::1]:8040"."""
    return (host if host.endswith("]") else re.sub(r":\d*$", "", host)).lower()


_LEAST = {
    "port": 0,
    "workers": 1,
    "parallel": 0,
    "queue": 0,
    "patience": 0,
    "conversations": 0,
    "max_chars": 0,
    "max_body": 1000,
    "slow": 0.1,
    "stall": 0.1,
    "threads": 1,
}


@dataclass(frozen=True)
class Settings:
    """All settings with their defaults. ``Settings.read()`` takes them from the environment: VIVUT_PORT and so on."""

    host: str = "127.0.0.1"  # only this computer; 0.0.0.0 is everybody
    port: int = 8040
    api_key: str = field(default="", repr=False)  # everybody may ask if there is none
    cors: tuple[str, ...] = ()  # pages of these sites may ask, such as https://example.com; "*" is all
    hosts: tuple[str, ...] = ()  # its names beside localhost, such as that of a proxy in front of it; "*" is all
    workers: int = 1  # processes, each with a model of its own
    parallel: int = 0  # answers at the same time in each of them; 0: twice the number of cores, at most 32
    queue: int = 100  # how many more may wait
    patience: float = 15.0  # how many seconds they wait
    conversations: int = 64  # open WebSockets
    max_chars: int = 0  # the longest text; 0: what each interface has in its documentation
    max_body: int = 1 << 20  # bytes of a request
    slow: float = 10.0  # seconds in which a request has to be here
    stall: float = 60.0  # seconds after which a client that takes nothing is given up
    voice: str = ""  # for those who do not ask for one
    edition: str = ""  # "light" or "pro"; "" is what is in the folder of ``model``, or light
    model: str = ""  # the folder of another model, or of ViVút Pro on a computer without a network
    threads: int = 1  # of the model for one answer

    def __post_init__(self) -> None:
        for name, least in _LEAST.items():
            if not getattr(self, name) >= least:
                raise ValueError(f"{name} (VIVUT_{name.upper()}) must be at least {least}, not {getattr(self, name)}")
        if self.edition not in ("", *NAMES):
            raise ValueError(f"edition (VIVUT_EDITION) must be one of {', '.join(NAMES)}, not {self.edition!r}")
        if self.port > 65535:
            raise ValueError(f"port (VIVUT_PORT) must be at most 65535, not {self.port}")
        if not self.api_key.isascii() or not self.api_key.isprintable() or " " in self.api_key:
            raise ValueError("VIVUT_API_KEY can only have ASCII letters, digits and signs: it is sent in HTTP headers")
        sites, hosts = _listed(self.cors), tuple(name_of(h.split("://")[-1].split("/")[0]) for h in _listed(self.hosts))
        for site in sites:
            if site not in ("*", "null") and not re.fullmatch(r"[a-z][a-z0-9+.-]*://[^/]+", site):
                raise ValueError(f"A site for --cors is written as https://example.com, not {site!r}")
        object.__setattr__(self, "cors", sites)
        object.__setattr__(self, "hosts", hosts)

    @property
    def turns(self) -> int:
        return self.parallel or min(max(2 * usable_cores(), 4), 32)

    @property
    def local(self) -> bool:
        """Whether only this computer can reach the server."""
        return self.host in ("127.0.0.1", "localhost", "::1")

    @classmethod
    def read(cls, environment: Mapping[str, str] | None = None) -> Settings:
        environment = os.environ if environment is None else environment
        found = {}
        for f in fields(cls):
            text = environment.get(f"VIVUT_{f.name.upper()}", "").strip()
            if not text:
                continue
            default = f.default
            try:
                found[f.name] = (text,) if isinstance(default, tuple) else type(default)(text)
            except ValueError as e:
                raise ValueError(f"VIVUT_{f.name.upper()} must be a number, not {text!r}") from e
        return cls(**found)

    def environment(self) -> dict[str, str]:
        """The same as variables, for processes that are started from this one."""
        out = {}
        for f in fields(self):
            value = getattr(self, f.name)
            out[f"VIVUT_{f.name.upper()}"] = " ".join(value) if isinstance(value, tuple) else str(value)
        return out
