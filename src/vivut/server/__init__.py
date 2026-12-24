"""ViVút as a server: `vivut serve`.

Programs that use the speech services of OpenAI or Google change one address and speak Vietnamese, on this computer.

    from vivut.server import create_app      # an ASGI application, for a server or a program of your own
"""

from __future__ import annotations

from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from .app import create_app
    from .settings import Settings

__all__ = ["Settings", "create_app", "main"]


def __getattr__(name: str):  # so that `vivut --help` does not load a server
    if name == "create_app":
        from .app import create_app

        return create_app
    if name == "Settings":
        from .settings import Settings

        return Settings
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


def main(argv: list[str] | None = None) -> int:
    """`vivut serve`"""
    from .cli import main as serve

    return serve(argv)
