"""PyInstaller asks here what a program needs that uses ViVut, so that it needs no options for it."""
from __future__ import annotations

import os


def hook_dirs() -> list[str]:
    return [os.path.dirname(__file__)]
