from __future__ import annotations

import pytest

from vivut import ViVut


@pytest.fixture(scope="session")
def tts():
    """One voice for all tests, as a program would have it."""
    return ViVut()
