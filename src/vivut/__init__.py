"""ViVút: Vietnamese speech at lightning speed.

    from vivut import ViVut
    tts = ViVut()
    tts.speak("Xin chào!").save("chao.wav")
"""

from __future__ import annotations

from ._version import __version__
from .audio import Audio, Word
from .tts import ViVut
from .voices import Voice

__all__ = ["Audio", "ViVut", "Voice", "Word", "__version__", "normalize"]


def normalize(text: str) -> str:
    """The text as it is read: numbers, dates, units and abbreviations in words, line by line and without Markdown."""
    from .text.split import _normalize, _pieces
    from .text.textnorm_vi_rules import without_markdown

    if not isinstance(text, str):
        raise TypeError(f"normalize needs a string, not {type(text).__name__}.")
    text = text.encode("utf-8", "ignore").decode("utf-8")
    lines = (" ".join(filter(None, map(_normalize, _pieces(line)))) for line in without_markdown(text).splitlines())
    return "\n".join(filter(None, lines)).replace("<en>", "").replace("</en>", "")
