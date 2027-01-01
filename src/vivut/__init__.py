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


def normalize(text: str, edition: str = "light") -> str:
    """The text as it is read: numbers, dates, units and abbreviations in words, line by line and without Markdown.

    ViVút Pro, ``edition="pro"``, says the numbers of an English sentence in English."""
    from .editions import NAMES
    from .engine.style import cleaned, without_tags
    from .text.split import _normalize, _pieces

    if not isinstance(text, str):
        raise TypeError(f"normalize needs a string, not {type(text).__name__}.")
    if edition not in NAMES:
        raise ValueError(f"Unknown edition {edition!r}. Available: {', '.join(NAMES)}")
    read = _normalize
    if edition == "pro":
        from .text.bilingual import normalize_mixed as read
    text = text.encode("utf-8", "ignore").decode("utf-8")
    lines = (" ".join(filter(None, map(read, _pieces(line)))) for line in without_tags(cleaned(text)).splitlines())
    return "\n".join(filter(None, lines)).replace("<en>", "").replace("</en>", "")
