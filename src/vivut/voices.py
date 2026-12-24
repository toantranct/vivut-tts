"""The voices of a model, their moods and sounds, under all the names that people have for them."""
from __future__ import annotations

import re
import unicodedata
from dataclasses import dataclass, field
from pathlib import Path

from .engine import files


def slug(name: str) -> str:
    """The name that something has in the files of a model: "ngạc nhiên" -> "ngac_nhien"."""
    letters = unicodedata.normalize("NFD", name.lower().replace("đ", "d"))
    return "_".join(re.findall("[a-z0-9]+", "".join(c for c in letters if not unicodedata.combining(c))))


MOODS = {slug(tag): tag for tag in ("vui", "ân cần", "buồn", "ngạc nhiên", "gấp", "bực")}
SOUNDS = {slug(tag): tag for tag in ("cười", "thở dài", "hắng giọng", "hít thở")}
NEUTRAL = slug("bình thường")
ENGLISH = {"happy": "vui", "caring": "an_can", "sad": "buon", "surprised": "ngac_nhien", "urgent": "gap", "annoyed": "buc",
           "neutral": NEUTRAL}


@dataclass(frozen=True)
class Voice:
    """Somebody who can speak. ``voice="mai-anh"`` and ``voice=tts.voices[0]`` mean the same."""

    id: str  # "mai-anh"
    name: str  # "Mai Anh"
    gender: str  # "female" or "male"
    region: str = ""  # of Vietnam, "north" or "south"; "" if it is not known
    moods: tuple[str, ...] = ()  # "vui", "an-can", ...
    _file: Path = field(default=Path(), repr=False, compare=False)

    def __str__(self) -> str:
        return self.id


def _plain(name: str) -> str:
    """"Mai Anh", "mai-anh" and "vf_mai_anh" -> "mai_anh"."""
    return re.sub(r"^v[fm]_", "", slug(name))


def read_voices(folder: Path) -> list[Voice]:
    """The voices of a model folder, in the order of the model."""
    index, voices = files.read_index(folder), []
    for key in files.list_voices(folder):
        about, plain = index[key], _plain(key)
        can = [name.split("-", 1)[1] for name in index if name.startswith(f"{key}-") and not name.endswith("-moc")]
        moods = [m for m in MOODS if m in can] + [m for m in can if m not in MOODS]
        voices.append(Voice(
            id=plain.replace("_", "-"), name=about.get("name") or plain.replace("_", " ").title(),
            gender=about.get("gender") or ("male" if key.startswith("vm_") else "female"), region=about.get("region", ""),
            moods=tuple(m.replace("_", "-") for m in moods), _file=files.get_voice_path(key, folder)))
    return voices


def find_voice(voices: list[Voice], name: str | Voice) -> Voice:
    """The voice that is meant; ValueError if there is none."""
    wanted = _plain(str(name))
    for voice in voices:
        if wanted in (_plain(voice.id), slug(voice.name)):
            return voice
    raise ValueError(f"Unknown voice {str(name)!r}. Available: {', '.join(v.id for v in voices)}")


def find_mood(voice: Voice, name: str | None) -> str:
    """The name of a mood in the files, "" for none; ValueError if the voice does not have it."""
    wanted = slug(str(name or ""))
    wanted = ENGLISH.get(wanted, wanted)
    if wanted in ("", NEUTRAL):
        return ""
    if wanted.replace("_", "-") not in voice.moods:
        moods = ", ".join(voice.moods) or "none"
        raise ValueError(f"The voice {voice.id} has no mood {name!r}. Available: {moods}")
    return wanted
