"""The voices of a model, their moods and sounds, under all the names that people have for them."""
from __future__ import annotations

import json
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
# The voices of ViVút Pro, by their names in its files. This is the only place where they have others.
PRO = {
    "baotrang": ("Bảo Trang", "female", "north"),
    "tiendat": ("Tiến Đạt", "male", "north"),
    "kimoanh": ("Kim Oanh", "female", "south"),
    "giahuy": ("Gia Huy", "male", "south"),
}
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


def pro_voices(folder: Path = Path()) -> list[Voice]:
    """The voices of ViVút Pro that the model in a folder has; all of them without one. They share their moods."""
    has, moods = list(PRO), list(MOODS)
    if folder != Path():
        has = json.loads(files.local_file(folder, "mouth.json").read_text(encoding="utf-8"))["voices"]
        moods = json.loads((folder / "moods.json").read_text(encoding="utf-8")) if (folder / "moods.json").exists() else ()
    can = tuple(m.replace("_", "-") for m in MOODS if m in moods)
    return [Voice(id=slug(name).replace("_", "-"), name=name, gender=gender, region=region, moods=can, _file=folder / "voices" / f"{key}.bin")
            for key, (name, gender, region) in PRO.items() if key in has]


def find_voice(voices: list[Voice], name: str | Voice) -> Voice:
    """The voice that is meant; ValueError if there is none."""
    def among(these: list[Voice]) -> Voice | None:
        return next((v for v in these if _plain(str(name)) in (_plain(v.id), slug(v.name), v._file.stem)), None)

    if voice := among(voices):
        return voice
    hint = ""
    if among(pro_voices()):
        hint = ' That one belongs to ViVút Pro: ViVut(edition="pro").'
    elif among(read_voices(files.MODEL)):
        hint = " That one belongs to the light edition: ViVut()."
    raise ValueError(f"Unknown voice {str(name)!r}. Available: {', '.join(v.id for v in voices)}.{hint}" if hint
                     else f"Unknown voice {str(name)!r}. Available: {', '.join(v.id for v in voices)}")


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
