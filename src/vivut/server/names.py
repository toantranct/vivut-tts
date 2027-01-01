"""The names of other services: which of our voices answers to them, and which models we take for ours.

Voices are matched by sex. For Google's that is the one in its own list
(https://cloud.google.com/text-to-speech/docs/list-voices-and-types, 18 December 2026). OpenAI does not say it; theirs
are sorted by how most people hear them. Names of one sex are shared between the voice of the North and that of the
South, calm ones and lively ones apart, so that two speakers of a dialogue mostly sound different.
"""

from __future__ import annotations

import re
import unicodedata
from collections.abc import Sequence

from vivut import Voice

MODEL = "vivut-1.0"
MODELS = {"light": MODEL, "pro": "vivut-pro-1.0"}
CREATED = 1798070400  # 24 December 2026, for the lists of models that want a date
LANGUAGE = "vi-VN"

# Ours, then OpenAI, then Gemini and "vi-VN-Chirp3-HD-..." of Google Cloud, then its other names "vi-VN-...". In another model
# the first woman takes the names of the first woman here, and so on.
VOICES = {
    "mai-anh": (
        "female",
        "alloy marin nova",
        "Aoede Autonoe Erinome Kore Leda Pulcherrima Zephyr",
        "Neural2-A Standard-A Wavenet-A",
    ),
    "kim-thanh": (
        "female",
        "coral sage shimmer",
        "Achernar Callirrhoe Despina Gacrux Laomedeia Sulafat Vindemiatrix",
        "Standard-C Wavenet-C",
    ),
    "duc-tri": (
        "male",
        "ash cedar onyx",
        "Alnilam Charon Iapetus Orus Puck Rasalgethi Sadaltager Schedar",
        "Standard-B Wavenet-B",
    ),
    "adam": (
        "male",
        "ballad echo fable verse",
        "Achird Algenib Algieba Enceladus Fenrir Sadachbia Umbriel Zubenelgenubi",
        "Neural2-D Standard-D Wavenet-D",
    ),
}
OPENAI_VOICES = tuple(sorted(name for _, names, _, _ in VOICES.values() for name in names.split()))
GEMINI_VOICES = tuple(sorted(name for _, _, names, _ in VOICES.values() for name in names.split()))
OPENAI_MODELS = ("tts-1", "tts-1-hd", "gpt-4o-mini-tts", "gpt-4o-mini-tts-2025-03-20", "gpt-4o-mini-tts-2025-12-15")
GEMINI_MODELS = (
    "gemini-3.8-flash-tts",
    "gemini-3.8-flash-lite-tts",
    "gemini-3.1-flash-tts-preview",
    "gemini-2.5-pro-preview-tts",
    "gemini-2.5-flash-preview-tts",
)
_MOODS = {
    "happy": "vui",
    "caring": "an-can",
    "sad": "buon",
    "surprised": "ngac-nhien",
    "urgent": "gap",
    "annoyed": "buc",
    "neutral": "",
    "normal": "",
    "binh-thuong": "",
}
LONGEST = 100  # characters of a name
_SPEECH_MODELS = re.compile(r"vivut(-pro)?(-1(\.0)?(-nano)?)?|tts-1(-.+)?|gpt-.+-tts(-.+)?|gemini-.*tts(-.+)?")


def is_speech_model(name: str) -> bool:
    """Ours, or one of OpenAI or Google that speaks, also one that they may bring out next year."""
    return len(name) <= LONGEST and bool(_SPEECH_MODELS.fullmatch(name.lower().removeprefix("models/")))


def plain(name: str) -> str:
    """ "Mai Anh", "vf_mai_anh" and "Đức Trí" -> "mai-anh", "mai-anh", "duc-tri"."""
    letters = unicodedata.normalize("NFD", name[:LONGEST].lower().replace("đ", "d"))
    words = re.findall("[a-z0-9]+", "".join(c for c in letters if not unicodedata.combining(c)))
    return "-".join(words[1:] if words[:1] in (["vf"], ["vm"]) else words)


def mood_id(name: str) -> str:
    """ "Buồn", "sad" and "buon" -> "buon"; "" is the normal voice."""
    wanted = plain(name)
    return _MOODS.get(wanted, wanted)


class Names:
    """Finds the voice that is meant, among those that the model has."""

    def __init__(self, voices: Sequence[Voice]):
        self.voices = list(voices)
        own = {plain(v.id): v for v in voices} | {plain(v.name): v for v in voices}
        self._known, self.alike, place = {}, dict[str, tuple[str, str, str]](), {"female": 0, "male": 0}
        for ours, (gender, *others) in VOICES.items():
            same = [v for v in self.voices if v.gender == gender] or self.voices
            voice = own.get(ours) or same[place[gender] % len(same)]
            place[gender] += 1
            self.alike.setdefault(voice.id, (others[0], others[1], others[2]))
            for name in " ".join(others).split():
                self._known[name.lower()] = voice
        self._known |= own

    def by_gender(self, gender: str) -> Voice:
        """The first voice of a sex, or simply the first one."""
        return next((v for v in self.voices if v.gender == gender), self.voices[0])

    def find(self, name: str) -> Voice | None:
        """One of our names or of theirs: "mai-anh", "nova", "Kore", "vi-VN-Wavenet-C", "vi-VN-Chirp3-HD-Kore"."""
        if len(name) > LONGEST:
            return None
        wanted = re.sub(r"^vi-vn-(vivut-|chirp3-hd-)?", "", name.strip().lower())
        return self._known.get(wanted) or self._known.get(plain(wanted))

    @staticmethod
    def cloud(voice: Voice) -> str:
        """Our name in the pattern of Google Cloud. Programs cut the language off its front."""
        return f"{LANGUAGE}-ViVut-{voice.id}"
