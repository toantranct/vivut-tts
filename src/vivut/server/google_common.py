"""What the two speech services of Google have in common: the form of errors, tags in the text, and dialogues."""

from __future__ import annotations

import base64
import json
import re
import secrets
from typing import Any

from starlette.responses import Response

from .errors import Json, Refused
from .manner import Manner, understand
from .names import Names
from .ssml import Line, pause_tag

_STATUS = {
    "invalid": (400, "INVALID_ARGUMENT"),
    "no key": (403, "PERMISSION_DENIED"),
    "wrong key": (400, "INVALID_ARGUMENT"),
    "forbidden": (403, "PERMISSION_DENIED"),
    "not found": (404, "NOT_FOUND"),
    "wrong method": (404, "NOT_FOUND"),
    "too slow": (408, "DEADLINE_EXCEEDED"),
    "too large": (400, "INVALID_ARGUMENT"),
    "busy": (429, "RESOURCE_EXHAUSTED"),
    "failed": (500, "INTERNAL"),
    "closing": (503, "UNAVAILABLE"),
}
_TYPE = "type.googleapis.com/google.rpc."


def refuse(e: Refused) -> Response:
    """An error as in https://cloud.google.com/apis/design/errors."""
    code, status = _STATUS[e.kind]
    error: dict[str, Any] = {"code": code, "message": e.message, "status": status}
    if e.kind == "no key":
        error["message"] = (
            "Method doesn't allow unregistered callers (callers without established identity). Please use API Key or "
            "other form of API consumer identity to call this API."
        )
    elif e.kind == "wrong key":
        error["message"] = "API key not valid. Please pass a valid API key."
        error["details"] = [{"@type": f"{_TYPE}ErrorInfo", "reason": "API_KEY_INVALID", "domain": "googleapis.com"}]
    elif e.field:
        error["details"] = [
            {"@type": f"{_TYPE}BadRequest", "fieldViolations": [{"field": e.field, "description": e.message}]}
        ]
    elif e.retry_after:
        error["details"] = [{"@type": f"{_TYPE}RetryInfo", "retryDelay": f"{e.retry_after}s"}]
    return Json({"error": error}, code, e.headers)


def invalid(message: str, field: str | None = None) -> Refused:
    return Refused("invalid", message, field=field)


def check_language(code: str, field: str, pro: bool = False) -> None:
    """ViVút Pro also reads English, with the same voices."""
    if code and code.lower().split("-")[0] not in ("vi", "vie", *(("en", "eng") if pro else ())):
        speaks = "ViVút Pro speaks Vietnamese and English: vi-VN, en-US." if pro else "ViVút speaks Vietnamese only: vi-VN."
        raise invalid(f"Requested language code '{code[:32]}' is not supported. {speaks}", field)


_LARGE = 3 << 18  # bytes; base64 needs a multiple of three
SOUND = secrets.token_hex(16)  # stands for it in an answer; nobody can send the same by chance or on purpose


def json_with(sound: bytes, answer: Any) -> bytes:
    """The JSON of an answer with the sound in it. Sounds are large, so there are few copies of them on the way."""
    head, tail = json.dumps(answer, separators=(",", ":")).split(SOUND)
    if len(sound) < _LARGE:
        return b"".join((head.encode(), base64.b64encode(sound), tail.encode()))
    out = bytearray(head.encode())
    for start in range(0, len(sound), _LARGE):
        out += base64.b64encode(sound[start : start + _LARGE])
    out += tail.encode()
    return out  # type: ignore[return-value]  # one more copy only to have the usual type is not worth it


# Tags of Gemini: <laugh>, <short pause>, and [laughs] of its earlier models. What is not here is left out.
_SOUNDS = (
    (r"(?:chuckl|giggl|snicker)\w*", "[cười nhẹ]"),
    (r"(?:cackl|burst\w* out laugh)\w*", "[cười to]"),
    (r"laugh\w*", "[cười]"),
    (r"sigh\w*|exhal\w*|groan\w*", "[thở dài]"),
    (r"throat[- ]?clearing|clear\w* (?:\w+ )?throat|cough\w*|ahem", "[hắng giọng]"),
    (r"(?:heavy )?breath\w*|inhal\w*", "[hít thở]"),
    (r"pause short|short pause", pause_tag(0.4)),
    (r"pause|medium pause", pause_tag(0.8)),
    (r"pause long|long pause", pause_tag(1.5)),
)
_VOCAL = (
    "argh|cheer|cry|gasp|growl|grunt|grr|hiss|moan|pant|pff|phew|scream|shout|shriek|sneeze|snort|sob|tsk|whimper|"
    "whisper|yawn"
)
_TAG = re.compile(r"<([A-Za-z][A-Za-z -]{1,30})>|\[([A-Za-z][A-Za-z -]{1,30})\]")


def our_tags(text: str) -> str:
    """The tags of Gemini and Chirp as ours: <laugh> is [cười], [pause long] is [nghỉ 1500ms]."""

    def ours(m: re.Match[str]) -> str:
        words = (m[1] or m[2]).strip().lower()
        for pattern, tag in _SOUNDS:
            if re.fullmatch(pattern, words):
                return f" {tag} "
        # Styles in brackets, such as [excited], were for the models before Gemini 3.8.
        if mood := understand(words).mood:
            return f" [{mood.replace('-', ' ')}] "
        return " " if m[1] or re.match(_VOCAL, words) else m[0]

    return re.sub(r"[ \t]{2,}", " ", _TAG.sub(ours, text)).strip(" ")


_SAY = re.compile(
    r"\s*(?:please\s+)?(?:say|read|speak|tell|narrate|recite|whisper|tts|generate|nói|đọc|kể|hãy (?:nói|đọc|kể))\b"
    r"([^:\n\"“]{0,300}):\s*",
    re.I,
)


def split_prompt(text: str) -> tuple[str, str]:
    """The prompt and the words of "Say cheerfully: Have a wonderful day!", as Gemini's earlier models took it."""
    m = _SAY.match(text)
    if not m or not text[m.end() :].strip():
        return "", text
    return m[0], text[m.end() :].strip().strip('"“”')


def dialogue(text: str, speakers: list[str]) -> tuple[str, list[tuple[str, str]]]:
    """What stands before the first speaker, and (speaker, words) for each turn of "Joe: Hi!\\nJane: Hello."."""
    names, space = "|".join(re.escape(s) for s in sorted(speakers, key=len, reverse=True) if s), r"[^\S\n]*"
    parts = re.split(rf"(?:^|\n|(?<=[.!?…]) ){space}({names}){space}:\s*", text) if names else [text]
    return parts[0].strip(), [(who, words.strip()) for who, words in zip(parts[1::2], parts[2::2]) if words.strip()]


def manner_for(speaker: str, prompt: str, speakers: list[str]) -> Manner:
    """What a prompt wants of one speaker: "Make Joe sound tired, and Jane sound happy", or the same for all."""
    if speaker and speaker in prompt:
        rest = prompt.split(speaker, 1)[1]
        ends = [rest.find(other) for other in speakers if other != speaker and other in rest]
        return understand(rest[: min(ends)] if ends else rest)
    return understand(prompt)


def with_manner(line: Line, manner: Manner) -> Line:
    mood = manner.mood if manner.mood in line.voice.moods else ""
    return line._replace(mood=mood or line.mood, speed=line.speed * manner.speed)


def find_voice(names: Names, name: str, field: str) -> Any:
    voice = names.find(name)
    if voice is None:
        ours = ", ".join(names.cloud(v) for v in names.voices)
        raise invalid(
            f"Voice '{name[:64]}' does not exist. Is it misspelled? There are: {ours}; the names of Google's Vietnamese "
            "voices are taken for them.",
            field,
        )
    return voice
