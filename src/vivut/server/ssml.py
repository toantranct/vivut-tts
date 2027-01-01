"""SSML for a Vietnamese voice, as Google Cloud reads it
(https://cloud.google.com/text-to-speech/docs/ssml, 10 December 2026).

| Element | What happens |
|---|---|
| speak, p, s | as they say; a sentence without a mark at its end gets a full stop |
| break | `time` up to 60 s, or `strength`; also inside a sentence, which goes on after it. At least 0.2 s are heard |
| say-as | cardinal, ordinal, characters, verbatim, spell-out, fraction, date, time, duration, telephone, unit, |
| | currency, expletive, bleep |
| sub | the alias is read |
| prosody | rate, volume and pitch. Best around whole sentences: the voice starts anew at each change |
| emphasis | an approximation by speed and loudness: strong x 0.85, +3 dB; moderate x 0.92, +1.5 dB; reduced x 1.1, -3 dB |
| voice | by name, or by gender; `language` has to be Vietnamese |
| lang | English is read with the sounds that the voice knows, other languages as Vietnamese |
| google:style | lively, calm, empathetic and apologetic are moods; firm is the normal voice |
| mark | a time point (v1beta1), right to about a syllable |
| audio | nothing is ever loaded from the network: the text inside is read instead, and without any it is an error |
| phoneme | the word inside is read as usual |
| seq, media | one after the other, with `begin` as a pause and `soundLevel` |
| par | an error: two voices at the same time are not possible |
| all others | the tag is ignored and what is inside is read |
"""

from __future__ import annotations

import math
import re
from typing import NamedTuple
from xml.parsers import expat

from vivut import Voice

from .names import Names

BREAKS = {"none": 0.0, "x-weak": 0.2, "weak": 0.35, "medium": 0.6, "strong": 1.0, "x-strong": 1.5}
LONGEST_BREAK, LONGEST_SILENCE = 60.0, 300.0
LONGEST_TAG = 10_000  # milliseconds of one pause in the text, as in the package
LONGEST_NUMBER = 40  # characters of a number or a word in an attribute
LONGEST_FIELDS = 200  # characters of a date, a time and so on in <say-as>
RATES = {"x-slow": 0.6, "slow": 0.8, "medium": 1.0, "fast": 1.25, "x-fast": 1.6, "default": 1.0}
VOLUMES = {"silent": -96.0, "x-soft": -12.0, "soft": -6.0, "medium": 0.0, "loud": 4.0, "x-loud": 8.0, "default": 0.0}
PITCHES = {"x-low": -4.0, "low": -2.0, "medium": 0.0, "high": 2.0, "x-high": 4.0, "default": 0.0}
EMPHASIS = {"strong": (0.85, 3.0), "moderate": (0.92, 1.5), "none": (1.0, 0.0), "reduced": (1.1, -3.0)}
STYLES = {"lively": "vui", "calm": "an-can", "empathetic": "an-can", "apologetic": "buon", "firm": ""}
_DIGITS = dict(zip("0123456789", "không một hai ba bốn năm sáu bảy tám chín".split()))
_UNITS = {"h": "giờ", "m": "phút", "s": "giây", "ms": "mi li giây"}


class BadSsml(ValueError):
    """What is wrong with a document."""


class Line(NamedTuple):
    """Words that are said in one way."""

    text: str
    voice: Voice
    mood: str = ""
    speed: float = 1.0
    db: float = 0.0
    pitch: float = 0.0  # semitones
    joined: bool = False  # it goes on in the middle of a sentence of the line before
    beep: float = 0.0  # seconds of a tone instead of the words
    marks: tuple[tuple[int, str], ...] = ()  # how many characters of the text come before it, its name
    wishes: tuple[tuple[str, float], ...] = ()  # pace, liveliness and seed, which ViVút Pro has


def seconds(text: str) -> float:
    """ "3s", "250ms" and "+1.5s" in seconds."""
    text = (text or "").strip()
    m = re.fullmatch(r"\+?\s*(\d*\.?\d+)\s*(ms|s|min|h)?", text) if len(text) <= LONGEST_NUMBER else None
    if not m:
        raise BadSsml(f"{text[:LONGEST_NUMBER]!r} is not a time such as 3s or 250ms")
    return float(m[1]) * {"ms": 0.001, "min": 60, "h": 3600}.get(m[2] or "s", 1)


def pause_tag(length: float) -> str:
    """A pause in the text. One tag can last ten seconds at most, and tags in a row add up."""
    tags, rest = divmod(round(length * 1000), LONGEST_TAG)
    return f"[nghỉ {LONGEST_TAG}ms]" * tags + (f"[nghỉ {rest}ms]" if rest or not tags else "")


# Numbers and letters


def _spell(text: str) -> str:
    return ", ".join(" ".join(_DIGITS.get(c, c.upper()) for c in word if c.isalnum()) for word in text.split())


def _telephone(text: str) -> str:
    groups = []
    for digits in re.findall(r"\d+", text):
        while len(digits) > 4:  # 0912345678 -> 0912 345 678
            groups.append(digits[: len(digits) % 3 or 3] if len(digits) % 3 != 1 else digits[:4])
            digits = digits[len(groups[-1]) :]
        groups.append(digits)
    plus = "cộng " if text.strip().startswith("+") else ""
    return plus + ", ".join(" ".join(_DIGITS[c] for c in g) for g in groups if g)


def _fields(text: str, form: str, lengths: dict[str, int]) -> dict[str, int]:
    """The numbers of a date or a time by the letters of its format, such as "yyyymmdd", "dm" or "hms"."""
    letters = [m[0] for m in re.finditer(r"([a-z])\1*", form)]
    parts = re.findall(r"\d+", text)
    if len(parts) == 1 and len(letters) > 1:  # all digits in one row
        row, parts = parts[0], []
        for x in letters:
            size = len(x) if len(x) > 1 else lengths[x]
            parts.append(row[:size])
            row = row[size:]
    return {x[0]: int(n) for x, n in zip(letters, parts) if n}


def _date(text: str, form: str) -> str:
    if not form:
        return text
    f = _fields(text, re.sub("[^ymd]", "", form.lower()), {"y": 4, "m": 2, "d": 2})
    words = [f"{name} {f[x]}" for x, name in (("d", "ngày"), ("m", "tháng"), ("y", "năm")) if x in f]
    return " ".join(words) or text


def _time(text: str, form: str, detail: str) -> str:
    form = form.lower() or "hms12"
    f = _fields(text, re.sub("[^hms]", "", form), {"h": 1, "m": 2, "s": 2})
    if "h" not in f:
        return text
    half = re.search(r"([ap])\.?\s*m\b", text.lower())
    hour, words = f["h"], ""
    if half and (detail != "1" or "12" in form):
        late = half[1] == "p"
        words = "sáng" if not late else "trưa" if hour == 12 else "chiều" if hour < 6 else "tối" if hour < 10 else "đêm"
        hour = 0 if hour == 12 and not late else hour
    said = [f"{hour} giờ"]
    if f.get("m") or f.get("s"):
        said.append(f"{f.get('m', 0)} phút")
    if f.get("s"):
        said.append(f"{f['s']} giây")
    return " ".join([*said, words]).strip()


def _duration(text: str, form: str) -> str:
    letters = re.findall(r"ms|[hms]", form.lower()) or ["h", "m", "s"]
    said = [
        f"{int(n)} {'tiếng' if x == 'h' else _UNITS[x]}" for x, n in zip(letters, re.findall(r"\d+", text)) if int(n)
    ]
    return " ".join(said) or text


def say_as(text: str, kind: str, form: str = "", detail: str = "") -> str:
    """The words for a text of the kind that ``interpret-as`` names."""
    text = " ".join(text.split())
    if kind in ("fraction", "telephone", "date", "time", "duration") and len(text) > LONGEST_FIELDS:
        raise BadSsml(f"The text of <say-as interpret-as={kind!r}> can have {LONGEST_FIELDS} characters at most")
    if kind in ("characters", "verbatim", "spell-out", "digits"):
        return _spell(text)
    if kind == "ordinal":
        number = re.sub(r"\D", "", text)
        return f"thứ {number}" if number else text
    if kind == "fraction":
        return re.sub(r"\s*\+\s*", " và ", re.sub(r"(\d+)\s*/\s*(\d+)", r"\1 phần \2", text))
    if kind == "telephone":
        return _telephone(text) or text
    if kind == "date":
        return _date(text, form)
    if kind == "time":
        return _time(text, form, detail)
    if kind == "duration":
        return _duration(text, form)
    if kind in ("cardinal", "number", "unit", "currency", "address", "name"):
        return text
    raise BadSsml(f"say-as cannot be interpreted as {kind!r}")


# Attributes of <prosody>


def _number(text: str, unit: str) -> float | None:
    text = text.strip()
    m = re.fullmatch(rf"([+-]?\d*\.?\d+)\s*{unit}", text, re.I) if len(text) <= LONGEST_NUMBER else None
    return float(m[1]) if m else None


def rate_of(text: str) -> float:
    """A factor: "slow", "120%", "+20%", "1.2"."""
    text = text.strip().lower()
    if text in RATES:
        return RATES[text]
    percent = _number(text, "%")
    if percent is not None:
        value = 1 + percent / 100 if text[0] in "+-" else percent / 100
    else:
        value = _number(text, "")
    if value is None or not 0 < value < 1e6:
        raise BadSsml(f"{text[:LONGEST_NUMBER]!r} is not a rate such as slow, 80% or +20%")
    return value


def volume_of(text: str) -> float:
    """Decibels: "loud", "+6dB", and the scale from 0 to 100 of SSML 1.0, where 100 is normal."""
    text = text.strip().lower()
    if text in VOLUMES:
        return VOLUMES[text]
    db = _number(text, "db")
    if db is None and (scale := _number(text, "")) is not None and 0 <= scale <= 100 and text[0] not in "+-":
        db = -96.0 if scale == 0 else max((scale - 100) / 5, -96.0)
    if db is None:
        raise BadSsml(f"{text[:LONGEST_NUMBER]!r} is not a volume such as soft, loud or +6dB")
    return db


def pitch_of(text: str) -> float:
    """Semitones: "high", "+2st", "-10%"."""
    text = text.strip().lower()
    if text in PITCHES:
        return PITCHES[text]
    steps = _number(text, "st")
    if steps is None and (percent := _number(text, "%")) is not None and percent > -100:
        steps = 12 * math.log2(1 + percent / 100)
    if steps is None:
        raise BadSsml(f"{text[:LONGEST_NUMBER]!r} is not a pitch such as low, +2st or -10%")
    return steps


# The document


class _State(NamedTuple):
    voice: Voice
    mood: str
    speed: float
    db: float
    pitch: float
    english: bool = False


_BLOCKS = {"p": "\n\n", "paragraph": "\n\n", "s": " ", "sentence": " "}


class _Reader:
    def __init__(self, names: Names, base: Line):
        self.names = names
        self.now = _State(base.voice, base.mood, base.speed, base.db, base.pitch)
        self.stack: list[tuple[str, _State, dict[str, str]]] = []
        self.lines: list[Line] = []
        self.text, self.marks = "", []
        self.inside: list[str] | None = None  # the text of <say-as>, <sub> or <audio>, which is needed as a whole
        self.hidden = 0  # how deep in <desc> or <sub>
        self.silence = 0.0
        self.seen_speak = False

    # Text

    def words(self, data: str) -> None:
        if self.hidden:
            return
        if self.inside is not None:
            self.inside.append(data)
            return
        data = re.sub(r"\s+", " ", data)
        if not self.text or self.text[-1].isspace():
            data = data.lstrip()
        self.text += data

    def flush(self) -> None:
        """The words so far are a line of their own: what follows is said in another way."""
        text = self.text.rstrip()
        if text or self.marks:
            before = self.lines[-1].text if self.lines else "."
            joined = bool(self.lines) and not re.search(r"[.!?…\n][\"'”’)»\]]*$|\[nghỉ \d+ms\]$", before.rstrip())
            now = self.now
            self.lines.append(
                Line(text, now.voice, now.mood, now.speed, now.db, now.pitch, joined, marks=tuple(self.marks))
            )
        self.text, self.marks = "", []

    def end_sentence(self, gap: str) -> None:
        text = self.text.rstrip()
        if text and re.search(r"\w[\"'”’)»]*$", text[-20:]):
            text += "."
        self.text = text + gap if text else ""
        if not text and self.lines and gap == "\n\n":
            self.lines[-1] = self.lines[-1]._replace(text=self.lines[-1].text.rstrip() + "\n")

    def pause(self, length: float) -> None:
        if length > LONGEST_BREAK:
            raise BadSsml(f"A break can last {LONGEST_BREAK:.0f} s at most, not {length:g} s")
        self.silence += length
        if self.silence > LONGEST_SILENCE:
            raise BadSsml(f"All breaks together can last {LONGEST_SILENCE:.0f} s at most")
        if length > 0:
            space = "" if not self.text or self.text[-1].isspace() else " "
            self.text += f"{space}{pause_tag(length)} "

    # Elements

    def start(self, tag: str, attributes: dict[str, str]) -> None:
        tag = tag.lower()
        a = {k.lower(): v for k, v in attributes.items()}
        if not self.stack and tag != "speak":
            raise BadSsml("The document has to begin with <speak>")
        self.stack.append((tag, self.now, a))
        if self.inside is not None and tag not in ("desc", "break", "sub"):
            return
        new = self.now
        if tag in _BLOCKS:
            self.end_sentence(_BLOCKS[tag])
        elif tag == "break":
            if "time" in a:
                self.pause(seconds(a["time"]))
            else:
                strength = a.get("strength", "medium").lower()
                if strength not in BREAKS:
                    raise BadSsml(f"{strength!r} is not the strength of a break. There are: {', '.join(BREAKS)}")
                self.pause(BREAKS[strength])
        elif tag == "say-as":
            if not a.get("interpret-as"):
                raise BadSsml("<say-as> needs the attribute interpret-as")
            self.inside = []
        elif tag == "sub":
            if a.get("alias") is None:
                raise BadSsml("<sub> needs the attribute alias")
            self.words(a["alias"])
            self.hidden += 1
        elif tag == "desc":
            self.hidden += 1
        elif tag == "audio":
            self.inside = []
        elif tag == "mark":
            if not a.get("name"):
                raise BadSsml("<mark> needs the attribute name")
            self.marks.append((len(self.text), a["name"]))
        elif tag == "prosody":
            new = new._replace(
                speed=new.speed * rate_of(a["rate"]) if "rate" in a else new.speed,
                db=new.db + volume_of(a["volume"]) if "volume" in a else new.db,
                pitch=new.pitch + pitch_of(a["pitch"]) if "pitch" in a else new.pitch,
            )
        elif tag == "emphasis":
            level = a.get("level", "moderate").lower()
            if level not in EMPHASIS:
                raise BadSsml(f"{level!r} is not a level of emphasis. There are: {', '.join(EMPHASIS)}")
            new = new._replace(speed=new.speed * EMPHASIS[level][0], db=new.db + EMPHASIS[level][1])
        elif tag == "voice":
            new = new._replace(voice=self.voice(a))
        elif tag == "lang":
            new = new._replace(english=a.get("xml:lang", "").lower().startswith("en"))
        elif tag == "google:style":
            style = a.get("name", "").lower()
            if style not in STYLES:
                raise BadSsml(f"{style!r} is not a style. There are: {', '.join(STYLES)}")
            new = new._replace(mood=STYLES[style])
        elif tag == "media":
            self.flush()
            if begin := a.get("begin"):
                self.pause(seconds(begin.rpartition("+")[2]) if re.search(r"\d", begin) else 0.0)
            if "soundlevel" in a:
                new = new._replace(db=new.db + volume_of(a["soundlevel"]))
        elif tag == "par":
            raise BadSsml("<par> is not possible: there is one voice at a time. Use <seq>")
        self.change(new)

    def end(self, tag: str) -> None:
        tag, before, a = self.stack.pop()
        if tag in ("sub", "desc"):
            self.hidden -= 1
        elif tag in _BLOCKS and self.inside is None:
            self.end_sentence(_BLOCKS[tag])
        elif tag in ("say-as", "audio") and not any(t in ("say-as", "audio") for t, _, _ in self.stack):
            text, self.inside = "".join(self.inside or []), None
            if tag == "audio":
                if not text.strip():
                    raise BadSsml(
                        "<audio>: this server loads nothing from the network. Put words to read instead inside it"
                    )
                self.words(text)
            elif a["interpret-as"].lower() in ("expletive", "bleep"):
                self.flush()
                self.lines.append(
                    Line("", self.now.voice, beep=min(0.25 * max(len(text.split()), 1), 3.0), db=self.now.db)
                )
            else:
                self.words(say_as(text, a["interpret-as"].lower(), a.get("format", ""), a.get("detail", "")))
        self.change(before)

    def change(self, new: _State) -> None:
        if new[:-1] != self.now[:-1]:
            self.flush()
        elif new.english != self.now.english:
            self.text += "<en>" if new.english else "</en>"
        self.now = new

    def voice(self, a: dict[str, str]) -> Voice:
        if name := a.get("name"):
            voice = self.names.find(name)
            if voice is None:
                raise BadSsml(f"Voice '{name[:64]}' does not exist. Is it misspelled?")
            return voice
        language = a.get("language", a.get("xml:lang", "vi")).lower()
        if language.split("-")[0] != "vi":
            raise BadSsml(f"<voice language={language[:64]!r}>: ViVút speaks Vietnamese only")
        gender = a.get("gender", "").lower()
        return self.names.by_gender(gender) if gender in ("male", "female") else self.now.voice


def read_ssml(source: str, names: Names, base: Line) -> list[Line]:
    """The lines of a document. ``base`` tells how is said what the document does not say otherwise."""
    reader = _Reader(names, base)
    parser = expat.ParserCreate("utf-8")  # whatever the document says about itself: it came as text
    parser.buffer_text = True

    def refuse(*_: object) -> None:
        raise BadSsml("A document type or an entity is not allowed")

    parser.StartDoctypeDeclHandler = parser.EntityDeclHandler = refuse
    parser.StartElementHandler, parser.EndElementHandler = reader.start, reader.end
    parser.CharacterDataHandler = reader.words
    try:
        parser.Parse(source.strip().encode("utf-8", "ignore"), True)
    except expat.ExpatError as e:
        raise BadSsml(
            f"The document is not well-formed: {expat.ErrorString(e.code)}, line {e.lineno}, column {e.offset + 1}"
        ) from e
    reader.flush()
    return reader.lines
