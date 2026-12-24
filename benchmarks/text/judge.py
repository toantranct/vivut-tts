"""Is this the way a Vietnamese speaker would read the sentence? The judge of the test set, without dependencies.

``accepts(accept, output)`` compares the output of a text normalizer with the accepted readings of a sentence:

    giá (một triệu rưỡi|một phẩy năm triệu) (một|mỗi|trên) tháng     one of the forms in brackets, which may be empty
    file {PDF}                                                       letters, by any of their names or as they are
    mua trên [Shopee]                                                a foreign word or name, as it is or respelled

Case, punctuation, the place of the tone mark ("hoà", "hòa"), "y" or "i" ("kỹ", "kĩ"), northern or southern number words
("nghìn", "ngàn"; "linh", "lẻ") and the spelling of borrowed units ("kilôgam", "ki-lô-gam") make no difference.
"""

from __future__ import annotations

import re
import unicodedata
from functools import lru_cache

# -- the same word in another spelling ---------------------------------------------------------------

_MARKS = "\u0300\u0301\u0303\u0309\u0323"
# Loan words, written in many ways. The first column is a pattern for whole words.
_SPELLINGS = [
    (re.compile(rf"(?<!\S)(?:{pattern})(?!\S)"), word)
    for pattern, word in (
        ("ngàn", "nghìn"),
        ("lẻ", "linh"),
        ("(mươi|linh) bốn(?! mươi)", r"\1 tư"),
        ("mươi nhăm", "mươi lăm"),
        ("phần bốn(?! mươi| trăm| nghìn)", "phần tư"),
        ("kilogam|kilôgam|kilogram|kilôgram|k[iíý] lô gram|kilo gam", "ki lô gam"),
        ("kilomet|kilomét|kilômét|k[iíý] lô met|kilo mét|k[iíý] lô mét", "ki lô mét"),
        ("kilo|kilô|k[iíý] lô|ki lo", "ki lô"),
        ("(?:centi|xenti|xăngti|xen ti|xăng ti|sen ti|xăng tơ|centi )(?: ?m[eé]t)", "xen ti mét"),
        ("milli|mili|mily|mi ly", "mi li"),
        ("mi ?li ?m[eé]t", "mi li mét"),
        ("mi ?li ?l[ií]t", "mi li lít"),
        ("mi ?li ?gra?m|mi ?li ?gam", "mi li gam"),
        ("met", "mét"),
        ("lit", "lít"),
        ("gram|gờ ram|gờ ram mờ", "gam"),
        ("héc ?ta|hec ?ta|hecta|ha", "héc ta"),
        ("đôla|dollar|dollars|đô la mĩ", "đô la"),
        ("euro|ơrô|ơ rô|u rô|ê rô|ơ ro|eu rô", "ơ rô"),
        ("kilowatt|kilôoát|kilo ?watt|ki lô ?watt|ki lô oắt|ki lô quát|ki lô oát", "ki lô oát"),
        ("watt|oắt|quát|wát", "oát"),
        ("volt|von", "vôn"),
        ("hertz|hẹc|hec|héc zơ|hẹt|hezt|hẹc zơ|héc", "héc"),
        ("gigabyte|gigabai|(?:giga|gi ga|ghi ga|gíga) (?:byte|bai|bít|bit|bi)", "gi ga bai"),
        ("giga|ghi ga", "gi ga"),
        ("megabyte|megabai|(?:mega|mê ga) (?:byte|bai)", "mê ga bai"),
        ("mega", "mê ga"),
        ("terabyte|(?:tera|tê ra) (?:byte|bai)", "tê ra bai"),
        ("bit", "bít"),
        ("ampe|ampere", "am pe"),
        ("vaccine|vacxin|vắcxin|vắc xin|văcxin", "vắc xin"),
        ("a móc|a vòng|a cong", "a còng"),
    )
]


@lru_cache(maxsize=1 << 16)
def _word(word: str) -> str:
    """A syllable with one place for its tone mark and one spelling of a final "y"."""
    letters = unicodedata.normalize("NFD", word)
    marks = [c for c in letters if c in _MARKS]
    if len(marks) == 1:
        bare = unicodedata.normalize("NFC", letters.replace(marks[0], ""))
        if bare.endswith(("oa", "oe", "uy")) and not bare.startswith("qu"):  # both "hoà" and "hòa" are right
            word = unicodedata.normalize("NFC", bare + marks[0])
    if re.fullmatch(r"(?:[bcdđghklmnpqrstvx]|ch|gh|gi|kh|nh|ph|th|tr|qu)[yýỳỷỹỵ]", word):
        word = word[:-1] + "iíìỉĩị"["yýỳỷỹỵ".index(word[-1])]
    return word


def canonical(text: str) -> str:
    """Small letters, one space after every word, nothing but words; one spelling for each word."""
    text = unicodedata.normalize("NFC", re.sub(r"</?[a-z]+>", " ", text)).lower()
    text = "".join(c if c.isalnum() else " " for c in text if unicodedata.category(c) != "Cf")
    text = " ".join(map(_word, text.split()))
    for pattern, word in _SPELLINGS:
        text = pattern.sub(word, text)
    return text + " " if text else ""


# -- accepted readings -------------------------------------------------------------------------------

_LETTERS = {
    "a": "ây|ei|ê",
    "ă": "á|ắ",
    "â": "ớ",
    "b": "bê|bờ|bi",
    "c": "xê|cờ|xi|si",
    "d": "đê|dê|đờ|dờ|đi",
    "đ": "đê|đờ",
    "e": "ê|i|ơ",
    "f": "ép|ép phờ|phờ|ép pờ|ếp",
    "g": "gờ|giê|gi|gê|di|dê|ghi|ghê",
    "h": "hát|hắt|hờ|ếch|ết|êch|hắc|ây chờ",
    "i": "ai|i ngắn",
    "j": "gi|giây|chây|giê|dây|bi|di|dê|ji",
    "k": "ca|ka|cờ|kê|kây|cây|khờ",
    "l": "lờ|eo|e lờ|en lờ|ê lờ|eo lờ|en",
    "m": "mờ|em|em mờ|e mờ|ê mờ|am",
    "n": "nờ|en|en nờ|e nờ|ê nờ|an",
    "o": "ô|âu",
    "ô": "ô",
    "ơ": "ơ",
    "ê": "ê",
    "p": "pê|pờ|phê|pi|bê|pơ",
    "q": "quy|qui|cu|quờ|kiu|cờ",
    "r": "rờ|e rờ|ê rờ|a|ơ rờ|ra|ét rờ|a rờ",
    "s": "ét|sờ|ét sờ|ét xì|ét xờ|xì|ét si|xờ|e sờ|ê sờ|sì|ét sì|ích xì|ết",
    "t": "tê|tờ|ti",
    "u": "diu|du|iu|giu",
    "ư": "ư",
    "v": "vê|vờ|vi|vây",
    "x": "ích|ích xì|xờ|ếch|ích xờ|ét|ếch xì|ích sì|éc",
    "w": "vê kép|vê đúp|đắp liu|đáp liu|đúp liu|đắp bờ liu|đáp bờ liu|đáp lờ diu|"
    "đa bờ liu|đáp bồ liu|đúp lờ vê|vê kê|oát|đắp lờ diu|đấp liu|đúp bờ liu|đáp bơ liu",
    "y": "i|i dài|y dài|i cờ rét|y cờ rét|i gờ rét|i gờ rếch|oai|quai|i cà rét|y gờ rét|i rét",
    "z": "dét|giét|zét|di|dét tờ|zi|dờ|gi ét|giê|dê",
}
_TOKEN = re.compile(r"[(|)]|\{[^{}]+\}|\[[^\[\]]+\]|[^\s(|){}\[\]]+")


def _letters(word: str) -> str:
    """Every letter by one of its names, or as it is: "pê đê ép", "p d f", "pdf"."""
    names = []
    for c in unicodedata.normalize("NFC", word).lower():
        if c.isspace():
            continue
        spoken = [canonical(name) for name in _LETTERS.get(c, "").split("|") if name]
        names.append("(?:" + "|".join([*sorted(spoken, key=len, reverse=True), re.escape(c) + " ?"]) + ")")
    return "".join(names)


def _foreign(name: str) -> str:
    """The name itself, or as many syllables as a Vietnamese spelling of it can have."""
    plain = canonical(name).strip()
    syllables = len(re.findall(r"[aeiouyà-ỹ]+", plain)) + 2
    return rf"(?:{re.escape(plain)} |(?:[^\W\d_]+ ){{1,{syllables}}})"


@lru_cache(maxsize=1 << 14)
def readings(accept: str) -> re.Pattern[str]:
    """The regular expression for ``canonical`` text that the accepted readings stand for."""
    out, words = [], []

    def flush() -> None:  # words are made canonical together: "mươi bốn" is one unit
        if words:
            out.append(re.escape(canonical(" ".join(words))).replace(r"\ ", " "))
            words.clear()

    for token in _TOKEN.findall(accept):
        if token[0] in "(|){[":
            flush()
            out.append(
                {"(": "(?:", "|": "|", ")": ")"}.get(token) or (_letters if token[0] == "{" else _foreign)(token[1:-1])
            )
        else:
            words.append(token)
    flush()
    return re.compile("".join(out))


def accepts(accept: str, output: str) -> bool:
    return bool(readings(accept).fullmatch(canonical(output)))


def preferred(accept: str) -> str:
    """The first of the accepted readings, in words."""
    text = re.sub(
        r"\{([^{}]+)\}",
        lambda m: " ".join(
            _LETTERS.get(c, c).split("|")[0] if c not in "aiueoơôêưă" else c for c in m[1].lower() if not c.isspace()
        ),
        accept,
    )
    text = re.sub(r"\[([^\[\]]+)\]", r"\1", text)
    while "(" in text:
        text = re.sub(r"\(([^()|]*)(?:\|[^()]*)?\)", r"\1", text)
    return " ".join(text.split())
