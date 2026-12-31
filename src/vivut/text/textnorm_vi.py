"""Vietnamese text frontend: sea-g2p phonemes -> compact, tone-aware token ids.

The v0.3 English vocabulary has no symbol for four of the six Vietnamese tones
(huyền, hỏi, ngã, nặng) nor for "đ", and unknown symbols are skipped silently, so
"ma mà mả mã mạ" would all reach the model as the same sequence. This module adds
the missing tokens in the *unused* rows of the 179-row embedding table, so the
architecture, the checkpoint shapes and the ONNX graph stay unchanged.

A syllable becomes at most five tokens, always in this order:

    [onset] [w glide] <tone> nucleus [-coda]        "toàn" -> t̪ w <huyen> aː -n

* The tone comes *before* the nucleus. The encoder looks only a few tokens ahead
  when streaming, so the whole rime must find its tone in the past.
* Every syllable has an explicit tone, "ngang" included.
* Checked syllables (-p -t -c -k) get their own sắc/nặng tokens: their contours are
  short and differ from the open-syllable ones.
* Codas are separate tokens: final stops are unreleased, unlike the onsets.

English words inside Vietnamese text use the Kokoro-style symbols the English
checkpoint already knows.
"""
from __future__ import annotations

import re
import unicodedata
from functools import lru_cache
from itertools import accumulate

from .textnorm_vi_rules import expand, is_english_text, repair, without_markdown

BOS_EOS_ID = 0

# token -> (id, symbol of the English vocabulary to copy the embedding from when
# warm-starting). All ids are unused by the v0.3 vocabulary; 0 is BOS/EOS, 178 is PAD.
_NEW_TOKENS: dict[str, tuple[int, str]] = {
    "<ngang>": (7, "ˈ"),
    "<huyen>": (8, "ˌ"),
    "<sac>": (26, "ˈ"),
    "<hoi>": (27, "ˌ"),
    "<nga>": (28, "ˈ"),
    "<nang>": (29, "ˌ"),
    "<sac_nhap>": (30, "ˈ"),
    "<nang_nhap>": (32, "ˌ"),
    "ɗ": (34, "d"),
    "t̪": (37, "t"),
    "aː": (38, "ɑ"),
    "əː": (40, "ɜ"),
    "ĕ": (49, "ɛ"),  # vowel of -anh / -ach
    "iə": (73, "i"),
    "iɛ": (74, "i"),
    "uə": (79, "u"),
    "yə": (84, "ʊ"),
    "-p": (88, "p"),
    "-t": (89, "t"),
    "-c": (91, "k"),
    "-k": (93, "k"),
    "-m": (94, "m"),
    "-n": (95, "n"),
    "-ŋ": (96, "ŋ"),
    "-ɲ": (97, "n"),
    "-w": (98, "w"),
    "-j": (100, "j"),
}
# Symbols that exist in the vocabulary but that English never trained.
_UNTRAINED_BASE: dict[str, str] = {
    "a": "æ", "e": "ɛ", "o": "ɔ", "y": "ʊ", "x": "h", "ɣ": "ɡ", "ɲ": "n", "c": "k",
}

VI_TOKEN_IDS: dict[str, int] = {tok: i for tok, (i, _) in _NEW_TOKENS.items()}
TONE_TOKENS: tuple[str, ...] = tuple(t for t in _NEW_TOKENS if t.startswith("<"))
TONE_IDS: frozenset[int] = frozenset(VI_TOKEN_IDS[t] for t in TONE_TOKENS)

_TONE_OF_MARK = {
    "": "<ngang>", "1": "<ngang>", "2": "<huyen>", "ɜ": "<sac>",
    "4": "<hoi>", "5": "<nga>", "6": "<nang>",
}
_CHECKED = {"<sac>": "<sac_nhap>", "<nang>": "<nang_nhap>"}
_STOP_CODAS = ("p", "t̪", "c", "k")
_PUNCT = ";:,.!?—…"

_SYLLABLE = re.compile(
    r"(?P<onset>tʃ|t̪|[bɗzɣxhklmnŋɲpfɹstv])?(?P<glide>w)?[ˈˌ]?"
    r"(?P<nucleus>iə|iɛ|uə|yə|aː|əː|əɪ|e-|[aəɛeioɔuy])"
    r"(?P<tone>[ɜ12456])?"
    r"(?P<coda>t̪|[pckmnŋɲwj])?"
)
# In the readings of _LOANS: "bɹˈe1n", an onset that Vietnamese does not have before a Vietnamese rime. The tone is always written, 3 is sắc.
_LOAN_SYLLABLE = re.compile(r"(dʒ|st̪|[bdfkpstvzɡɣɹlmnhʃʒ]{1,3}[ɹlwj]?)([ˈˌ][^ˈˌ]*[123456][^ˈˌ]*)")
_TONE_MARKS = "\u0300\u0301\u0303\u0309\u0323"  # huyền sắc ngã hỏi nặng
_VIETNAMESE = re.compile("[À-ỹ]")
_MARKED_WORD = re.compile(r"[^\W\d_]*[^\x00-\x7f\W\d_][^\W\d_]*")  # a word with a non-ASCII letter
_WORD = re.compile(rf"^(?P<lead>[{re.escape(_PUNCT)}]*)(?P<body>.*?)(?P<tail>[{re.escape(_PUNCT)}]*)$")

# espeak-style symbols -> the Kokoro symbols of the English checkpoint (order matters).
_FOREIGN_MAP = (
    ("tʃ", "ʧ"), ("dʒ", "ʤ"), ("eɪ", "A"), ("aɪ", "I"), ("oʊ", "O"), ("aʊ", "W"), ("ɔɪ", "Y"),
    ("əɪ", "A"), ("oːɹ", "ɔɹ"), ("ɜːɹ", "ɜɹ"), ("ɜː", "ɜɹ"), ("ɚ", "əɹ"), ("ɾ", "T"), ("əl", "ᵊl"),
    ("t̪", "t"), ("e-", "ɛ"), ("ʔ", "t"), ("ʐ", "ʒ"), ("ː", ""), ("r", "ɹ"), ("g", "ɡ"),
)


def is_vietnamese_voice(voice: str) -> bool:
    """Vietnamese voices are named ``vf_*`` (female) and ``vm_*`` (male)."""
    return voice.startswith(("vf_", "vm_"))


def build_vi_vocab(base_vocab: dict[str, int]) -> dict[str, int]:
    """The English vocabulary plus the Vietnamese tokens, checked for id clashes."""
    taken = {int(i): tok for tok, i in base_vocab.items() if tok not in VI_TOKEN_IDS}
    for tok, i in VI_TOKEN_IDS.items():
        if i in taken:
            raise ValueError(f"Token id {i} of {tok!r} is already used by {taken[i]!r}.")
    return {**{t: int(i) for t, i in base_vocab.items()}, **VI_TOKEN_IDS}


def embedding_warm_start(base_vocab: dict[str, int]) -> dict[int, int]:
    """``{row to initialise: English row to copy}`` for the 179-row embedding table."""
    pairs = {i: base_vocab[src] for i, src in _NEW_TOKENS.values()}
    pairs.update({base_vocab[t]: base_vocab[src] for t, src in _UNTRAINED_BASE.items()})
    return pairs


@lru_cache(maxsize=1)
def _pipeline():
    try:
        from sea_g2p import SEAPipeline  # type: ignore
    except Exception as e:  # pragma: no cover
        raise RuntimeError(
            "Vietnamese text needs sea-g2p. Install with `pip install vivut[vi]`."
        ) from e
    return SEAPipeline(lang="vi")


def _final_mark(text: str) -> str:
    m = re.search(r"([.!?…]+)[\s\"'”’»)\]]*$", text)
    return next((mark for mark in "?!" if m and mark in m[1]), "")


# After the rules most sentences hold only Vietnamese words. For these the normalizer of sea-g2p has nothing to do but small letters
# and marks, and it takes longer than everything else together. A single plain letter is not such a word: it is read by its name.
_VOWELS = "aàáảãạăằắẳẵặâầấẩẫậeèéẻẽẹêềếểễệiìíỉĩịoòóỏõọôồốổỗộơờớởỡợuùúủũụưừứửữựyỳýỷỹỵ"
_PLAIN_WORD = rf"(?![a-z](?![a-zà-ỹđ]))(?:ngh?|gh|gi|nh|kh|ph|th|tr|ch|qu|[bcdđghklmnprstvx])?[{_VOWELS}]{{1,3}}(?:ng|nh|ch|[cmnpt])?"
_PLAIN = re.compile(rf"{_PLAIN_WORD}(?:[,:;]? {_PLAIN_WORD})*[.!?]?")
_TWO_CAPITALS = re.compile(r"[^\W\d_a-zà-ỹđ]{2}")


def _plain(text: str) -> str | None:
    """What sea-g2p's normalizer makes of plain words; None if it may have more to do."""
    low = text.lower()
    if not _PLAIN.fullmatch(low) or _TWO_CAPITALS.search(text):
        return None
    low = low.replace(":", ",").replace(";", ",")
    if low[-1] in "!?" and low.count(" ") < 4:
        return low[:-1] + "."
    return low if low[-1] in ".!?" else low + "."


def normalize_vi(text: str) -> str:
    """Spell out numbers, dates, units and abbreviations."""
    mark = _final_mark(text)
    text = expand(unicodedata.normalize("NFC", text))
    if not text:
        return ""
    # Without a Vietnamese letter sea-g2p takes a text for English ("iPhone 15 Pro") and reads single letters so. But in a short
    # English sentence ("Is it 12:39 AM?") it would read the numbers in Vietnamese. A few words in front decide the language.
    vietnamese = bool(_VIETNAMESE.search(text))
    lead = "" if vietnamese else "this is the house, " if is_english_text(text) else "đấy "
    norm = _plain(text) if vietnamese else None
    if norm is None:
        norm = _pipeline().normalizer.normalize(lead + text, punc_norm=True)
    if lead:
        norm = norm.removeprefix(lead.rstrip(" ,")).lstrip(" .,!?")
    norm = _MARKED_WORD.sub(lambda m: _repair_tone_mark(m[0]), repair(text, norm))
    # sea-g2p ends every text of less than five words with a full stop. But "Thật không?" is a
    # question: with its mark the model ends about one semitone higher.
    return norm[:-1] + mark if mark and norm.endswith(".") else norm


def read_text(text: str) -> str:
    """What is said for a whole text, line by line and without its Markdown."""
    return "\n".join(filter(None, map(normalize_vi, without_markdown(text).splitlines())))


# A syllable that ends in -c, -ch, -p or -t needs a mark. Forgotten, it is most often the acute accent ("nươc"), but in these the dot.
_DOTTED = set(
    "môt đươc viêt viêc thưc vât lâp cuôc hơp lưc măt hoăc tâp đăc vưc nghiêp thuât đôc đăt nhiêt nhâp măc luât hiêp trưc cưc găp phât buôc lươc vươt tuyêt liêt diêt bâc "
    "ngươc lươt bôt đơt chăt kiêt dươc điêp duyêt hôp ngâp vơt ruôt thât trươt trât nôp nhươc ngoăc luôc rươt đôt tôc nguyêt lêch tiêc chôp lăp ngot".split()
)


@lru_cache(maxsize=1 << 14)
def _repair_tone_mark(word: str) -> str:
    """Correct what is often typed wrongly: "qúy", "đựơc", "hòan", "cuả" (the tone mark on another vowel), "đuợc", "đưọc", "môt".

    sea-g2p would split such a word into two syllables. Words it can read stay as they are.
    """
    def readable(w: str) -> bool:
        return bool(_SYLLABLE.fullmatch(_pipeline().g2p.convert(w, prefer_vi=True)))

    letters = unicodedata.normalize("NFD", word)
    marks = [c for c in letters if c in _TONE_MARKS]
    typed = unicodedata.normalize("NFC", "".join(c for c in letters if c not in _TONE_MARKS))
    bare = re.sub(r"(?<!q)uơ(?=[cimnptu])|ưo", "ươ", typed)
    # In "qu" and "gi" before a vowel, the second letter is not a vowel itself: "qúa" and "gía" cannot be right.
    first = 2 if re.match("(?:qu|gi)[aăâeêoôơuưy]", bare) else 0
    if not marks and re.search("(?:ch|[cpt])$", bare):
        marks = ["\u0323" if bare in _DOTTED else "\u0301"]
    elif len(marks) > 1 or bare == typed and (not marks or readable(word) and not (first and word[1] in "íìỉĩịúùủũụ")):
        return word
    for i, letter in enumerate(bare):
        moved = unicodedata.normalize("NFC", bare[: i + 1] + "".join(marks) + bare[i + 1 :])
        if i >= first and letter in "aăâeêioôơuưy" and readable(moved):
            return moved
    return word


def _bare(word: str) -> str:
    return word.strip(_PUNCT)


# Vietnamese words that sea-g2p reads wrongly: as English, without a vowel ("qui"), or with another
# tone. Found by reading all 17,448 syllables that the spelling allows; the others are right.
_READINGS = {
    "qui": "kwˈi", "quin": "kwˈin", "quinh": "kwˈiɲ", "veo": "vˈɛw", "toe": "t̪wˈɛ", "vin": "vˈin",
    "vim": "vˈim", "pan": "pˈaːn", "eng": "ˈɛŋ", "giuộc": "zˈuə6k",
}


# LOANS BEGIN
# English words of the office that listeners did not understand, or took for another word, in the sounds that Vietnamese people give them: "áp", "béc en", "béc ấp".
# Each is here because it was understood better in new sentences, by all four voices together; "feedback", "Jira", "team building" and
# "part-time" were tried in vain. An onset such as "bl" stands before the rime.
_LOANS = {
    "app": "ˈaːɜp", "backend": "bˈɛɜc ˈɛn", "backup": "bˈɛɜc ˈəɜp", "block": "blˈɔ3k", "bug": "bˈəɜc",
    "deadline": "ɗˈɛɜt̪ lˈaːj", "delay": "ɗˈi lˈəɪ", "deploy": "ɗˈi plˈɔ1j", "domain": "ɗˈo mˈɛn", "font": "fˈoŋ",
    "hoodie": "hˈuɜt̪ ɗˈi", "mic": "mˈiɜc", "setup": "sˈɛɜt̪ ˈəɜp", "tour": "t̪ˈuə",
}
# The letters of "API", "KPI", "FBI" by their English names, but in Vietnamese sounds: "ây pi ai".
_LETTERS_IN_ENGLISH = {
    "a": "ˈəɪ", "b": "bˈi", "c": "sˈi", "d": "ɗˈi", "e": "ˈi", "f": "ˈɛɜp", "g": "dʒˈi1", "h": "hˈaːɜt̪", "i": "ˈaːj",
    "j": "zˈəɪ", "k": "kˈəɪ", "l": "ˈɛw", "m": "ˈɛm", "n": "ˈɛn", "o": "ˈo", "p": "pˈi", "q": "kˈiw", "r": "ˈaː",
    "s": "ˈɛɜt̪", "t": "t̪ˈi", "u": "ˈiw", "v": "vˈi", "w": "ɗˈaːɜp lˈiw", "x": "ˈiɜc", "y": "kwˈaːj", "z": "zˈi", "two": "t̪ˈu",
}
# LOANS END


def _loan(word: str) -> str:
    """The sounds of an English word that Vietnamese people use every day, also with the "s" of the plural; else ""."""
    return _LOANS.get(word) or word[-1:] == "s" and _LOANS.get(word[:-1]) or ""


@lru_cache(maxsize=4096)
def _vietnamese_reading(word: str) -> str:
    """Phonemes of a word without diacritics if it can be a Vietnamese syllable, else ""."""
    ipa = _pipeline().g2p.convert(word, prefer_vi=True)
    return ipa if word.isascii() and word.isalpha() and _SYLLABLE.fullmatch(ipa) else ""


def _is_english(text: str) -> bool:
    """No diacritics, and most words cannot be Vietnamese: an English sentence or title."""
    words = [w for w in re.findall(r"[^\W\d_]+", text.lower()) if re.search(r"[aeiouy]|[^\x00-\x7f]", w)]
    return "".join(words).isascii() and 2 * sum(bool(_vietnamese_reading(w)) for w in words) < len(words)


# Vietnamese words that join two foreign names, where other words between them are English:
# "ChatGPT do OpenAI làm ra", "từ Windows sang Linux", but "made in China".
_LINKS = {"do", "sang"}
# The neighbours of the English "do": "just do it", "to do list".
_ENGLISH_DO = set("just not please should would could must you we they it this that what when where how why list".split())


def _by_word(words: list[str], phones: list[str]) -> list[str] | None:
    """The phonemes of every word. sea-g2p splits a name that it does not know: "qwen" -> "kjˈuː wˈɛn"."""
    if len(words) == len(phones):
        return phones
    counts = [len(_pipeline().g2p.convert(re.sub("</?en>", "", w), prefer_vi=True).split()) for w in words]
    if sum(counts) != len(phones):
        return None
    ends = list(accumulate(counts))
    return [" ".join(phones[end - n : end]) for n, end in zip(counts, ends)]


def _with_loans(norm: str, ipa: str) -> str:
    """Everyday English words ("team", "deadline") and spelled letters ("<en>a p i</en>") in Vietnamese sounds, unless the sentence is English."""
    words = norm.split()
    phones = _by_word(words, ipa.split())
    if phones is None or is_english_text(norm):
        return ipa
    tagged = 0  # words that are left in "<en>...</en>"
    letters = False
    for i, word in enumerate(words):
        bare = _bare(re.sub("</?en>", "", word)).lower()
        if "<en>" in word:
            end = next((k for k, w in enumerate(words[i:], 1) if "</en>" in w), len(words) - i)
            tagged, letters = end, all([_bare(re.sub("</?en>", "", w)).lower() in _LETTERS_IN_ENGLISH for w in words[i : i + end]])
        reading = _loan(bare) if not tagged else _LETTERS_IN_ENGLISH[bare] if letters else ""
        if bare == "code" and i and words[i - 1] == "r</en>":  # "QR code"
            reading = "kˈoɜt̪"
        tagged = max(0, tagged - 1)
        if reading:
            phones[i] = phones[i].replace(_bare(phones[i]), reading)
    return " ".join(phones)


def _prefer_vietnamese(norm: str, ipa: str) -> str:
    """Undo English readings of Vietnamese words ("do", "bay", "sang") next to a foreign word.

    A word keeps its English reading only between two English words ("made in China") or
    when nothing in the text is Vietnamese.
    """
    words = norm.split()
    phones = _by_word(words, ipa.split())
    if phones is None:
        return ipa
    bare = [_bare(w) for w in words]
    for i, word in enumerate(bare):
        if reading := _READINGS.get(word):
            phones[i] = phones[i].replace(_bare(phones[i]), reading)
    ipa = " ".join(phones)
    foreign, inside = [], False
    for word, phone in zip(words, phones):
        inside = inside or "<en>" in word
        foreign.append(inside or not _SYLLABLE.fullmatch(_bare(phone)))
        inside = inside and "</en>" not in word
    if all(foreign) and (_LINKS.isdisjoint(bare) or _is_english(norm)):
        return ipa
    readings = [_vietnamese_reading(b) if f and "en>" not in w else "" for w, b, f in zip(words, bare, foreign)]
    for i, word in enumerate(bare):
        around = slice(max(0, i - 1), i + 2)
        if word == "do" and not _ENGLISH_DO.isdisjoint(bare[around]) and bare[i + 1 : i + 3] != ["you", "tube"]:
            readings[around] = [""] * len(readings[around])
    english = [False, *(f and not r for f, r in zip(foreign, readings)), False]
    for i, reading in enumerate(readings):
        between_english = english[i] and english[i + 2] and bare[i] not in _LINKS
        i_phone = bare[i] == "i" and english[i + 2]
        if reading and not between_english and not i_phone:
            phones[i] = phones[i].replace(_bare(phones[i]), reading)
    return " ".join(phones)


def phonemize_vi(text: str, normalized: bool = False) -> str:
    """Phonemes of Vietnamese (or mixed) text; ``normalized`` when it comes from ``normalize_vi`` already."""
    norm = text if normalized else normalize_vi(text)
    if not norm:
        return ""
    # prefer_vi: one-word replies such as "An!" or "Bay." are Vietnamese here, not English.
    ipa = _with_loans(norm, _prefer_vietnamese(norm, _pipeline().g2p.convert(norm, prefer_vi=True)))
    return ipa.replace("sˈaː pˈaː2", "sˈaː pˈaː") if "sa pa" in norm else ipa


def _syllable_tokens(m: re.Match) -> list[str]:
    nucleus, coda = m["nucleus"], m["coda"]
    if nucleus == "əɪ":  # "ây" is â + y, like "âu" is â + u
        nucleus, coda = "ə", coda or "j"
    tone = _TONE_OF_MARK[m["tone"] or ""]
    if coda in _STOP_CODAS:
        tone = _CHECKED.get(tone, tone)
    out = [{"tʃ": "ʧ"}.get(m["onset"], m["onset"])] if m["onset"] else []
    if m["glide"]:
        out.append("w")
    out += [tone, "ĕ" if nucleus == "e-" else nucleus]
    if coda:
        out.append("-t" if coda == "t̪" else f"-{coda}")
    return out


# Sounds of foreign words that the voices cannot say, and what they say instead. "th" and the English "t" share a token, and nearly all
# that the voices have heard of it is "th" (33,144 times, and 412 times in foreign words): "team" was understood as "thêm", "tour" as "thua".
# So before a vowel it is the Vietnamese "t". The first vowel of "report" they had heard 52 times, the one of "invoice" 4 times.
# Other changes (d, tr, t after s, the vowels of "bug", "work", "book", "cloud") made nothing clearer.
_T_BEFORE_VOWEL = re.compile("(?<!s)t(?=[ˈˌ]?[iɪɛæɑɔʌəɜuʊOAIWYᵻɐao])")
_SAID_AS = {"ţ": ["t̪"], "ᵻ": ["i"], "Y": ["ɔ", "-j"]}


def _foreign_tokens(word: str) -> list[str]:
    for src, dst in _FOREIGN_MAP:
        word = word.replace(src, dst)
    word = _T_BEFORE_VOWEL.sub("ţ", word)
    return [t for c in word if c != "-" for t in ([_TONE_OF_MARK[c]] if c in "12456" else _SAID_AS.get(c, [c]))]


def _word_tokens(body: str) -> list[str]:
    # sea-g2p quirks: "hoạ" -> hˈoaː6 (but "hoá" -> hwˈaːɜ), "qui" -> kwj.
    body = re.sub(r"([ˈˌ])o(?=aː|ɛ)", r"w\1", body)
    body = re.sub(r"^kwj", "kwˈi", body)
    body = re.sub(r"uo(?=[ɜ2456]?[ck]$)", "uə", body)  # "giuộc" -> zˈuo6k
    m = _SYLLABLE.fullmatch(body)
    if m:
        return _syllable_tokens(m)
    m = _LOAN_SYLLABLE.fullmatch(body)
    rime = _SYLLABLE.fullmatch(m[2].replace("3", "ɜ")) if m else None
    if rime:  # an English onset and a Vietnamese rime
        return _foreign_tokens(m[1]) + _syllable_tokens(rime)
    if any(c in body for c in "2456"):  # several glued syllables, at least one Vietnamese
        parts = re.findall(r"[^ˈˌ]*[ˈˌ][^ˈˌ]*", body)
        if len(parts) > 1 and "".join(parts) == body:
            matches = [_SYLLABLE.fullmatch(p) for p in parts]
            if all(matches):
                return [t for p in matches for t in _syllable_tokens(p)]
    return _foreign_tokens(body)


def tokenize_ipa(ipa: str) -> list[str]:
    """Split a sea-g2p phoneme string into the model's tokens (no BOS/EOS).

    Words are separated by a space token; punctuation replaces that space.
    """
    out: list[str] = []
    for word in ipa.split():
        m = _WORD.match(word)
        if out and out[-1] not in _PUNCT and m["body"]:
            out.append(" ")
        out += [*m["lead"], *_word_tokens(m["body"]), *m["tail"]]
    return out


def tokens_to_ids(tokens: list[str], vocab: dict[str, int]) -> tuple[list[int], list[str]]:
    """Ids with BOS/EOS, plus the tokens the vocabulary does not have."""
    ids = [vocab[t] for t in tokens if t in vocab]
    return [BOS_EOS_ID, *ids, BOS_EOS_ID], [t for t in tokens if t not in vocab]


def text_to_vi_ids(text: str, vocab: dict[str, int], normalized: bool = False) -> tuple[list[int], list[str]]:
    """Text -> (ids, unknown tokens). Callers decide whether unknown tokens are fatal."""
    if "<ngang>" not in vocab:
        raise ValueError(
            "This model has no Vietnamese tokens: its vocab.json comes from the English "
            "release. Use a Vietnamese model directory for vf_*/vm_* voices."
        )
    return tokens_to_ids(tokenize_ipa(phonemize_vi(text, normalized)), vocab)
