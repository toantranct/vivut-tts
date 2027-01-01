"""Make the text part of ViVút Pro for JavaScript: python js/tools/build_pro_text.py

    src/vivut/text/textnorm_en.py                       -> js/src/pro/english.js, translated by english_to_js.py
    bilingual_words.json, constants of bilingual.py     -> js/src/pro/text.bin
    the dictionary of sea-g2p for many English words    -> js/src/pro/text.bin, the words that JavaScript would misread
    the sentences of js/test/pro.json                   -> the same file, with the ids that Python gives now

js/src/pro/text.js is written by hand after the Python functions in PORTED. When one of these has changed, this program stops
until the change has been carried over (then: --accept). Run build_text.py first: Pro uses the words of the light edition, too.

The English words are those of words.txt.gz and words_pro.txt.gz. The second list has the words of the English and mixed sentences
that the voices have learned from, the whole words in the vocabulary of Qwen3.5, and all inflections and derivations of frequent words that the
dictionary knows ("neighbor's", "uncovers"). text.bin is packed as that of the light edition. Needs Python 3.11, sea-g2p and Node.
"""
from __future__ import annotations

import argparse
import ast
import gzip
import hashlib
import inspect
import json
import subprocess
import tempfile
import unicodedata
from itertools import product
from pathlib import Path

import build_text
import english_to_js
from build_text import ROOT, TOOLS, Ids

from vivut.text import bilingual, textnorm_en, textnorm_vi

PRO, SENTENCES = ROOT / "js/src/pro", ROOT / "js/test/pro.json"
LIGHT, DATA, RULES = ROOT / "js/src/text.bin", PRO / "text.bin", PRO / "english.js"
WORDS, DIGESTS = TOOLS / "words_pro.txt.gz", TOOLS / "ported_pro.json"
PORTED = {
    "text.js": (bilingual, """_WORD _LETTERS _CLAUSE_END _ABBREVIATION _WRITTEN _scores _paths are_english _english_sounds _vietnamese_sounds phonemize_words
        english_clauses normalize_mixed split_mixed _AROUND _PLAIN_WORD _SENTENCE_END _VOWEL _is_plain _settled certain_mixed"""),
    "signs.js": (textnorm_en, "MAX_RUN _clean"),
}
VIETNAMESE, ENGLISH, NO_SYLLABLE = 1, 2, 4  # bits of the kind of a word; the last: JavaScript is wrong about whether it can be a Vietnamese syllable
Entry = tuple[Ids | None, Ids | None, bool]


def digests() -> dict[str, str]:
    """What the Python functions do now, whatever their comments say."""
    out = {}
    for place, (module, names) in PORTED.items():
        functions = {n.name: n for n in ast.parse(inspect.getsource(module)).body if isinstance(n, ast.FunctionDef)}
        for name in names.split():
            if node := functions.get(name):
                node.body = node.body[bool(ast.get_docstring(node)) :]
                text = ast.unparse(node)
            else:
                text = repr(getattr(module, name, None))
            out[f"{place}: {module.__name__.rpartition('.')[2]}.{name}"] = hashlib.sha256(text.encode()).hexdigest()[:12]
    return out


class Reader:
    """How Python reads a word in this edition."""

    def __init__(self, vocab: dict[str, int]):
        self.vocab = vocab

    def ids(self, sounds: str) -> Ids:
        return [self.vocab[t] for t in textnorm_vi.tokenize_ipa(sounds) if t in self.vocab]

    def __call__(self, word: str) -> tuple[Ids, Ids, bool]:
        """Its Vietnamese and its English sounds, and whether it can be a Vietnamese syllable."""
        vi, en = bilingual._vietnamese_sounds(word, word), bilingual._english_sounds([word])[0]
        return self.ids(vi), self.ids(en), word.isascii() and word.isalpha() and bool(textnorm_vi._vietnamese_reading(word) or word in textnorm_vi._READINGS)


def table(entries: dict[str, Entry]) -> dict[str, bytes]:
    """The words by alphabet as in ``build_text.table``, whose kinds get one bit more."""
    sections = build_text.table({w: (vi, en) for w, (vi, en, _) in entries.items()})
    kinds = bytes(kind | NO_SYLLABLE * entries[w][2] for w, kind in zip(sorted(entries), sections["kinds"]))
    return {**sections, "kinds": kinds}


def exceptions(words: list[str], read: Reader, data: bytes) -> dict[str, Entry]:
    """The words that JavaScript reads otherwise than Python. It is asked itself, so there is only one version of its rules."""
    with tempfile.TemporaryDirectory() as folder:
        own, asked, answer = (Path(folder, name) for name in ("text.bin", "words.json", "readings.json"))
        own.write_bytes(data)
        asked.write_text(json.dumps(words), encoding="utf-8")
        subprocess.run(["node", str(TOOLS / "read_pro_words.mjs"), str(LIGHT), str(own), str(asked), str(answer)], check=True)
        readings = json.loads(answer.read_text(encoding="utf-8"))
    out = {}
    for word, (vi, en, syllable) in zip(words, readings):
        want_vi, want_en, can = read(word)
        matters = can or not word.isascii()  # nobody takes the others for Vietnamese
        entry = (want_vi if matters and want_vi != vi else None, want_en if want_en != en else None, can != syllable)
        if any(x is not None and x is not False for x in entry):
            out[word] = entry
    return out


def english_words() -> list[str]:
    """The words of both editions, and those that only our own table knows to be Vietnamese."""
    light = gzip.decompress((TOOLS / "words.txt.gz").read_bytes()).decode().split()
    return list(dict.fromkeys([*"abcdefghijklmnopqrstuvwxyz", *filter(str.isascii, textnorm_vi._READINGS), *light, *gzip.decompress(WORDS.read_bytes()).decode().split()]))


def answer(text: str, vocab: dict[str, int]) -> list:
    """What Python makes of a text: every sentence with its ids, and the words as they are spelled."""
    from vivut.engine.live_reader import _read
    from vivut.engine.reader import Alphabet

    out = []
    for sentence in bilingual.split_mixed(text):
        ids, _, words = _read(sentence, Alphabet(vocab, []))
        out.append([sentence, ids, " ".join(words)])
    return out


def sentences(vocab: dict[str, int]) -> None:
    """Python's answers to the sentences of the test."""
    cases = json.loads(SENTENCES.read_text(encoding="utf-8"))
    for texts in cases.values():
        texts[:] = [[text, answer(text, vocab)] for text, *_ in texts]

    def line(x: object) -> str:
        return json.dumps(x, ensure_ascii=False, separators=(",", ":"))

    body = ",\n".join(f"{line(kind)}: [\n" + ",\n".join(map(line, texts)) + "\n]" for kind, texts in cases.items())
    SENTENCES.write_text("{\n" + body + "\n}\n", encoding="utf-8", newline="\n")


def moved() -> str:
    """Syllables such as "họa" and "thủy", whose tone mark Python puts on the other vowel: "hoạ". The reader knows them so."""
    onsets = ["", *"b c ch d đ g gh gi h k kh l m n ng ngh nh p ph q qu r s t th tr v x".split()]
    words = [unicodedata.normalize("NFC", a + b[0] + mark + b[1]) for a, b, mark in product(onsets, ("oa", "oe", "uy"), "\u0300\u0301\u0303\u0309\u0323")]
    return " ".join(w for w in dict.fromkeys(words) if textnorm_vi._repair_tone_mark(w) not in (w, None))


def header() -> dict:
    counts = json.loads(bilingual.WORDS.read_text(encoding="utf-8"))
    return {"price": bilingual.CHANGE, "start": bilingual.START, "unseen": bilingual.UNSEEN, "counts": counts, "grammar": sorted(bilingual._GRAMMAR), "moved": moved()}


def main() -> None:
    parser = argparse.ArgumentParser(description="Make js/src/pro/english.js, js/src/pro/text.bin and js/test/pro.json.")
    parser.add_argument("--accept", action="store_true", help="the files written by hand follow the Python functions as they are now")
    args = parser.parse_args()
    now, before = digests(), json.loads(DIGESTS.read_text(encoding="utf-8")) if DIGESTS.exists() else {}
    if args.accept:
        DIGESTS.write_text(json.dumps(now, indent=1) + "\n", encoding="utf-8", newline="\n")
    elif changed := [name for name in {**before, **now} if before.get(name) != now.get(name)]:
        raise SystemExit("These have changed since they were carried over to js/src/pro:\n  " + "\n  ".join(changed)
                         + "\nCarry the changes over, then run this again with --accept.")
    RULES.write_text(english_to_js.module_text(textnorm_en), encoding="utf-8", newline="\n")
    vocab, words = json.loads(build_text.VOCAB.read_text(encoding="utf-8")), english_words()
    found = exceptions(words, Reader(vocab), build_text.pack(header(), table({})))
    sections = table(found)
    data = build_text.gzipped(build_text.pack(header(), sections), sections)
    DATA.write_bytes(data)
    sentences(vocab)
    print(f"{len(words)} words, {len(found)} of them in text.bin, which has {len(data) / 1000:.0f} KB")


if __name__ == "__main__":
    main()
