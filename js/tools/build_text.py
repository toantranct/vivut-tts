"""Make the text part of the JavaScript package from the Python one: python js/tools/build_text.py

    src/vivut/text/textnorm_vi_rules.py                 -> js/src/text/rules.js, translated by python_to_js.py
    phrasing_vi.npz, vocab.json, sounds.npz             -> js/src/text.bin
    the dictionary of sea-g2p for the words.txt.gz      -> js/src/text.bin, the words that JavaScript would misread
    unmarked.txt, syllables that are often typed bare   -> js/src/text.bin, those that Python reads as if they had their marks
    the sentences of js/test/text.json                  -> the same file, with the ids that Python gives now

The other files of js/src/text are written by hand after the Python functions in PORTED. When one of these
has changed, this program stops until the change has been carried over (then: --accept).

text.bin, unpacked: the length of a header (uint32), the header in JSON, and the sections that it names.
words.txt.gz: names of products and people, words that are Vietnamese and English, then English words by how
common they are in the Vietnamese Wikipedia and in the vocabularies of GPT-2 and CLIP. sounds.npz comes from
train_sounds.py. Needs Python 3.11, sea-g2p and Node.
"""
from __future__ import annotations

import argparse
import ast
import gzip
import hashlib
import importlib.util
import inspect
import json
import random
import struct
import subprocess
import sys
import tempfile
import unicodedata
import zlib
from pathlib import Path

import numpy as np
import sea_g2p

TOOLS = Path(__file__).resolve().parent
ROOT = TOOLS.parents[1]
sys.path[:0] = [str(ROOT / "src"), str(TOOLS)]

import python_to_js  # noqa: E402

from vivut.text import phrasing, split, textnorm_vi, textnorm_vi_rules  # noqa: E402

VOCAB = ROOT / "src/vivut/assets/vocab.json"
RULES, DATA, SENTENCES = ROOT / "js/src/text/rules.js", ROOT / "js/src/text.bin", ROOT / "js/test/text.json"
DIGESTS = TOOLS / "ported.json"
# Python functions and constants that a file of js/src/text follows by hand.
PORTED = {
    "text.js": (split, """MAX_TOKENS CONTEXT_TOKENS LOOKAHEAD_TOKENS MAX_CHARS SENTENCE_PAUSE PARAGRAPH_PAUSE
        _SENTENCE_END _ENDLESS _MARKUP BLOCK _PROGRAM without_markup _blocks _pieces _normalize _vi_sentences _cut_long split_vi_text"""),
    "html.js": (split, "HTML_NAMES HTML LINK"),
    "text.js and words.js": (textnorm_vi, """_VIETNAMESE _final_mark normalize_vi read_text _repair_tone_mark _vietnamese_reading _is_english _by_word
        _PLAIN_WORD _plain _prefer_vietnamese _loan _with_loans phonemize_vi _word_tokens _syllable_tokens _T_BEFORE_VOWEL _foreign_tokens tokenize_ipa"""),
    "pauses.js": (phrasing, """BEFORE AFTER FAR SHORTEST STRENGTHS HASHES SURELY_NOT _MARKS _TONES _DIGITS
        LIGHT_COMMA READ_ON SHORT BREATH spelling pair_bits belong_together find_pauses add_pauses _numerals light_commas"""),
    "python.js": (textnorm_vi_rules, "_compiled _apply"),
}

BLOCK = 128  # words, the same as in js/src/text/words.js
QR_CODE = "kˈoɜt̪"  # how "code" sounds there, see _with_loans

Ids = list[int]
Entry = tuple[Ids | None, Ids | None]  # the Vietnamese and the English reading; an empty one follows the rules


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
                value = getattr(module, name, None)
                text = repr(sorted(value) if isinstance(value, frozenset) else value)
            out[f"{place}: {module.__name__.rpartition('.')[2]}.{name}"] = hashlib.sha256(text.encode()).hexdigest()[:12]
    return out


def sea_dictionary() -> tuple[dict[str, str], dict[str, tuple[str, str]]]:
    """The two tables of sea-g2p: {word: phonemes}, English ones begin with <en>; {word: (Vietnamese, English)}."""
    data = Path(sea_g2p.__file__).with_name("sea_g2p.bin").read_bytes()
    magic, version, strings, words, both, at_strings, at_words, at_both = struct.unpack("<4s7I", data[:32])
    if (magic, version) != (b"SEAP", 2):
        raise SystemExit(f"This version of sea-g2p has a dictionary of another kind: {magic!r}, {version}")
    offsets = np.frombuffer(data, np.uint32, strings, at_strings)

    def string(i: int) -> str:
        start = 48 + int(offsets[i])
        return data[start : data.index(b"\0", start)].decode()

    pairs = np.frombuffer(data, np.uint32, 2 * words, at_words).reshape(-1, 2)
    triples = np.frombuffer(data, np.uint32, 3 * both, at_both).reshape(-1, 3)
    return {string(w): string(p) for w, p in pairs}, {string(w): (string(v), string(e)) for w, v, e in triples}


class Reader:
    """How Python reads a word."""

    def __init__(self, vocab: dict[str, int]):
        self.vocab = vocab
        self.words, self.both = sea_dictionary()

    def ids(self, phonemes: str) -> Ids:
        tokens = textnorm_vi.tokenize_ipa(phonemes.replace("<en>", "").strip())
        return [self.vocab[t] for t in tokens if t in self.vocab]

    def letter_names(self) -> dict[str, Ids]:
        """The names of the consonants in English. Which "t" become Vietnamese ones is seen when a word is put together."""
        names = {c: self.both[c][1] if c in self.both else self.words[c] for c in "bcdfghjklmnpqrstvwxz"}
        tokens = {c: textnorm_vi._foreign_tokens(p.replace("<en>", "").strip()) for c, p in names.items()}
        return {c: [self.vocab["t" if t == "t̪" else t] for t in name] for c, name in tokens.items()}

    def __call__(self, word: str) -> Entry:
        if word in textnorm_vi._READINGS:
            return self.ids(textnorm_vi._READINGS[word]), None
        if word in self.both:
            vi, en = self.both[word]
            return self.ids(vi), self.ids(en)
        found = self.words.get(word)
        if found is None:  # a name, which sea-g2p puts together from parts
            return None, self.ids(textnorm_vi._pipeline().g2p.convert(word, prefer_vi=True))
        return (None, self.ids(found)) if found.startswith("<en>") else (self.ids(found), None)


def rows(matrix: np.ndarray, most: int = 31) -> bytes:
    """Numbers as whole ones up to ``most``: before every row its scale. With 31 instead of 127 the network takes 20 KB less
    after gzip, and reads 0.9% fewer of the words right that it has never seen (79.4%)."""
    out = bytearray()
    for row in np.atleast_2d(matrix).astype(np.float32):
        scale = max(float(np.abs(row).max()), 1e-8) / most
        out += struct.pack("<f", scale) + np.clip(np.round(row / scale), -most, most).astype(np.int8).tobytes()
    return bytes(out)


def network(path: Path, vocab: dict[str, int]) -> tuple[dict, bytes]:
    """The weights of train_sounds.py in the order in which sounds.js reads them."""
    with np.load(path) as f:
        w = {k: f[k] for k in f.files}
    letters, sounds = (w[k].tobytes().decode().split("\n") for k in ("letters", "sounds"))
    hidden, layers = w["g.weight_hh_l0"].shape[1], sum(k.startswith("g.weight_hh") for k in w) // 2
    out = rows(w["e.weight"][1:])  # the first letter only fills up short words
    for layer in range(layers):
        for side in ("", "_reverse"):
            a, b = w[f"g.bias_ih_l{layer}{side}"], w[f"g.bias_hh_l{layer}{side}"]
            out += rows(w[f"g.weight_ih_l{layer}{side}"]) + rows(w[f"g.weight_hh_l{layer}{side}"])
            out += rows(np.concatenate([a[: 2 * hidden] + b[: 2 * hidden], a[2 * hidden :], b[2 * hidden :]]), 127)
    out += rows(w["o.weight"]) + rows(w["o.bias"], 127)
    split = [[s[0], s[1:]] if s[0] in "ˈˌ" else [s] for s in sounds]
    ids = [[], *([vocab[t] for c in parts for t in textnorm_vi._SAID_AS.get(c, [c]) if t in vocab] for parts in split)]
    return {"letters": letters, "sounds": ids, "sizes": {"width": w["e.weight"].shape[1], "hidden": hidden, "layers": layers}}, out


def pauses(path: Path) -> tuple[dict, dict[str, bytes]]:
    """phrasing_vi.npz for pauses.js."""
    with np.load(path) as f:
        m = {k: f[k] for k in f.files}
    header = {
        "words": " ".join(m["words"].tobytes().decode().split()),
        "voices": m["voices"].tobytes().decode().split(),
        "limits": [[round(float(x), 6) for x in row] for row in m["limits"]],
        "defaults": [float(x) for x in m["default"]],
        "scale": [float(f"{x:.7g}") for x in m["scale"]],
        "sizes": [*m["mix"].shape, len(m["last"]), len(m["next"]), m["out"].shape[1]],
    }
    numbers = b"".join(m[k].astype("<f2").tobytes() for k in ("mix", "bias", "last", "next", "out", "out_bias"))
    return header, {"pauseVectors": m["vectors"].tobytes(), "pauseNumbers": numbers, "pausePairs": m["pairs"].tobytes()}


def rules() -> str:
    """rules.js. The practice sentences tell which test spares most rules, see python_to_js.best_shapes."""
    spec = importlib.util.spec_from_file_location("practical", ROOT / "data/vi/practical.py")
    practical = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(practical)
    texts = [practical.render(template, random.Random(1))[0] for template in practical.TEMPLATES]
    return python_to_js.module_text(textnorm_vi_rules, inspect.getsource(textnorm_vi_rules), texts)


def table(entries: dict[str, Entry]) -> dict[str, bytes]:
    """The words by alphabet, in blocks, so that JavaScript can find one without unpacking them all. The first character
    of a line says how many letters are those of the word before, that of a block how long the readings of its words are."""
    kinds, readings, last = bytearray(), bytearray(), ""
    blocks: list[list[str]] = []
    begins: list[int] = []
    for i, word in enumerate(sorted(entries)):
        if i % BLOCK == 0:
            blocks.append([word])
            begins.append(len(readings))
        else:
            most = min(len(word), len(last), 70)
            same = next((k for k in range(most) if word[k] != last[k]), most)
            blocks[-1].append(chr(48 + same) + word[same:])
        last = word
        kinds.append(sum(1 << i for i, ids in enumerate(entries[word]) if ids is not None))
        for ids in entries[word]:
            readings += b"" if ids is None else bytes(ids) + b"\0"
    sizes = np.diff([*begins, len(readings)])
    words = "\n\n".join(chr(48 + size) + "\n".join(block) for size, block in zip(sizes, blocks))
    return {"words": words.encode(), "kinds": bytes(kinds), "readings": bytes(readings)}


def pack(header: dict, sections: dict[str, bytes]) -> bytes:
    places, at = {}, 0
    for name, data in sections.items():
        places[name] = [at, len(data)]
        at += len(data)
    head = json.dumps({**header, "sections": places}, ensure_ascii=False, separators=(",", ":")).encode()
    return struct.pack("<I", len(head)) + head + b"".join(sections.values())


def gzipped(data: bytes, sections: dict[str, bytes]) -> bytes:
    """One gzip file, in which every section has codes of its own: letters repeat, weights do not. It saves 2 %."""
    start = len(data) - sum(map(len, sections.values()))
    parts, out = [data[:start], *sections.values()], [b"\x1f\x8b\x08\0\0\0\0\0\x02\xff"]
    for i, part in enumerate(parts, 1):
        tries = []
        for strategy in (zlib.Z_DEFAULT_STRATEGY, zlib.Z_HUFFMAN_ONLY):
            packer = zlib.compressobj(9, zlib.DEFLATED, -15, 8, strategy)
            tries.append(packer.compress(part) + packer.flush(zlib.Z_FINISH if i == len(parts) else zlib.Z_SYNC_FLUSH))
        out.append(min(tries, key=len))
    return b"".join(out) + struct.pack("<II", zlib.crc32(data), len(data))


def exceptions(words: list[str], read: Reader, data: bytes) -> dict[str, Entry]:
    """The words that JavaScript reads otherwise than Python, and those that it would take for a joined name ("button.me").
    It is asked itself, so there is only one version of its rules."""
    with tempfile.TemporaryDirectory() as folder:
        text, asked, answer = (Path(folder, name) for name in ("text.bin", "words.json", "readings.json"))
        text.write_bytes(data)
        asked.write_text(json.dumps(words), encoding="utf-8")
        subprocess.run(["node", str(TOOLS / "read_words.mjs"), str(text), str(asked), str(answer)], check=True)
        own = json.loads(answer.read_text(encoding="utf-8"))
    out: dict[str, Entry] = {}
    normalize = textnorm_vi._pipeline().normalizer.normalize
    for word, (vi, en, spelled, joined) in zip(words, own):
        want_vi, want_en = read(word)
        only = not (want_vi and want_en) and not spelled
        same = (want_vi, want_en) == (vi, en) or only and (want_vi or want_en) == (vi or en)  # but for the name of the language
        if same and not (joined and normalize(f"a.{word}.me nhé", punc_norm=True) == f"a chấm {word} chấm me nhé."):
            continue
        out[word] = (None if want_vi is None else [] if want_vi == vi else want_vi, None if want_en is None else [] if want_en == en else want_en)
    return out


def bare(word: str) -> str:
    """ "việc" as people type it who have no Vietnamese keyboard: "viec". """
    return "".join(c for c in unicodedata.normalize("NFD", word.replace("đ", "d")) if not unicodedata.combining(c))


def parts(text: str, voice: str = "", phrasing: float | None = None) -> list:
    """What Python makes of a text, as js/src/text/text.js gives it."""
    return [[p.pause, p.start, p.stop, p.ids] for p in split.split_vi_text(text, VOCAB, voice, phrasing)]


def sentences() -> None:
    """Python's answer to the sentences of the test, [text, parts] or, with the pauses of a voice, [text, parts, voice]."""
    cases = json.loads(SENTENCES.read_text(encoding="utf-8"))
    for texts in cases.values():
        texts[:] = [[text, parts(text, *voice), *voice] for text, _, *voice in texts]

    def line(x: object) -> str:
        return json.dumps(x, ensure_ascii=False, separators=(",", ":"))

    body = ",\n".join(f"{line(kind)}: [\n" + ",\n".join(map(line, texts)) + "\n]" for kind, texts in cases.items())
    SENTENCES.write_text("{\n" + body + "\n}\n", encoding="utf-8", newline="\n")


def main() -> None:
    parser = argparse.ArgumentParser(description="Make js/src/text/rules.js, js/src/text.bin and js/test/text.json.")
    parser.add_argument("--accept", action="store_true", help="the files written by hand follow the Python functions as they are now")
    args = parser.parse_args()

    now, before = digests(), json.loads(DIGESTS.read_text(encoding="utf-8")) if DIGESTS.exists() else {}
    if args.accept:
        DIGESTS.write_text(json.dumps(now, indent=1) + "\n", encoding="utf-8", newline="\n")
    elif changed := [name for name in {**before, **now} if before.get(name) != now.get(name)]:
        raise SystemExit("These have changed since they were carried over to js/src/text:\n  " + "\n  ".join(changed)
                         + "\nCarry the changes over, then run this again with --accept.")

    RULES.write_text(rules(), encoding="utf-8", newline="\n")
    vocab = json.loads(VOCAB.read_text(encoding="utf-8"))
    net, weights = network(TOOLS / "sounds.npz", vocab)
    breaths, arrays = pauses(phrasing.MODEL)
    read = Reader(vocab)
    unmarked = (TOOLS / "unmarked.txt").read_text(encoding="utf-8").split()
    header = {
        "vocab": vocab, "links": sorted(textnorm_vi._LINKS), "englishDo": sorted(textnorm_vi._ENGLISH_DO),
        "dotted": sorted(textnorm_vi._DOTTED),
        "unmarked": " ".join(w for w in unmarked if read(bare(w)) == read(w)),
        "letterNames": read.letter_names(), "network": net, "pauses": breaths,
        "loans": {w: read.ids(p) for w, p in {**textnorm_vi._LOANS, "qr code": QR_CODE}.items()},
        "letterSounds": {c: read.ids(p) for c, p in textnorm_vi._LETTERS_IN_ENGLISH.items()},
    }
    sections = {"sounds": weights, **arrays}
    words = [*"abcdefghijklmnopqrstuvwxyzăâđêôơư", *gzip.decompress((TOOLS / "words.txt.gz").read_bytes()).decode().split(), *map(bare, unmarked)]
    words = list(dict.fromkeys(words))
    found = exceptions(words, read, pack(header, {**table({}), **sections}))
    sections = {**table(found), **sections}
    data = gzipped(pack(header, sections), sections)
    DATA.write_bytes(data)
    subprocess.run(["node", str(TOOLS / "sizes.mjs")], check=True)  # for the progress of loading
    sentences()
    print(f"{len(words)} words, {len(found)} of them in text.bin, which has {len(data) / 1000:.0f} KB")


if __name__ == "__main__":
    main()
