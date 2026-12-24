"""js/src/text reads a text exactly like the Python package. After a change of the rules: python js/tools/build_text.py"""
from __future__ import annotations

import importlib.util
import json
import random
import re
import shutil
import subprocess
import sys
from pathlib import Path

import pytest

pytest.importorskip("sea_g2p")
if sys.version_info < (3, 11):
    pytest.skip("the tools need Python 3.11", allow_module_level=True)

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT / "js/tools"))

import build_text
import python_to_js

from vivut.text import textnorm_vi_rules

needs_node = pytest.mark.skipif(shutil.which("node") is None, reason="node is missing")


def node(code: str, given: object = None, **places: Path) -> object:
    """What a module prints as JSON. It finds ``given`` in ``input``, and the places as addresses."""
    head = "import { readFileSync } from 'node:fs';\nconst input = JSON.parse(readFileSync(0, 'utf8'));\n"
    for name, path in places.items():
        code = code.replace(name, path.as_uri())
    done = subprocess.run(["node", "--input-type=module", "-e", head + code], input=json.dumps(given), capture_output=True,
                          text=True, encoding="utf-8", timeout=100, check=False)
    assert done.returncode == 0, done.stderr
    return json.loads(done.stdout)


def load(name: str, path: Path):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_the_rules_are_the_present_ones():
    assert build_text.RULES.read_text(encoding="utf-8") == build_text.rules(), "run js/tools/build_text.py"


def test_the_functions_written_by_hand_follow_the_present_ones():
    assert build_text.digests() == json.loads(build_text.DIGESTS.read_text(encoding="utf-8")), "see PORTED in js/tools/build_text.py"


@needs_node
def test_sentences_have_the_same_ids():
    practical, rnd = load("practical", ROOT / "data/vi/practical.py"), random.Random(20261224)
    known = [text for texts in json.loads(build_text.SENTENCES.read_text(encoding="utf-8")).values() for text, *_ in texts]
    texts = known + [practical.render(template, rnd)[0] for template in rnd.sample(practical.TEMPLATES, 200)]
    # Without a voice there are only the pauses of the text; None is the strength that suits the voice.
    ways = [("", None), *((voice, phrasing) for voice in ("vf_mai_anh", "vm_duc_tri", "vf_kim_thanh", "vm_adam") for phrasing in (None, 0))]
    asked = [(text, *ways[i % len(ways)]) for i, text in enumerate(texts)]
    own = node("""
        import { gunzipSync } from 'node:zlib';
        const { loadText } = await import('TEXT');
        const text = loadText(gunzipSync(readFileSync(new URL('DATA'))));
        const parts = (t, options) => text.split(t, options).map((p) => [p.pause, p.start, p.stop, [...p.ids]]);
        console.log(JSON.stringify(input.map(([t, voice, phrasing]) => parts(t, { voice, phrasing }))));
    """, asked, TEXT=ROOT / "js/src/text/text.js", DATA=build_text.DATA)
    assert [case for case, parts in zip(asked, own) if parts != build_text.parts(*case)] == []


SAMPLE = r'''
import re
_NAMES = {"a": "anh", "2b": "hai bê", 3: "ba"}
_SIGNS = {"-", "+"}
_WORD = re.compile(r"\b[đa-z]+\b", re.I)
_LONG = "một|hai|ba|bốn|năm|sáu|bảy|tám|chín|mười|mươi|mốt|lăm|trăm|nghìn|triệu"
_RULES = [
    ("0 %", r"(\d+)\s?%", 0, r"\1 phần trăm"),
    ("", rf"\b({_LONG})(?=\s(?:{_LONG})\b)", 0, r"\1-"),
    ("Aa2", r"\b(a|2b)\b", re.I, lambda m: _NAMES[m[1].lower()]),
    ("0", r"(?P<n>\d+)(k)?\b", 0, lambda m: _count(m) + " " * m[0].startswith("1")),
]

def _signs(text):
    signs = set(text)
    if not signs.isdisjoint("123456789"):
        signs.add("0")
    return signs

def _apply(text):
    for _, pattern, flags, replacement in _RULES:
        text = re.sub(pattern, replacement, text, flags=flags)
    return text

def _count(m):
    n = int(m["n"])
    if m[2] is None:
        size = "nhỏ" if n < 10 else "lớn"
    elif n % 2 == 0:
        size = "chẵn"
    else:
        size = "lẻ"
    return f"{n} {size}"

def read(text):
    words = [w for w in re.findall(r"(\w+)=(\w+)", text) if w[0] != w[1]]
    if not words:
        return _apply(text).strip()
    out = []
    for key, value in words:
        if key in _NAMES and value[:1].isdigit():
            key = _NAMES[key]
        out.append(f"{key.upper()}: {value.replace('_', ' ')}")
    many = len(out) > 1 and "nhiều" or "một"
    return ", ".join(out) + " | " + many + " " + " ".join(f"{i}{w}" for i, w in enumerate(text.split("="))) + str(sum(len(w) for w in out) // 2)

def signs(text):
    found = _WORD.findall(text)
    first = found[0] if found else ""
    return [first, _WORD.sub("x", text), re.sub(rf"\b{first}\b", "<\\g<0>>".replace("\\g<0>", "0"), text) if first else text,
            "".join(c for c in text if c not in _SIGNS), text[-3:], text[1:-1], text.rstrip("!. "), any(c in "đ" for c in text), min(len(text), 5),
            " ".join(sorted(found, key=len, reverse=True))]
'''


@needs_node
def test_the_translation_does_what_python_does(tmp_path):
    (tmp_path / "sample.py").write_text(SAMPLE, encoding="utf-8")
    sample = load("sample", tmp_path / "sample.py")
    (tmp_path / "rules.js").write_text(python_to_js.module_text(sample, SAMPLE), encoding="utf-8")
    for name in ("python.js", "letters.js"):
        shutil.copy(ROOT / "js/src/text" / name, tmp_path)
    (tmp_path / "package.json").write_text('{"type": "module"}')
    letters = random.Random(3)
    texts = ["50% của A là 7k, 8k và 12", "hai mươi ba nghìn", "một 1 hai", "a=1 b=b c_d=x_y", "a=2b", "", " - ", "đi đâu, Đi!", "2b A a. 100 %"]
    texts += ["".join(letters.choice(["a", "b", "đ", "Đ", "ế", " ", "=", "_", "2", "9", "0", "k", "%", "-", "+", ".", "!", "²"]) for _ in range(12)) for _ in range(300)]
    own = node("const m = await import('RULES'); console.log(JSON.stringify(input.map((t) => [m.read(t), m.signs(t)])));", texts, RULES=tmp_path / "rules.js")
    assert own == [[sample.read(t), sample.signs(t)] for t in texts]


def test_every_match_of_a_rule_has_one_of_its_shapes():
    """JavaScript does not try a rule for a text without them, so one that is wrong would silently switch the rule off."""
    practical, rnd = load("practical", ROOT / "data/vi/practical.py"), random.Random(5)
    texts = [practical.render(template, rnd)[0] for template in practical.TEMPLATES]
    texts += [text for group in json.loads(build_text.SENTENCES.read_text(encoding="utf-8")).values() for text, *_ in group]
    texts += [t.upper() for t in texts] + [t.lower() for t in texts] + [t.replace(" ", "\xa0") for t in texts]
    seen, matches = [python_to_js.look(text) for text in texts], 0
    for _, pattern, flags, _ in textnorm_vi_rules._RULES:
        rest, sets = python_to_js.shapes(python_to_js.P.parse(pattern, flags), bool(flags & re.I), [])
        sets, found = sets + python_to_js.stretches(rest), re.compile(pattern, flags)
        for text, stretches in zip(texts, seen):
            if found.search(text):
                matches += 1
                assert not any(stretches.isdisjoint(x) for x in sets), (pattern, text)
    assert matches > 5000


@needs_node
def test_a_text_has_the_same_shapes_in_javascript():
    texts = ["Giá 5.000đ, 25 m², ngày 24/12", "ĐẸP\xa0QUÁ\u2003VÀ\u3000THẾ", "٣ và ³", "İstanbul Đà Nẵng", "a\tb\r\nc", "\ufeffXin", "", "7", "x² ≥ 0 😊"]
    given = [[text, [x for x in sorted(python_to_js.look(text)) if "|" not in x]] for text in texts]
    assert node("""
        const { look, fits } = await import('PYTHON');
        console.log(JSON.stringify(input.map(([text, all]) => { const seen = look(text); return all.filter((x) => !fits(x, seen)); })));
    """, given, PYTHON=ROOT / "js/src/text/python.js") == [[] for _ in texts]


@pytest.mark.parametrize("line", [
    "return text.title()", "return text % 3 if text else [1] + [2]", "return f'{len(text):03d}'", "while text: text = text[1:]",
    "return [c for a in text for c in a]", "return text.split() == ['a']", "return text.split(',', 1)", "return sorted(text, key=len)",
    "for c in text: pass", "return (x := text)", "return text[::-1]", "return text is text", "try: return text\n    except ValueError: return ''",
])
def test_what_cannot_be_translated_stops_the_build(line, tmp_path):
    source = f"import re\n_RULES = [('', r'a', 0, 'b')]\ndef _signs(text):\n    return set(text)\ndef read(text):\n    {line}\n"
    (tmp_path / "bad.py").write_text(source, encoding="utf-8")
    with pytest.raises(SystemExit, match="bad.py:"):
        python_to_js.module_text(load("bad", tmp_path / "bad.py"), source)
