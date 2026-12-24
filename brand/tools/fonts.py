"""Cut the typefaces of ViVút down to Latin and Vietnamese: python brand/tools/fonts.py

Reads the originals from the google/fonts repository at a fixed commit (cached in brand/tools/.cache) and writes
brand/fonts/*.woff2 and brand/fonts/fonts.css. Both families are under the SIL Open Font License 1.1 without a reserved
name, so the cut files may keep their names; the licence texts lie next to them. Needs fonttools and brotli.
"""

import hashlib
import pathlib
import unicodedata
import urllib.parse
import urllib.request

from fontTools import subset
from fontTools.ttLib import TTFont
from fontTools.varLib import instancer

BRAND = pathlib.Path(__file__).resolve().parents[1]
CACHE = BRAND / "tools" / ".cache"
SOURCE = "https://raw.githubusercontent.com/google/fonts/ba5b6e57f9ba58c967fbe54dafb5eaa12fcc77c9/ofl/"
SHA256 = {
    "bevietnampro/BeVietnamPro-Regular.ttf": "cd1ef6e9d7db28ad5cdb88a65ccbe693870e60d340b791f349d248342b4fe4c3",
    "bevietnampro/BeVietnamPro-SemiBold.ttf": "bd8e27eb02720b9d91e59e4f10a90878643219f25ce6a8d9a4f06a8a88d3bb71",
    "jetbrainsmono/JetBrainsMono[wght].ttf": "48715a42ec242c21e9f02692891e147d022299a52e48d5e413e1a942193ffeda",
    "bevietnampro/OFL.txt": "6b7f8f73609a25ea78c891e34cf37b06f8a676b7ea986e941e43b009110f2a85",
    "jetbrainsmono/OFL.txt": "b2fe5e8987594e9ffd1d2ca52a2f5d73eb8335243893c5d6254b5ad69269591d",
}

# Every vowel with every tone, made and not typed: ĩ and ũ lie apart from the others in Unicode and were once forgotten.
MARKS = "\u0300\u0301\u0303\u0309\u0323"
LETTERS = "đ" + "".join(unicodedata.normalize("NFC", v + m) for v in "aăâeêioôơuưy" for m in ("", *MARKS))
VIETNAMESE = LETTERS + LETTERS.upper() + MARKS
LATIN = "".join(map(chr, [*range(0x20, 0x7F), *range(0xA0, 0x100)])) + "–—‘’“”„…•‹›€₫™−≈≤≥"
ARROWS = "←↑→↓"  # only the code face has them

# file, source, weight, keep the hinting? (sharpens small text on Windows but doubles the file; headings do without)
FACES = [
    ("be-vietnam-pro-400", "bevietnampro/BeVietnamPro-Regular.ttf", "Be Vietnam Pro", 400, True),
    ("be-vietnam-pro-600", "bevietnampro/BeVietnamPro-SemiBold.ttf", "Be Vietnam Pro", 600, False),
    ("jetbrains-mono-400", "jetbrainsmono/JetBrainsMono[wght].ttf", "JetBrains Mono", 400, False),
]


def original(name: str) -> pathlib.Path:
    path = CACHE / name.replace("/", "-")
    if not path.exists():
        CACHE.mkdir(parents=True, exist_ok=True)
        with urllib.request.urlopen(SOURCE + urllib.parse.quote(name)) as answer:
            path.write_bytes(answer.read())
    if hashlib.sha256(path.read_bytes()).hexdigest() != SHA256[name]:
        raise SystemExit(f"{path} is not the expected file; delete it and try again")
    return path


def unicode_range(font: TTFont) -> str:
    codes = sorted(font.getBestCmap())
    runs = []
    for code in codes:
        if runs and code == runs[-1][1] + 1:
            runs[-1][1] = code
        else:
            runs.append([code, code])
    return ", ".join(f"U+{a:X}" if a == b else f"U+{a:X}-{b:X}" for a, b in runs)


def cut(file: str, source: str, weight: int, hinting: bool) -> TTFont:
    font = TTFont(original(source), recalcTimestamp=False)  # the same files at every run
    if "fvar" in font:
        font = instancer.instantiateVariableFont(font, {"wght": weight})
    options = subset.Options()
    options.flavor = "woff2"
    options.hinting = hinting
    options.layout_features = ["kern", "case", "zero"]  # Vietnamese letters are used precomposed; no code ligatures
    options.name_IDs = [0, 1, 2, 3, 4, 5, 6, 13, 14]
    options.notdef_outline = True
    cutter = subset.Subsetter(options)
    cutter.populate(text=LATIN + VIETNAMESE + ARROWS)
    cutter.subset(font)
    font.flavor = "woff2"
    font.save(BRAND / "fonts" / f"{file}.woff2")
    return font


def main() -> None:
    (BRAND / "fonts").mkdir(exist_ok=True)
    css = [
        "/* Made by brand/tools/fonts.py. Be Vietnam Pro and JetBrains Mono, SIL Open Font License 1.1 (OFL-*.txt). */"
    ]
    for file, source, family, weight, hinting in FACES:
        font = cut(file, source, weight, hinting)
        missing = [c for c in VIETNAMESE[:-5] if ord(c) not in font.getBestCmap()]
        if missing:
            raise SystemExit(f"{file} lacks {missing}")
        css.append(
            "@font-face {\n"
            f'  font-family: "{family}";\n  font-style: normal;\n  font-weight: {weight};\n  font-display: swap;\n'
            f'  src: url("{file}.woff2") format("woff2");\n  unicode-range: {unicode_range(font)};\n}}'
        )
        print(f"{file}.woff2 {(BRAND / 'fonts' / (file + '.woff2')).stat().st_size / 1024:.1f} KB")
    # Arial, stretched to the measure of Be Vietnam Pro: the page does not jump when the real letters arrive.
    for weight, local, size, ascent, descent in (
        (400, "Arial", 108.2, 92.4, 24.5),
        (600, "Arial Bold", 103.0, 97.0, 25.7),
    ):
        css.append(
            "@font-face {\n"
            f'  font-family: "Be Vietnam Pro Fallback";\n  font-weight: {weight};\n  src: local("{local}");\n'
            f"  size-adjust: {size}%;\n  ascent-override: {ascent}%;\n  descent-override: {descent}%;\n"
            "  line-gap-override: 0%;\n}"
        )
    for folder, name in (("bevietnampro", "BeVietnamPro"), ("jetbrainsmono", "JetBrainsMono")):
        (BRAND / "fonts" / f"OFL-{name}.txt").write_bytes(original(f"{folder}/OFL.txt").read_bytes())
    (BRAND / "fonts" / "fonts.css").write_text("\n".join(css) + "\n", encoding="utf-8", newline="\n")


if __name__ == "__main__":
    main()
