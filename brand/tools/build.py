"""Make every file of the brand from the SVG sources.

    python brand/tools/build.py                    all logos, icons and pictures
    python brand/tools/build.py --share            only the two pictures of a link, share-vi.png and share-en.png
    python brand/tools/build.py --check            only check the contrast of brand/tokens.css

A source is an SVG with <path class="ink"> and <path class="voice">; colours come from brand/tokens.css. Needs
fonttools, brotli and Pillow, and Chrome or Chromium for the PNG files (found by itself, or named in the variable
CHROME).
"""

from __future__ import annotations

import argparse
import functools
import itertools
import os
import pathlib
import re
import shutil
import subprocess
import sys
import tempfile

BRAND = pathlib.Path(__file__).resolve().parents[1]
SOURCE = BRAND / "source"
NAME = "ViVút"
SAYS = {
    "vi": ("Chuyển văn bản", "thành giọng nói", "Mã nguồn mở, Apache 2.0"),
    "en": ("Vietnamese", "text to speech", "Open source, Apache 2.0"),
}
# The picture of a link looks like the first page: --voice-soft, --ink and --voice-ink of web/src/css/tokens.css
PAGE = {"paper": "#fff1e8", "ink": "#211e1c", "voice": "#b43820"}


# -- colours -----------------------------------------------------------------------------------------------------------
def tokens() -> tuple[dict[str, str], dict[str, str]]:
    """The colours of the light and of the dark theme."""
    css = re.sub(r"/\*.*?\*/", "", (BRAND / "tokens.css").read_text(encoding="utf-8"), flags=re.DOTALL)
    blocks = re.findall(r"(:root[^{]*)\{([^{}]*)\}", css)
    themes = [
        {k: v for k, v in re.findall(r"--([\w-]+):\s*(#[0-9a-f]{6})\s*;", body)}
        for _, body in blocks
        if "--paper:" in body
    ]
    light, dark, fixed_dark = themes
    if dark != fixed_dark:
        raise SystemExit("tokens.css: the two blocks of the dark theme differ")
    return light, light | dark


def contrast(a: str, b: str) -> float:
    def luminance(colour: str) -> float:
        parts = [int(colour[i : i + 2], 16) / 255 for i in (1, 3, 5)]
        parts = [x / 12.92 if x <= 0.04045 else ((x + 0.055) / 1.055) ** 2.4 for x in parts]
        return 0.2126 * parts[0] + 0.7152 * parts[1] + 0.0722 * parts[2]

    high, low = sorted((luminance(a), luminance(b)), reverse=True)
    return (high + 0.05) / (low + 0.05)


TEXT = ("ink", "ink-soft", "ink-faint", "voice", "voice-strong", "ok", "warn", "bad")
GROUNDS = ("paper", "card", "sunken", "voice-soft")


def check() -> None:
    """WCAG AA: 4.5 for text, 3 for the border of a field and for the focus ring."""
    bad = []
    for theme, colours in zip(("light", "dark"), tokens()):
        print(f"\n{theme:13}" + "".join(f"{g:>12}" for g in GROUNDS))
        pairs = [(t, g, 4.5) for t in TEXT for g in GROUNDS] + [
            (t, g, 3) for t in ("control", "focus") for g in GROUNDS
        ]
        for name in dict.fromkeys(t for t, _, _ in pairs):
            values = [(g, need, contrast(colours[name], colours[g])) for t, g, need in pairs if t == name]
            print(f"{name:13}" + "".join(f"{v:12.2f}" for _, _, v in values))
            bad += [f"{theme}: {name} on {g} {v:.2f} < {need}" for g, need, v in values if v < need]
        for ground in ("voice", "voice-strong"):
            value = contrast(colours["on-voice"], colours[ground])
            print(f"on-voice on {ground}: {value:.2f}")
            bad += [f"{theme}: on-voice on {ground} {value:.2f}"] if value < 4.5 else []
    print()
    if bad:
        raise SystemExit("\n".join(bad))
    print("Contrast: every pair passes WCAG AA.")


# -- sources and drawing -----------------------------------------------------------------------------------------------
class Art:
    """The shapes of one source file."""

    def __init__(self, path: pathlib.Path):
        text = path.read_text(encoding="utf-8")
        self.x, self.y, self.width, self.height = (float(v) for v in re.search(r'viewBox="([^"]+)"', text)[1].split())
        self.paths = re.findall(r'<path class="(\w+)"[^>]* d="([^"]+)"', text)

    @property
    def box(self) -> str:
        return f"{self.x:g} {self.y:g} {self.width:g} {self.height:g}"

    def body(self, ink: str, voice: str) -> str:
        """One path for each colour, in the order of the source."""
        runs: list[list[str]] = []
        for kind, d in self.paths:
            fill = ink if kind == "ink" else voice
            if runs and runs[-1][0] == fill:
                runs[-1][1] += d
            else:
                runs.append([fill, d])
        return "".join(f'<path fill="{fill}" d="{d}"/>' for fill, d in runs)

    def placed(self, ink: str, voice: str, x: float, base: float, capital: float) -> str:
        """A logo with its left edge at x, its letters on the line `base` and capitals `capital` high (740 in the source)."""
        k = capital / 740
        return f'<g transform="translate({x - self.x * k:.2f} {base:g}) scale({k:.5f})">{self.body(ink, voice)}</g>'


def svg(box: str, body: str, title: str = NAME, size: str = "") -> str:
    return (
        f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="{box}"{size} role="img" aria-label="{title}">{body}</svg>\n'
    )


def tile(art: Art, share: float, colours: dict[str, str], corner: float = 0) -> str:
    """The symbol on indigo, `share` of the width of the tile."""
    size, k = 512, 512 * share / art.width
    at = (size - art.width * k) / 2
    ground = (
        f'<rect width="{size}" height="{size}"'
        + (f' rx="{size * corner:g}"' if corner else "")
        + f' fill="{colours["tile"]}"/>'
    )
    return ground + f'<g transform="translate({at:g} {at:g}) scale({k:g})">{art.body("#ffffff", colours["bright"])}</g>'


@functools.cache
def face(weight: int):
    from fontTools.ttLib import TTFont

    font = TTFont(BRAND / "fonts" / f"be-vietnam-pro-{weight}.woff2")
    tables = [
        getattr(table, "ExtSubTable", table)
        for lookup in font["GPOS"].table.LookupList.Lookup
        for table in lookup.SubTable
    ]
    return font, font.getGlyphSet(), font.getBestCmap(), [table for table in tables if table.LookupType == 2]


def kern(tables: list, a: str, b: str) -> int:
    for table in tables:
        if a not in table.Coverage.glyphs:
            continue
        if table.Format == 1:
            for pair in table.PairSet[table.Coverage.glyphs.index(a)].PairValueRecord:
                if pair.SecondGlyph == b:
                    return getattr(pair.Value1, "XAdvance", 0) or 0
        else:
            first, second = table.ClassDef1.classDefs.get(a, 0), table.ClassDef2.classDefs.get(b, 0)
            value = getattr(table.Class1Record[first].Class2Record[second].Value1, "XAdvance", 0) or 0
            if value:
                return value
    return 0


def measure(text: str, weight: int, size: float, tracking: float = 0) -> float:
    font, _, names, tables = face(weight)
    glyphs = [names[ord(c)] for c in text]
    units = sum(font["hmtx"][g][0] for g in glyphs) + sum(kern(tables, a, b) for a, b in itertools.pairwise(glyphs))
    return units * size / font["head"].unitsPerEm + tracking * size * (len(glyphs) - 1)


def words(
    text: str, x: float, y: float, size: float, fill: str, weight: int = 400, anchor: str = "start", tracking: float = 0
) -> str:
    """Text as shapes, so that a picture needs no font. y is the base line."""
    from fontTools.pens.svgPathPen import SVGPathPen
    from fontTools.pens.transformPen import TransformPen

    width = measure(text, weight, size, tracking)
    left = x - {"start": 0, "middle": width / 2, "end": width}[anchor]
    font, glyphs, names, tables = face(weight)
    pen, at, before = SVGPathPen(glyphs, lambda v: f"{v:.1f}".rstrip("0").rstrip(".")), left, None
    k = size / font["head"].unitsPerEm
    for letter in text:
        glyph = names[ord(letter)]
        at += (kern(tables, before, glyph) * k + tracking * size) if before else 0
        glyphs[glyph].draw(TransformPen(pen, (k, 0, 0, -k, at, y)))
        at, before = at + font["hmtx"][glyph][0] * k, glyph
    return f'<path fill="{fill}" d="{pen.getCommands()}"/>'


def melody(
    x: float, y: float, width: float, size: float, gap: float, colours: dict[str, str], lyrics: str | None = "ink"
) -> str:
    """The measured melody of the slogan with its words under it, or without them."""
    text = (SOURCE / "melody-slogan.svg").read_text(encoding="utf-8")
    *_, wide, high = (float(v) for v in re.search(r'viewBox="([^"]+)"', text)[1].split())
    k, base = width / wide, y + high * width / wide + gap
    found = re.findall(r'<g data-word="([^"]+)" data-x="([\d.]+)">', text)
    # Words stand under their strokes, but never touch each other.
    at = [x + float(centre) * k for _, centre in found]
    half = [measure(word, 600, size) / 2 for word, _ in found]
    space = size * 0.3
    for _ in range(200):
        for i in range(len(at) - 1):
            short = half[i] + half[i + 1] + space - (at[i + 1] - at[i])
            if short > 0:
                at[i], at[i + 1] = at[i] - short / 2, at[i + 1] + short / 2
    at = [min(max(centre, x + h), x + width - h) for centre, h in zip(at, half)]
    drawn = "".join(re.findall(r"<path[^>]*>", text))
    strokes = f'<g fill="{colours["voice"]}" transform="translate({x:g} {y:g}) scale({k:g})">{drawn}</g>'
    if not lyrics:
        return strokes
    return strokes + "".join(
        words(word, centre, base, size, colours[lyrics], 600, "middle") for (word, _), centre in zip(found, at)
    )


# -- pictures ----------------------------------------------------------------------------------------------------------
def share_picture(logo: Art, language: str) -> str:
    """1200 x 630 for links in messages and social networks."""
    left, width, colours = 80, 1200 - 160, PAGE
    first, second, licence = SAYS[language]
    body = f'<rect width="1200" height="630" fill="{colours["paper"]}"/>'
    body += logo.placed(colours["ink"], colours["voice"], left - 4, 118, 62)
    body += words(first, left, 232, 92, colours["ink"], 600, tracking=-0.03)
    body += words(second, left, 336, 92, colours["voice"], 600, tracking=-0.03)
    body += words("vivut.org", left, 582, 32, colours["ink"], 600)
    body += words(licence, 1200 - left, 582, 32, colours["ink"], 400, "end")
    body += melody(left, 368, width, 0, 0, colours, None)
    return svg("0 0 1200 630", body, f"{NAME}. {first} {second}. {licence}")


def share() -> None:
    logo = Art(SOURCE / "logo" / "logo.svg")
    for name, picture in pixels({f"share-{x}.png": (share_picture(logo, x), 1200, 630) for x in SAYS}).items():
        save(picture, name)
        print(f"{name} {(BRAND / name).stat().st_size / 1024:.1f} KB")


def header(logo: Art, colours: dict[str, str]) -> str:
    """Head of the README, without a ground of its own: the logo, and the melody on the same base line."""
    base, capital = 195, 106
    start = logo.width * capital / 740 + 76
    width = 1200 - start
    size = width * 0.036
    top = base - 2.16 * size - width * 0.17  # the words, a gap, the strokes
    body = logo.placed(colours["ink"], colours["voice"], 0, base, capital) + melody(
        start, top, width, size, 2.16 * size, colours, "ink-soft"
    )
    return svg("0 0 1200 250", body, f"{NAME}. Nhẹ tựa gió, nhanh như chớp, rõ từng dấu.")


def chrome() -> str:
    known = [
        os.environ.get("CHROME", ""),
        "google-chrome",
        "chromium",
        "chrome",
        r"C:\Program Files\Google\Chrome\Application\chrome.exe",
        "/Applications/Google Chrome.app/Contents/MacOS/Google Chrome",
    ]
    found = next(
        (p for p in (shutil.which(k) or (k if k and pathlib.Path(k).exists() else "") for k in known) if p), None
    )
    return found or sys.exit("Chrome or Chromium is needed for the PNG files; name it in the variable CHROME")


def photograph(html: str, width: int, height: int, scale: float = 1):
    """What Chrome shows of a page, as a picture with transparency."""
    from PIL import Image

    with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as folder:
        page, shot = pathlib.Path(folder, "page.html"), pathlib.Path(folder, "shot.png")
        page.write_text(html, encoding="utf-8")
        for attempt in range(3):  # headless Chrome sometimes hangs at the start
            run = subprocess.Popen(
                [
                    chrome(),
                    "--headless=new",
                    f"--user-data-dir={folder}/profile{attempt}",
                    "--no-first-run",
                    "--disable-gpu",
                    "--disable-extensions",
                    "--hide-scrollbars",
                    "--allow-file-access-from-files",
                    "--default-background-color=00000000",
                    f"--force-device-scale-factor={scale}",
                    f"--window-size={width},{height}",
                    f"--screenshot={shot}",
                    page.as_uri(),
                ],
                stdout=subprocess.DEVNULL,
                stderr=subprocess.DEVNULL,
            )
            try:
                run.wait(30)
            except subprocess.TimeoutExpired:
                run.kill()
                run.wait()
            if shot.exists():
                return Image.open(shot).convert("RGBA").copy()
    raise SystemExit("Chrome made no picture")


def pixels(drawings: dict[str, tuple[str, int, int]]) -> dict:
    """Every drawing in its size in pixels, all from one page."""
    html, top, places = (
        "<!doctype html><meta charset=utf-8><style>body{margin:0}svg{position:absolute;left:0}</style>",
        0,
        {},
    )
    for name, (drawing, width, height) in drawings.items():
        html += drawing.replace("<svg ", f'<svg width="{width}" height="{height}" style="top:{top}px" ', 1)
        places[name] = (0, top, width, top + height)
        top += height + 8
    shot = photograph(html, max(w for _, w, _ in drawings.values()), top)
    return {name: shot.crop(place) for name, place in places.items()}


def save(picture, name: str) -> None:
    """Few colours, small files."""
    from PIL import Image

    solid = picture.getextrema()[3][0] == 255
    small = (
        picture.convert("RGB").quantize(256, dither=Image.Dither.NONE)
        if solid
        else picture.quantize(256, method=Image.Quantize.FASTOCTREE)
    )
    small.save(BRAND / name, optimize=True)


def build() -> None:
    folder = SOURCE / "logo"
    light, dark = tokens()
    for theme in (light, dark):
        theme |= {"tile": light["ink"], "bright": dark["voice"]}
    symbol, small, logo = (Art(folder / f"{name}.svg") for name in ("symbol", "symbol-small", "logo"))

    out = {
        "logo.svg": svg(logo.box, logo.body(light["ink"], light["voice"])),
        "logo-dark.svg": svg(logo.box, logo.body(dark["ink"], dark["voice"])),
        # For putting into a page: takes the colour of the text around it and --voice of tokens.css
        "logo-inline.svg": svg(logo.box, logo.body("currentColor", "var(--voice, currentColor)")),
        "mark.svg": svg(symbol.box, symbol.body(light["ink"], light["voice"])),
        "mark-dark.svg": svg(symbol.box, symbol.body(dark["ink"], dark["voice"])),
        "mark-mono.svg": svg(symbol.box, symbol.body("currentColor", "currentColor")),
        "favicon.svg": svg("0 0 512 512", tile(small, 0.76, light, 0.22)),
        "readme-header.svg": header(logo, light),
        "readme-header-dark.svg": header(logo, dark),
    }
    for name, text in out.items():
        (BRAND / name).write_text(text, encoding="utf-8", newline="\n")

    app, touch, mask = (
        svg("0 0 512 512", tile(symbol, share, light, corner)) for share, corner in ((0.64, 0.22), (0.62, 0), (0.5, 0))
    )
    shots = pixels(
        {
            "share-vi.png": (share_picture(logo, "vi"), 1200, 630),
            "share-en.png": (share_picture(logo, "en"), 1200, 630),
            "icon-512.png": (app, 512, 512),
            "icon-192.png": (app, 192, 192),
            "icon-maskable-512.png": (mask, 512, 512),
            "apple-touch-icon.png": (touch, 180, 180),
            **{f"favicon {n}": (out["favicon.svg"], n, n) for n in (16, 32, 48)},
        }
    )
    for name, picture in shots.items():
        if name.endswith(".png"):
            save(picture, name)
    frames = [shots[f"favicon {n}"] for n in (48, 32, 16)]
    frames[0].save(BRAND / "favicon.ico", sizes=[f.size for f in frames], append_images=frames[1:])
    print(
        ", ".join(
            f"{n} {(BRAND / n).stat().st_size / 1024:.1f} KB"
            for n in [*out, "favicon.ico", *(n for n in shots if n.endswith(".png"))]
        )
    )


def main() -> None:
    options = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    options.add_argument("--check", action="store_true", help="only check the contrast of the colours")
    options.add_argument("--share", action="store_true", help="only the two pictures of a link")
    options = options.parse_args()
    if options.check:
        return check()
    if options.share:
        return share()
    build()


if __name__ == "__main__":
    main()
