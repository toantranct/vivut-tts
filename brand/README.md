# The look of ViVút

[Tiếng Việt](README.vi.md)

"Vi vút" is the sound of the wind and of the flute on a Vietnamese kite. When the voice says these two syllables, its pitch
first falls and then shoots up ([measured](source/melody-name.svg) on 24 December 2026 with the voice Đức Trí). Everything
here comes from that line: strokes that are tones, thick where the voice is loud and thin at the ends.

## Logo

The first letter is made of two tone marks: *huyền*, which falls, and *sắc*, which rises. The accent on the "ú" is the rising
stroke again.

| File | Use |
|---|---|
| `logo.svg`, `logo-dark.svg` | the name, on light and on dark ground |
| `logo-inline.svg` | the same for a page: takes the colour of the text and `--voice` |
| `mark.svg`, `mark-dark.svg`, `mark-mono.svg` | the symbol alone; the last one in the colour of the text |
| `favicon.svg`, `favicon.ico`, `apple-touch-icon.png`, `icon-*.png` | browser tab, phone, installed app |
| `share-vi.png`, `share-en.png` | picture of a link, 1200 x 630 |
| `readme-header.svg`, `readme-header-dark.svg` | head of a README |

Below a height of 20 px use the symbol instead of the name. Keep a distance of at least the width of the letter "u" on all
sides. On photographs and coloured grounds use one colour, white or indigo.

## Colours

Indigo ink on cloud white, and one strong colour, the cinnabar of lacquer and seals. It belongs to the voice: the line that is
drawn while it speaks, the button that starts it, and links. All values are in [tokens.css](tokens.css), for light and dark.

| Token | Light | Dark | Use | Lowest contrast, light / dark |
|---|---|---|---|---|
| `--paper` | `#f8fafd` | `#0d142c` | page | |
| `--card` | `#ffffff` | `#151e38` | raised areas, fields | |
| `--sunken` | `#ebf2f7` | `#080e22` | code, tracks | |
| `--ink` | `#141f40` | `#ecf1f5` | text, icons, chosen things | 14.29 / 13.45 |
| `--ink-soft` | `#46536c` | `#b8c2d1` | second level of text | 6.84 / 8.50 |
| `--ink-faint` | `#5c687e` | `#95a2b7` | captions | 4.97 / 5.92 |
| `--voice` | `#d02f14` | `#fb784f` | the voice, links, the main button | 4.53 / 5.75 |
| `--on-voice` | `#ffffff` | `#0d142c` | text on the button | 5.12 / 6.85 |
| `--ok`, `--warn`, `--bad` | `#1a763f` `#8c5f0e` `#b51446` | `#71d790` `#f5c25f` `#fc899d` | states, always with a word or an icon | 4.94 / 6.70 |
| `--control` | `#758193` | `#72819c` | border of fields | 3.49 / 3.89 |

The contrast is the lowest value on `--paper`, `--card`, `--sunken` and `--voice-soft` (WCAG 2.2 AA asks for 4.5 for text and
3 for borders). `python brand/tools/build.py --check` measures every pair and fails when one is too low.

## Type

| | Typeface | Weights | Files |
|---|---|---|---|
| Headings and text | Be Vietnam Pro, drawn by Lâm Bảo, Tony Le and ViệtAnh Nguyễn | 400, 600 | 23 + 13 KB |
| Code | JetBrains Mono | 400 | 9 KB |

Both contain all Vietnamese letters and are under the SIL Open Font License 1.1; the files in `fonts/` are cut down to Latin and
Vietnamese. Headings are 600 with slightly tighter letters (`--tracking-tight`). Vietnamese carries two marks above a letter and
one below: from a line height of 1.245 on, small letters of this typeface never touch each other, so nothing is set closer than
`--leading-tight` (1.25). Text has 1.65.

## Space, corners, movement

Space grows in steps of 4 px (`--space-1` to `--space-9`), with much air around few things. Corners: 6 px for small parts, 10 px
for fields and code, 18 px for cards, fully round for buttons.

Movement feels like a kite: off at once, then a soft landing. Things arrive along the slope of the accent, from the lower left
(`--lift-x`, `--lift-y`, `--ease-lift`), in 220 ms; a press answers in 120 ms. Only the voice moves for longer, and only while it
can be heard. When the voice says the name, the two strokes of the logo may be written in its own time, 0.36 seconds. With
"reduce motion" everything stands still.

## Avoid

1. Never cut the name, show it letter by letter or leave out the accent: "Vú" is another word, and "ViVut" is only for code.
2. No second strong colour, no gradients and none of the usual pictures for a voice (microphone, robot, bars of a level meter, lightning).
3. Nothing moves for decoration, and no Vietnamese heading is set so tight that the marks touch the line above.

## Make the files again

    python -m pip install fonttools brotli pillow
    python brand/tools/build.py

The drawings are in `source/`; everything else is made from them and from `tokens.css`. `node brand/tools/melody.mjs` measures the melodies again, `python brand/tools/fonts.py` cuts the typefaces. The
letters i, V, u and t of the logo are redrawn after Be Vietnam Pro.
