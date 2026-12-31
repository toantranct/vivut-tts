# Reading written Vietnamese aloud: a test set

[Tiếng Việt](README.vi.md)

"Cọc 1,5tr, giao trước 8h30 T2 nha." Before a voice can say this, a program has to turn it into words: "cọc một triệu rưỡi, giao trước tám giờ ba mươi phút thứ hai nha". This directory tests how well a program
does that. It holds 988 sentences in 27 categories with all the readings that are accepted, a judge, and a runner for any program.

## Results

Hidden part, 351 sentences, the first and only run, 24 December 2026. A sentence counts only if every word of it is right. In brackets the 95% interval.

| Program | Sentences right | |
|---|---:|---|
| **ViVút** | **94.6%** | (91.7-96.5) |
| sea-g2p | 68.7% | (63.6-73.3) |
| ViFastTts | 43.0% | (37.9-48.2) |
| vietnormalizer | 33.0% | (28.3-38.1) |
| underthesea | 11.4% | (8.5-15.1) |
| Nothing | 10.3% | (7.5-13.9) |

On the same sentences ViVút reads more of them right: 25.9 points more than sea-g2p (21.1 to 30.8); 51.6 points more than ViFastTts (46.2 to 57.0); 61.5 points more than vietnormalizer (56.1 to 66.7); 83.2 points more than underthesea (79.2 to 86.9).

By category, in percent. Each category has only 13 sentences, so a difference of less than about 30 points between two programs says little there.

| | ViVút | sea-g2p | ViFastTts | vietnormalizer | underthesea | Nothing |
|---|---:|---:|---:|---:|---:|---:|
| number | 100 | 100 | 69 | 46 | 0 | 0 |
| money | 92 | 77 | 31 | 31 | 0 | 0 |
| date | 85 | 85 | 38 | 54 | 0 | 0 |
| time | 92 | 85 | 62 | 46 | 0 | 0 |
| range | 100 | 54 | 31 | 23 | 0 | 0 |
| phone | 77 | 77 | 46 | 15 | 0 | 0 |
| address | 85 | 62 | 15 | 23 | 0 | 0 |
| code | 100 | 77 | 15 | 31 | 0 | 0 |
| score | 100 | 54 | 46 | 31 | 0 | 0 |
| percent | 100 | 62 | 54 | 31 | 0 | 0 |
| unit | 92 | 92 | 23 | 15 | 0 | 0 |
| math | 92 | 77 | 38 | 0 | 0 | 0 |
| roman | 92 | 69 | 77 | 54 | 0 | 0 |
| version | 100 | 85 | 38 | 46 | 0 | 0 |
| web | 92 | 92 | 31 | 15 | 15 | 15 |
| emoji | 100 | 46 | 69 | 62 | 54 | 54 |
| office | 100 | 69 | 38 | 23 | 0 | 0 |
| school | 92 | 46 | 23 | 15 | 8 | 8 |
| medicine | 100 | 77 | 0 | 23 | 0 | 0 |
| business | 92 | 62 | 31 | 38 | 0 | 0 |
| chat | 92 | 0 | 0 | 0 | 0 | 0 |
| english | 100 | 92 | 85 | 69 | 54 | 54 |
| chemistry | 92 | 69 | 15 | 31 | 8 | 8 |
| capitals | 100 | 77 | 77 | 31 | 46 | 46 |
| markdown | 100 | 77 | 69 | 62 | 38 | 38 |
| quotes | 100 | 92 | 77 | 77 | 54 | 54 |
| typo | 85 | 0 | 62 | 0 | 31 | 0 |

Conditions: every program with the settings that its own documentation shows first. Versions: ViVút 1.0.0, [sea-g2p](https://github.com/pnnbao97/sea-g2p) 0.13.0 (Apache-2.0), [ViFastTts](https://github.com/dvchd/ViFastTts) 0.3.5 (MIT, `normalize_text` of its frontend),
[vietnormalizer](https://github.com/nghimestudio/vietnormalizer) 0.2.3 (MIT), [underthesea](https://github.com/undertheseanlp/underthesea) 9.5.0 (Apache-2.0, `text_normalize`).

What to keep in mind:

- The people who make ViVút also made this test. ViVút was improved with the development part of it, the other programs never saw it. Both help ViVút, and the hidden part removes only a part of that advantage.
- sea-g2p is the base that ViVút's own rules stand on. underthesea's `text_normalize` corrects spelling and was not made for reading aloud; it is here because it is often the first Vietnamese normalizer that people find.
- "Nothing" is the text as it is: this many sentences are right without any work.
- Two readings were added while the hidden part was checked, before the run: "two" as well as "tu" in "B2B", and "lun" as well as "luôn" where somebody had written "lun". Without them ViVút would have two sentences less and
  sea-g2p one less.
- What ViVút still reads wrongly there: "2k8" for people born in 2008, a place in a video ("3:50"), codes such as `*101#`, a phone number written like a large number, user names, "sắt(III)", and "nhiềuuu" with extra letters.
- After the run the maintainer decided on two readings: "VND" is now "việt nam đồng", and licence plates are read without "chấm". The test set accepted both forms before, so no reading in it was added.
- Later repairs, for Vietnamese typed without its marks ("Ma OTP cua ban la 482913") and for prices such as "299.000Đ", change no sentence of the hidden part. Version 1.0.2 reads flight numbers, seats and the letters of
  aircraft by their names ("VN-215", "ghế 12K", "VN-A899"), and HR as "hát a"; that gives one sentence of the hidden part other words.
  The rules have the SHA-256 `2664decb43de3971115e6c612aa5093c4ac73163a800135ee50fe803fdf2265a` now; the numbers above are still those of the one run.

Not measured: *vinorm* is a program for Linux only and free only for non-commercial use, and *NeMo text processing* needs pynini, which does not exist for Windows, where these measurements were made. *soe-vinorm* loads
its weights as a Python pickle from the network, and such a file can run any code. If you can run one of them, the runner below takes its output.

## Test your own program

Python 3.10 or later, no packages.

```
python benchmarks/text/run.py --system vivut                        # pip install vivut
python benchmarks/text/run.py --system my_package.text:normalize    # any function that takes a string and returns one
python benchmarks/text/run.py --command "node my_normalizer.js"     # any program: a JSON string per line in, one per line out
python benchmarks/text/run.py --system vivut --part dev --errors    # the development part, with every wrong sentence
python benchmarks/text/run.py --compare benchmarks/text/results/*.json
```

Improve your program with the development part (`--part dev`). The hidden part (`--part test`) is hidden only as long as nobody looks at it while working on the rules: run it at the end, once, and publish that number.

## Files

| File | Content |
|---|---|
| `dev.jsonl` | 637 sentences to work with |
| `test.jsonl` | 351 sentences to measure with |
| `judge.py` | decides whether an output is one of the accepted readings |
| `run.py` | runs a program and counts |
| `results/` | the results of the table above, with every output |

A line of the test set:

```json
{"id": "dev-money-01", "category": "money", "text": "...", "spoken": "...", "accept": "..."}
```

`spoken` is the most natural reading. `accept` holds all readings: `(một|mỗi|trên)` is any one of these, `{PDF}` means letters by any of their names, `[Shopee]` is a foreign word that may be respelled in any way.

## What counts as right

- What a Vietnamese reader would say. If there are several ways, all of them count: "một triệu rưỡi" and "một phẩy năm triệu", "một tháng" and "mỗi tháng", northern and southern words.
- These differences never count: capitals, punctuation, "hoà" or "hòa", "kỹ" or "kĩ", "nghìn" or "ngàn", "lẻ" or "linh", "ki-lô-gam" or "kilôgam", and how a foreign word is spelled for the reader.
- An abbreviation has to be said the way people say it: "UBND" as "uỷ ban nhân dân". If people also spell it out, both count.
- Typing mistakes that every reader corrects without noticing ("đựơc", "hòan thành") have to be corrected. Emoji, quotation marks and the signs of Markdown are not read.

## How the sentences were made

The sentences are invented, no real person, number or address is in them. Language models wrote them, following a guide that asks for text as it appears in news, shops, chats, bank messages, schools, offices and answers of
assistants. The readings were written with the sentences, before any program had read them.

The development part was used to improve ViVút until nothing in it was wrong. Then the rules and the judge were frozen. After that, three other writers wrote the hidden part. They saw neither the rules nor the development part,
but general notes of the project lay before them, which name about ten abbreviations with their meaning. 17 sentences came out too close to the development part and were replaced. The author of ViVút's rules checked the readings,
still without running a program; then every program ran on the hidden part once.

The frozen rules are `src/vivut/text/textnorm_vi_rules.py` with the SHA-256 `9ee1d088f8b328fe99ef40dd1a53f0bc4fd7974681da5fcd8958a5ea3fb91dd8`. They are not improved with the hidden part, so its number stays honest until a new hidden part is written.
Mistakes that we find in the readings later will be corrected in a new version of the test set, with the old numbers next to the new ones.

This is version 1.0, 24 December 2026.

## Limits

- No linguist has checked the readings yet. Corrections and further sentences are welcome: open an issue.
- The categories are equally large. In real text, dates, amounts and abbreviations are far more frequent than chemistry, so the average says nothing about how many sentences of a newspaper are read well.
- The sentences are harder than usual text: each one has something to normalize.
- Only words are judged, not pauses, stress or the pronunciation of foreign words.

## Licence

The sentences and readings (`dev.jsonl`, `test.jsonl`): [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/), "The ViVút contributors". The programs: Apache-2.0, like the rest of this repository.
