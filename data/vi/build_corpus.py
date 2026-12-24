"""Build the Vietnamese training text: corpus.jsonl, corpus_stats.json and vocab.json.

Sources
  tatoeba    short conversational sentences (CC BY 2.0 FR)
  wikipedia  longer prose about Vietnamese and general topics (CC BY-SA)
  practical  everyday sentences with numbers, dates, prices, addresses (practical.py)
  coverage   "Tôi nói mã chứ không phải mả." and lists of phrases with rare syllables

Needs sea-g2p, vieneu (to see what the teacher will read), pyarrow and rapidfuzz.

Usage: python -m data.vi.build_corpus --out runs/vi
"""
from __future__ import annotations

import argparse
import bz2
import json
import random
import re
import shutil
import unicodedata
import urllib.request
from collections import Counter, defaultdict
from collections.abc import Iterable, Iterator
from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass, field
from functools import lru_cache
from math import prod
from pathlib import Path

from vivut.text.textnorm_vi import (
    TONE_TOKENS,
    build_vi_vocab,
    normalize_vi,
    phonemize_vi,
    tokenize_ipa,
    tokens_to_ids,
)
from data.vi.practical import TEMPLATES, render, spell_numbers

TATOEBA = "https://downloads.tatoeba.org/exports/per_language/vie/vie_sentences.tsv.bz2"
# The oldest articles: general topics. The next two shards are 90% bot-written stubs.
WIKIPEDIA = (
    "https://huggingface.co/datasets/wikimedia/wikipedia/resolve/main/20231101.vi/"
    "train-00000-of-00004.parquet"
)
# Validation and test sentences, picked by hand from the same sources: split, reference, text
# and, if it has numbers, how it is spoken. The test set stays the same when the corpus changes.
HELD_OUT = Path(__file__).with_name("heldout.tsv")
CONVERSATION = Path(__file__).with_name("conversation.txt")
VOICES = Path(__file__).with_name("voices.json")
TRAIN_SHARE = {"tatoeba": 0.33, "practical": 0.06, "coverage": 0.04}  # the rest is wikipedia
# Share of each length (first, last syllable count) within a source.
LENGTHS = {
    "tatoeba": {(3, 5): 0.12, (6, 8): 0.22, (9, 12): 0.34, (13, 17): 0.22, (18, 28): 0.10},
    "wikipedia": {(8, 12): 0.04, (13, 17): 0.10, (18, 22): 0.24, (23, 25): 0.24, (26, 28): 0.38},
}
# Train lines wanted with each syllable, each tone x rime, and each of these.
MIN_SYLLABLE, MIN_RIME = 12, 60
MIN_MARKED = {"?": 2500, "!": 450, "foreign word": 1500}
MIN_SYLL, MAX_SYLL, MAX_FOREIGN = 3, 28, 0.3
MIN_ARTICLE = 1500  # characters; bot-written stubs (species, communes) are shorter
PER_ARTICLE = 5
MIN_DOCS, MIN_DOCS_FOREIGN = 20, 80  # documents a word must occur in; rarer ones are often typos

RUDE = set("lồn cặc địt đụ đéo buồi đĩ cứt đái ỉa dái đù dâm".split())
_ADULT = re.compile(
    r"tình dục|giao hợp|giao cấu|truồng|kh[ỏo][aả] thân|lõa thể|dương vật|âm đạo|âm hộ|hậu môn|"
    r"lỗ huyệt|rận mu|hiếp|loạn luân|tinh trùng|xuất tinh|cương cứng|làm tình|gái điếm|bao cao su|"
    r"(?<!có )vú\b(?! sữa)|chó đẻ|thằng chó|đồ chó|mẹ kiếp", re.I)
# Real words for the tone x rime pairs that the sources only have in words rarer than MIN_DOCS,
# and for the rarest onset, "p".
RARE_PHRASES = """
quày quả, ngọ ngoạy, gió xoáy, ngoáy tai, loay hoay, vực thẳm, xanh thăm thẳm, ẵm bồng, bế ẵm, mũi
khoằm, mặt quằm quặm, oái oăm, sâu hoắm, dao quắm, oẳn tù tì, ngắn ngoẳn, quằn quại, oằn vai, đau
quặn, quặn thắt, băn khoăn, tóc xoăn, xoắn ốc, quăn queo, râu quặp, quặp chặt, quắp mồi, bẻ quặt,
bước ngoặt, què quặt, loắt choắt, nhọn hoắt, thoăn thoắt, khuya khoắt, ngoắt lại, thuộc lảu, nổi
quạu, lẵng hoa, bẵng đi, đằng đẵng, nói sẵng, quẳng đi, quặng sắt, con hoẵng, quăng lưới, khua
khoắng, loằng ngoằng, xõa tóc, thợ ngõa, rách toạc, nguệch ngoạc, xoạc chân, chuệch choạc, choãi
chân, râu xồm xoàm, ăn nhồm nhoàm, ngoạm xương, sóng ì oạp, mèo quào, đổ quạo, loạng choạng, sờ
soạng, uể oải, đếm không xuể, xuề xòa, huề vốn, khuếch đại, rỗng tuếch, huếch hoác, chễm chệ, thở
hổn hển, hòa quện, con rệp, tệp tin, ngồi xệp xuống, quệt mồ hôi, quết bơ, quết trầu, đểu cáng, rệu
rã, nhai trệu trạo, cái phễu, nguều ngoào, vểnh tai, khấp khểnh, chểnh mảng, bồng bềnh, kềnh càng,
lềnh bềnh, tập tễnh, lơ đễnh, nghễnh ngãng, chếnh choáng, xuềnh xoàng, tuềnh toàng, huênh hoang,
khuênh đồ, ngã uỵch, huỳnh huỵch, huých tay, mỉm cười, cười tủm tỉm, ngọt lịm, mũm mĩm, bỉm sữa, say
xỉn, bủn xỉn, tuýp thuốc, quỵt nợ, huýt sáo, khuỷu tay, khúc khuỷu, khuỵu gối, ngã khuỵu, luýnh
quýnh, đèn huỳnh quang, đêm khuya, cây kiểng, thua liểng xiểng, chim yểng, kiễng chân, khập khiễng,
ngồi xổm, bò lổm ngổm, um tùm, chũm chọe, khum khum, bủn rủn, ngắn ngủn, mủn nát, mềm nhũn, nhũn
nhặn, cùng một giuộc, cánh buồm, luộm thuộm, nhuộm tóc, cuỗm mất, quả muỗm, ao chuôm, nhuốm bệnh,
uổng công, oan uổng, cái thuổng, cái muỗng, mục ruỗng, giòn sừn sựt, buồn rười rượi, mát rượi, rườm
rà, hạt cườm, gườm gườm, chườm đá, lượm lặt, đượm buồn, đông nườm nượp, ưỡn ngực, ưỡn ẹo, vay mướn,
rướn người, lá phướn, cái bướu, chim khướu, con hươu, thành quách, ngoảnh lại, ráo hoảnh, hiu quạnh,
hoạnh họe, đặc quánh, rơ moóc, quần soóc, con voọc, cái xoong, xe goòng, boong tàu, già lọm khọm,
vỏn vẹn, cỏn con, trắng nõn, cụt lủn, cái võng, buông thõng, cõng em, lõng bõng, nhõng nhẽo, quẩy
gánh, ngoe nguẩy, quầy thuốc, cựa quậy, ngọ nguậy, cá quẫy, quây quần, khuây khỏa, ngẩng đầu, hụt
hẫng, nhảy cẫng lên, nuôi nấng, quầng mắt, bâng khuâng, thuở nhỏ, quở trách, quờ quạng, huơ tay, quơ
tay, hỡi ơi, cỡi ngựa, lởm chởm, ghê tởm, bờm ngựa, đáng gờm, nghịch ngợm, hợm hĩnh, kệch cỡm, mơn
mởn, lởn vởn, sởn gai ốc, giận hờn, chập chờn, đùa giỡn, bỡn cợt, xòe ô, què chân, lập lòe, nôn ọe,
chí chóe, khóe mắt, lóe sáng, đầu hẻm, nhai bỏm bẻm, giấu nhẹm, dây kẽm, cá chẽm, lẻn vào, bẽn lẽn,
tắc nghẽn, trơ trẽn, nhoẻn cười, toen hoẻn, nhân viên quèn, hoen ố, lòe loẹt, quẹt thẻ, khoét lỗ,
đẽo gọt, lẽo đẽo, bạc bẽo, ngoằn ngoèo, quẹo trái, ngoẹo đầu, ngoắt ngoéo, ngoéo tay, cái xẻng, đánh
kẻng, leng keng, léng phéng, ống pô, nẹt pô, hang Pác Bó, pê đan, pít tông, đồ pi gia ma, gỗ pơ mu,
đàn pi a nô, bản Pà Cò, Pù Mát, Pù Luông, nhạc pốp, pằng pằng, đồng pê xô, nước Pê Ru, cái píp, còi
pí po, người Pà Thẻn, số pi, nửa pao
"""

# Sentences about words that sound alike. Plain lists ("hỏng, hòng, họng, hong, hóng") make the
# teacher repeat itself.
CARRIERS = """
Tôi nói {} chứ không phải {}.
Chữ {} khác hẳn chữ {} nhé.
Bạn vừa đọc là {} hay là {}?
Đọc chữ {} trước, rồi mới đến chữ {}.
Cô giáo đọc {}, em lại nghe thành {}.
Em viết nhầm chữ {} thành chữ {} rồi.
Nghe cho kỹ, tôi bảo {} chứ đâu phải {}!
Sao anh lại đọc {} thành {} thế?
Trên bảng có ba chữ, {}, {} và {}.
Ai đọc đúng cả ba chữ {}, {} và {} nào?
Đầu tiên là {}, tiếp theo là {}, sau cùng là {}.
Bé tập viết chữ {}, chữ {} rồi chữ {}.
Tôi nghe được {} và {}, còn {} thì không rõ.
Nhớ phân biệt {} với {} và {} đấy!
""".strip().splitlines()

_LOWER = (
    "aàáảãạăằắẳẵặâầấẩẫậbcdđeèéẻẽẹêềếểễệfghiìíỉĩịjklmn"
    "oòóỏõọôồốổỗộơờớởỡợpqrstuùúủũụưừứửữựvwxyỳýỷỹỵz"
)
_UPPER = _LOWER.upper()
_ANY = _LOWER + _UPPER
_SENTENCE = re.compile(rf"[{_UPPER}][{_ANY}0-9 ,.!?;:%]+[.!?]")
_WORD = re.compile(r"[^\W\d_]+")
_TOKEN = re.compile(r"[^\W\d_]+|[^\w\s]|\d")
# Holes left by deleted templates, "..", acronyms, initials, "như sau: 1.", "10A", "a.com".
_SUSPECT = re.compile(
    rf"\s\s|\s[,.;:!?]|[,.;:!?]{{2}}|[{_UPPER}]{{2}}|\b[{_UPPER}]\.|[:;,]\s*\d+\.$"
    rf"|\d[{_ANY}]|[{_ANY}]\d|[,.;:!?][{_ANY}]"
)
_SPLIT = re.compile(rf"(?<=[.!?])\s+(?=[{_UPPER}0-9])")
_ABBREVIATION = re.compile(
    r"\b(?:[A-ZĐ]|TP|Tp|St|Mr|Mrs|Ms|Dr|Jr|Sr|GS|TS|ThS|BS|KS|[Tt]r|No|Vol|Co|Inc|Ltd|vs|cf|op|"
    r"ed|pp?)\.$"
)
_END_SECTIONS = re.compile(
    r"(tham khảo|chú thích|xem thêm|liên kết ngoài|nguồn|đọc thêm|thư mục|ghi chú|chú giải|"
    r"tài liệu|sách tham khảo|danh sách|danh mục|thư viện ảnh|hình ảnh|giải thưởng)\b.{0,30}", re.I)
_NORM = re.compile(r"[^\W\d_]+(?:[,.!?]? [^\W\d_]+)*[.!?]")
_FOREIGN_VOWELS = re.compile("[aeiouyæɐɑɔəɛɜɪʊʌᵊᵻAIOWY]+")

Syllable = tuple[str, str, str, str, str]  # onset, glide, nucleus, coda, tone
Row = tuple[str, str, str, str]  # source, reference, as written, as spoken


@dataclass(eq=False)
class Line:
    text: str
    source: str
    ref: str
    norm: str
    ipa: str
    syllables: list[Syllable]  # of the Vietnamese words
    n_foreign: int  # syllables of the foreign words
    link: int = 0  # see Counts.weakest_link

    @property
    def n_syll(self) -> int:
        return len(self.syllables) + self.n_foreign

    @property
    def units(self) -> set[tuple[str, ...]]:
        """What the corpus must cover: syllables, tone x rime (without the onset), and marks."""
        units: set[tuple[str, ...]] = {u for s in self.syllables for u in (s, s[1:])}
        if self.norm[-1] in MIN_MARKED:
            units.add((self.norm[-1],))
        if self.n_foreign:
            units.add(("foreign word",))
        return units


def wanted(unit: tuple[str, ...]) -> int:
    return {5: MIN_SYLLABLE, 4: MIN_RIME}.get(len(unit)) or MIN_MARKED[unit[0]]


# --- reading the sources -------------------------------------------------------------------------


def fetch(url: str, cache: Path) -> Path:
    path = cache / url.rsplit("/", 1)[1]
    if not path.exists():
        cache.mkdir(parents=True, exist_ok=True)
        part = path.with_suffix(".part")
        request = urllib.request.Request(url, headers={"User-Agent": "corpus-builder/1.0"})
        with urllib.request.urlopen(request, timeout=60) as r, part.open("wb") as f:
            shutil.copyfileobj(r, f)
        part.replace(path)
    return path


def read_tatoeba(path: Path) -> Iterator[tuple[str, str]]:
    """(reference, sentence)"""
    with bz2.open(path, "rt", encoding="utf-8") as f:
        for row in (line.rstrip("\n").split("\t") for line in f):
            if len(row) == 3:
                yield f"tatoeba:{row[0]}", " ".join(unicodedata.normalize("NFC", row[2]).split())


def has_vietnamese_name(title: str) -> bool:
    """False for foreign people, places, ships and species: their articles are full of names."""
    name = title.split("(")[0]
    letters = set("".join(_WORD.findall(name.lower())))
    return not name.isascii() and letters <= set(_LOWER) - set("fjwz")


def read_articles(path: Path) -> Iterator[tuple[str, str]]:
    """(title, text) of the articles on Vietnamese or general topics that people wrote."""
    import pyarrow.parquet as pq

    for batch in pq.ParquetFile(path).iter_batches(columns=["title", "text"]):
        for title, text in zip(*(c.to_pylist() for c in batch.columns)):
            if len(text) >= MIN_ARTICLE and has_vietnamese_name(title):
                yield title, unicodedata.normalize("NFC", text)


def article_sentences(text: str) -> Iterator[str]:
    """Sentences of the prose paragraphs: no headings, list items, tables, references."""
    for line in text.split("\n"):
        if _END_SECTIONS.fullmatch(line.strip()):
            return
        if line[:1] in " \t-*•" or len(line) < 80 or line.rstrip()[-1] not in ".!?":
            continue
        whole = True
        for sentence in _SPLIT.split(line.strip()):
            starts_whole, whole = whole, not _ABBREVIATION.search(sentence)
            if starts_whole and whole:  # else it was cut at "TP. Huế" or "Robert M. La Follette"
                yield sentence


# --- text filters --------------------------------------------------------------------------------


def is_prose(s: str) -> bool:
    """A plain sentence without brackets, quotes, acronyms, enumerations or a pile of names."""
    words = s.split()
    return (
        _SENTENCE.fullmatch(s) is not None
        and not _SUSPECT.search(s)
        and s.count(",") <= 1 + len(words) // 8
        and sum(w[0].isupper() for w in words[1:]) <= max(2, 0.25 * len(words))
        and not (len(words) > 4 and s.isascii())  # Vietnamese typed without diacritics
        and RUDE.isdisjoint(_WORD.findall(s.lower()))
        and not _ADULT.search(s)
    )


def skeleton(s: str) -> str:
    """The sentence without names and numbers: equal for sentences made from one template."""
    return re.sub(r"(?:# ?)+", "# ", re.sub(rf"\b[{_UPPER}0-9][^\s,;:]*", "#", s))


def drop_templates(sentences: list[tuple[str, str]], most: int = 2) -> list[tuple[str, str]]:
    """Keep only a few sentences of each template; its first words are enough to recognize it."""
    seen, out = Counter(), []
    for ref, s in sentences:
        whole = skeleton(s)
        start = " ".join(whole.split()[:7])
        seen.update({whole, start})
        if seen[whole] <= most and seen[start] <= 4 * most:
            out.append((ref, s))
    return out


def word_runs(s: str) -> Iterator[list[str]]:
    """Unbroken runs of ordinary words: punctuation, names and numbers end a run."""
    run: list[str] = []
    for token in _TOKEN.findall(s[:1].lower() + s[1:]):
        if token.islower():
            run.append(token)
        else:
            yield run
            run = []
    yield run


@lru_cache(maxsize=None)
def without_marks(word: str) -> str:
    parts = unicodedata.normalize("NFD", word.replace("đ", "d"))
    return "".join(c for c in parts if not unicodedata.combining(c))


@dataclass
class Counts:
    """How often words and pairs of neighbours occur in all the prose of the sources."""
    docs: Counter = field(default_factory=Counter)  # documents that contain a word
    words: Counter = field(default_factory=Counter)
    pairs: Counter = field(default_factory=Counter)
    variants: defaultdict = field(default_factory=lambda: defaultdict(list))  # "do": do, độ, đỏ...

    def add(self, text: str, sentences: Iterable[str]) -> None:
        self.docs.update(set(_WORD.findall(text.lower())))
        for s in sentences:
            for run in word_runs(s):
                self.words.update(run)
                self.pairs.update(zip(run, run[1:]))

    def finish(self) -> None:
        for word, k in self.words.items():
            if k >= 100:
                self.variants[without_marks(word)].append(word)

    def has_typo(self, s: str) -> bool:
        """Some word fits its neighbours far better with other marks: "tốc dộ của" -> "độ"."""
        for run in word_runs(s):
            for left, word, right in zip([None, *run], run, [*run[1:], None]):
                now = [self.pairs[p] for p in ((left, word), (word, right)) if None not in p]
                if not now or min(now) >= 300:
                    continue
                for other in self.variants[without_marks(word)]:
                    then = [self.pairs[p] for p in ((left, other), (other, right)) if None not in p]
                    gains = [x / max(y, 1) for x, y in zip(then, now)]
                    if min(gains) >= 1 and prod(gains) >= (3000 if len(gains) == 2 else 300):
                        return True
        return False

    def weakest_link(self, s: str) -> int:
        """How often, elsewhere, the oddest word of the sentence has one of its neighbours.

        Close to zero for clumsy wording and typos, but also for rare words, so it is only a
        preference among sentences.
        """
        worst = 1000
        for run in word_runs(s):
            links = [self.pairs[pair] - 1 for pair in zip(run, run[1:])]
            if links:
                worst = min(worst, *(a + b for a, b in zip([0, *links], [*links, 0])))
        return worst


def read_held_out() -> dict[str, list[Row]]:
    splits: dict[str, list[Row]] = {"val": [], "test": []}
    for line in HELD_OUT.read_text(encoding="utf-8").splitlines():
        split, ref, text, *spoken = line.split("\t")
        splits[split].append((ref.split(":")[0], ref, text, *(spoken or [text])))
    return splits


def collect(cache: Path, n_practical: int, rng: random.Random, dropped: Counter
            ) -> tuple[list[Row], Counts]:
    """Rows of every source that pass the text filters, and the word counts."""
    counts = Counts()
    tatoeba = list(read_tatoeba(fetch(TATOEBA, cache)))
    for _, s in tatoeba:
        counts.add(s, [s])
    wikipedia, spare = [], []
    for title, text in read_articles(fetch(WIKIPEDIA, cache)):
        found = list(article_sentences(text))
        counts.add(text, found)
        good = [(f"wikipedia:{title}", s) for s in found
                if 6 <= len(s.split()) <= MAX_SYLL and is_prose(s)]
        dropped["wikipedia: length or not plain prose"] += len(found) - len(good)
        rng.shuffle(good)
        wikipedia += good[:PER_ARTICLE]
        spare += good[PER_ARTICLE:]
    counts.finish()

    # A few sentences of every article, and more for the words that would be too rare otherwise.
    rng.shuffle(spare)
    more: Counter = Counter()
    for ref, s in spare:
        rare = [w for w in set(_WORD.findall(s.lower())) if not w.isascii()
                and MIN_DOCS <= counts.docs[w] < 20 * MIN_DOCS and more[w] < 2 * MIN_SYLLABLE]
        if rare:
            more.update(rare)
            wikipedia.append((ref, s))
    rng.shuffle(wikipedia)

    kept = [x for x in tatoeba if is_prose(x[1])]
    dropped["tatoeba: not plain prose"] = len(tatoeba) - len(kept)
    kept += drop_templates(wikipedia)
    dropped["wikipedia: template"] = len(wikipedia) - sum(ref[0] == "w" for ref, _ in kept)
    rows = []
    for ref, s in kept:
        source = ref.split(":")[0]
        if any(counts.docs[w] < MIN_DOCS for w in _WORD.findall(s.lower())):
            dropped[f"{source}: rare word"] += 1
        elif counts.has_typo(s):
            dropped[f"{source}: probable typo"] += 1
        else:
            rows.append((source, ref, s, spell_numbers(s)))
    for template in TEMPLATES * (2 * n_practical // len(TEMPLATES) + 1):
        rows.append(("practical", template, *render(template, rng)))
    return rows, counts


# --- phonemes ------------------------------------------------------------------------------------


def read_aloud(pair: tuple[str, str]) -> tuple[str, str, str]:
    """(written, spoken) -> (norm, ipa, reason to drop the sentence or "")."""
    from vieneu_utils.phonemize_text import (
        normalize_to_chunks_v3_with_gaps,
        phonemize_text_with_emotions,
    )

    written, spoken = pair
    norm = normalize_vi(written)
    ipa = phonemize_vi(norm)
    if spoken != written and phonemize_vi(spoken).replace(",", "") != ipa.replace(",", ""):
        return norm, ipa, "number misread"
    if phonemize_vi(written) != ipa:
        return norm, ipa, "unstable reading"
    chunks, _ = normalize_to_chunks_v3_with_gaps(norm)
    if [phonemize_text_with_emotions(c) for c in chunks] != [ipa]:
        return norm, ipa, "teacher sees other phonemes"
    return norm, ipa, ""


@lru_cache(maxsize=None)
def parse_word(phones: str) -> tuple[Syllable | None, int]:
    """A phoneme word -> (Vietnamese syllable, 0) or (None, number of foreign syllables).

    (None, 0) means that the word is neither: glued syllables or a broken reading.
    """
    toks = [t for t in tokenize_ipa(phones) if t not in ";:,.!?—…ˈˌ"]
    tones = [i for i, t in enumerate(toks) if t in TONE_TOKENS]
    if not tones:
        return None, len(_FOREIGN_VOWELS.findall("".join(toks)))
    head, rime = toks[: tones[0]], toks[tones[0] + 1 :]
    glide = head.pop() if head and head[-1] == "w" else ""
    bad_rime = not 1 <= len(rime) <= 2 or (rime[1:] and rime[1][0] != "-")
    if len(tones) > 1 or len(head) > 1 or bad_rime:
        return None, 0
    return ("".join(head), glide, rime[0], "".join(rime[1:]), toks[tones[0]]), 0


def bare_words(norm: str) -> list[str]:
    return re.sub(r"</?en>|[,.!?]", "", norm).split()


def analyse(row: Row, norm: str, ipa: str, vocab: dict[str, int],
            docs: Counter | None = None) -> Line | str:
    """The finished line, or the reason to drop it. ``docs`` limits foreign words to common ones."""
    source, ref, text, _ = row
    words, phones = bare_words(norm), ipa.split()
    if not _NORM.fullmatch(re.sub(r"</?en>", "", norm)):
        return "malformed text"
    if tokens_to_ids(tokenize_ipa(ipa), vocab)[1]:
        return "unknown token"
    if len(words) != len(phones):
        return "word unknown to the phonemizer"  # it reads those in several pieces
    syllables, n_foreign = [], 0
    for word, phone in zip(words, phones):
        syllable, foreign = parse_word(phone)
        if syllable:
            syllables.append(syllable)
        elif not foreign:
            return "malformed phonemes"
        elif docs is not None and docs[word] < MIN_DOCS_FOREIGN:
            return "rare foreign word"
        n_foreign += foreign
    line = Line(text, source, ref, norm, ipa, syllables, n_foreign)
    if n_foreign > MAX_FOREIGN * line.n_syll:
        return "too foreign"
    return line if MIN_SYLL <= line.n_syll <= MAX_SYLL else "length"


@dataclass
class LineMaker:
    """Phonemizes rows in worker processes and keeps those that pass every check."""
    workers: ProcessPoolExecutor
    vocab: dict[str, int]
    counts: Counts
    dropped: Counter
    seen: set[str] = field(default_factory=set)

    def __call__(self, rows: list[Row]) -> list[Line]:
        lines = []
        results = self.workers.map(read_aloud, [row[2:] for row in rows], chunksize=400)
        for row, (norm, ipa, reason) in zip(rows, results):
            docs = self.counts.docs if row[0] in LENGTHS else None
            line = reason or analyse(row, norm, ipa, self.vocab, docs)
            same = " ".join(bare_words(norm))
            if not reason and same in self.seen:
                line = "duplicate"
            if isinstance(line, str):
                self.dropped[f"{row[0]}: {line}"] += 1
                continue
            self.seen.add(same)
            line.link = self.counts.weakest_link(line.text)
            lines.append(line)
        return lines


# --- selection -----------------------------------------------------------------------------------


def stratum(line: Line) -> tuple[str, tuple[int, int]] | None:
    bins = LENGTHS[line.source]
    return next(((line.source, b) for b in bins if b[0] <= line.n_syll <= b[1]), None)


def make_room(counts: dict[str, int]) -> Counter:
    """Sentences wanted per (source, length)."""
    room = Counter()
    for source, n in counts.items():
        for b, share in LENGTHS[source].items():
            room[source, b] = round(n * share)
        room[source, b] += n - sum(room[source, x] for x in LENGTHS[source])
    return room


def weight(line: Line) -> float:
    """Preference among sentences that are equally useful otherwise."""
    tones = Counter(s[4] for s in line.syllables)
    w = 5000 ** ((tones["<hoi>"] + 2 * tones["<nga>"]) / line.n_syll)  # the two rarest tones
    if line.link < 2:
        w *= 0.3
    if re.search(r"\b(?:Tom|Mary)\b", line.text):  # the names in every seventh Tatoeba sentence
        w *= 0.15
    if re.search(r"\d", line.text):  # numbers come from the practical sentences
        w *= 0.3
    return w


def cover(pool: list[Line], room: Counter, rng: random.Random) -> list[Line]:
    """Take sentences until every unit is seen as often as wanted.

    The rarest unit goes first, and sentences that help the most units are preferred.
    """
    holders = defaultdict(list)
    for line in pool:
        for unit in line.units:
            holders[unit].append(line)
    have, chosen = Counter(), {}
    for unit in sorted(holders, key=lambda u: (len(holders[u]), u)):
        lines = [x for x in holders[unit] if id(x) not in chosen]
        lines = rng.sample(lines, min(len(lines), 4 * wanted(unit)))
        lines.sort(key=lambda x: -weight(x) * sum(have[u] < wanted(u) for u in x.units) / x.n_syll)
        for line in lines:
            if have[unit] >= wanted(unit):
                break
            if room[stratum(line)] > 0:
                room[stratum(line)] -= 1
                chosen[id(line)] = line
                have.update(line.units)
    return list(chosen.values())


def fill(pool: list[Line], room: Counter, rng: random.Random) -> list[Line]:
    """Weighted random sentences for the room that is left."""
    draws = [(rng.random() ** (1 / weight(x)), i) for i, x in enumerate(pool)]
    out, rest = [], []
    for _, i in sorted(draws, reverse=True):
        key = stratum(pool[i])
        (out if room[key] > 0 else rest).append(pool[i])
        room[key] -= room[key] > 0
    # Where a length ran out, take other lengths of the same source.
    for (source, _), n in room.items():
        extra = [x for x in rest if x.source == source][:n]
        out += extra
        taken = {id(x) for x in extra}
        rest = [x for x in rest if id(x) not in taken]
    room.clear()
    return out


def without_near_duplicates(pool: list[Line], held_out: list[Line], cutoff: int = 70) -> list[Line]:
    from rapidfuzz import fuzz, process

    scores = process.cdist(
        [" ".join(bare_words(x.norm)) for x in held_out],
        [" ".join(bare_words(x.norm)) for x in pool],
        scorer=fuzz.ratio, score_cutoff=cutoff, workers=4,
    )
    return [line for line, worst in zip(pool, scores.max(axis=0)) if worst == 0]


# --- coverage lines ------------------------------------------------------------------------------


def word_table(lines: Iterable[Line], docs: Counter) -> dict[str, Syllable]:
    """{word: syllable} of the Vietnamese words in the text, the commonest first."""
    table = {}
    for line in lines:
        for word, phone in zip(bare_words(line.norm), line.ipa.split()):
            syllable = parse_word(phone)[0]
            # A tone without a mark is a guess for a foreign word: "op" is read like "ốp".
            if syllable and word not in RUDE and (syllable[4] == "<ngang>" or not word.isascii()):
                table[word] = syllable
    return {w: table[w] for w in sorted(table, key=lambda w: (-docs[w], w))}


def contrast_sentences(table: dict[str, Syllable], rng: random.Random) -> list[str]:
    """Sentences with two or three words that differ in the tone or in the last consonant."""
    tones, finals = defaultdict(dict), defaultdict(dict)
    for word, (onset, glide, nucleus, coda, tone) in table.items():
        if tone.endswith("_nhap>"):  # "mát, mạc, mạt"
            finals[onset, glide, nucleus].setdefault((coda, tone), word)
            continue
        tones[onset, glide, nucleus, coda].setdefault(tone, word)
        if coda in ("-m", "-n", "-ŋ", "-ɲ"):  # "lam, lan, lang"
            finals[onset, glide, nucleus, tone].setdefault(coda, word)
    out = []
    for _, group in [*sorted(tones.items()), *sorted(finals.items())]:
        words = rng.sample(list(group.values()), len(group))
        for some in (words[:3], words[3:6]) if len(words) >= 3 else ():
            if len(some) >= 2:
                carrier = rng.choice([c for c in CARRIERS if c.count("{}") == len(some)])
                out.append(carrier.format(*some))
    return out


def rare_phrases(table: dict[str, Syllable], seen: Counter, counts: Counts) -> list[str]:
    """For each rare syllable the two-word phrase that is most typical of it, the rarest first."""
    commonest: Counter = Counter()  # of all pairs with the same letters
    for (a, b), k in counts.pairs.items():
        letters = without_marks(a), without_marks(b)
        commonest[letters] = max(commonest[letters], k)
    best: dict[Syllable, tuple[float, str]] = {}
    for (a, b), k in counts.pairs.items():
        if k < 3 or a == b or a not in table or b not in table:
            continue
        if commonest[without_marks(a), without_marks(b)] > 10 * k:  # "hinh tron" for "hình tròn"
            continue
        score = k * k / (counts.words[a] * counts.words[b])
        for syllable in (table[a], table[b]):
            if score > 1e-4 and seen[syllable] < 10 * MIN_SYLLABLE:
                best[syllable] = max(best.get(syllable, (0.0, "")), (score, f"{a} {b}"))
    return list(dict.fromkeys(best[s][1] for s in sorted(best, key=lambda s: (seen[s], s))))


def lists_of_four(phrases: list[str], n: int, rng: random.Random) -> list[str]:
    """``n`` lines of four phrases that use every phrase equally often."""
    deck: list[str] = []
    while len(deck) < 4 * n:
        deck += rng.sample(phrases, len(phrases) // 4 * 4)
    lines = [", ".join(deck[i : i + 4]) + "." for i in range(0, 4 * n, 4)]
    return [x[0].upper() + x[1:] for x in lines]


def coverage_texts(pool: list[Line], counts: Counts, n: int, rng: random.Random) -> list[str]:
    table = word_table(pool, counts.docs)
    seen = Counter(s for x in pool for s in x.syllables)
    by_hand = [x.strip() for x in RARE_PHRASES.replace("\n", " ").split(",")]
    texts = lists_of_four(by_hand, round(0.3 * n), rng)
    texts += lists_of_four(rare_phrases(table, seen, counts)[:n], round(0.3 * n), rng)
    contrasts = contrast_sentences(table, rng)
    return texts + rng.sample(contrasts, min(len(contrasts), n - len(texts)))


# --- order and statistics ------------------------------------------------------------------------


def balanced_order(lines: list[Line], rng: random.Random, parts: int) -> list[Line]:
    """Order the lines so that every prefix and every ``parts``-th line is a balanced sample.

    The voices take turns, so a part is what one voice reads. Each group (source, length) is
    dealt to the parts like cards and spread evenly over them. Lines with the same rare
    syllable lie together in the pack, so they go to different voices.
    """
    count = Counter(u for x in lines for u in x.units)
    groups = defaultdict(list)
    for line in lines:
        groups[line.source, line.n_syll // 5].append(line)
    decks: list[list] = [[] for _ in range(parts)]
    dealt = 0
    for key in sorted(groups):
        pack = sorted(groups[key], key=lambda x: min((count[u], u) for u in x.units))
        for k, deck in enumerate(decks):
            hand = pack[(k - dealt) % parts :: parts]
            rng.shuffle(hand)
            deck += [((i + rng.random()) / len(hand), len(deck) + i, x) for i, x in enumerate(hand)]
        dealt += len(pack)
    decks = [[line for *_, line in sorted(deck)] for deck in decks]
    return [decks[i % parts][i // parts] for i in range(len(lines))]


def seconds(line: Line) -> float:
    """Expected audio length, from a fit on 384 clips of the teacher."""
    inner = line.norm[:-1]
    stops = sum(inner.count(c) for c in ".?!")
    return 0.1 + 0.203 * line.n_syll + 0.2 * inner.count(",") + 0.32 * stops


def summary(lines: list[Line]) -> dict:
    n = len(lines)
    sources = Counter(x.source for x in lines)
    tones = Counter(s[4] for x in lines for s in x.syllables)
    return {
        "lines": n,
        "expected_hours": round(sum(map(seconds, lines)) / 3600, 2),
        "sources": {k: round(v / n, 4) for k, v in sorted(sources.items())},
        "mean_syllables": round(sum(x.n_syll for x in lines) / n, 2),
        "share_3_to_8": round(sum(x.n_syll <= 8 for x in lines) / n, 4),
        "share_23_to_28": round(sum(x.n_syll >= 23 for x in lines) / n, 4),
        "tones": {t: round(tones[t] / max(tones.total(), 1), 4) for t in TONE_TOKENS},
    }


def onsets(lines: list[Line]) -> dict:
    """In how many lines each initial consonant occurs, and its commonest words."""
    count, words = Counter(), defaultdict(Counter)
    for line in lines:
        heads = [(parse_word(p)[0], w) for w, p in zip(bare_words(line.norm), line.ipa.split())]
        count.update({s[0] for s, _ in heads if s})
        for s, w in heads:
            if s:
                words[s[0]][w] += 1
    return {o or "none": {"lines": n, "words": dict(words[o].most_common(6))}
            for o, n in sorted(count.items(), key=lambda x: (x[1], x[0]))}


def coverage(lines: list[Line], attested: Iterable[tuple[str, ...]]) -> dict:
    """How often the syllables and tone x rime pairs of the sources occur in the chosen lines."""
    have = Counter(u for x in lines for s in x.syllables for u in (s, s[1:]))
    out = {}
    for name, size in (("syllables", 5), ("tone_x_rime", 4)):
        counts = {u: have[u] for u in attested if len(u) == size}
        out[name] = {"attested": len(counts), "in_train": sum(len(u) == size for u in have)}
        for k in (1, 4, 12, 60):
            out[name][f"attested_at_least_{k}"] = sum(c >= k for c in counts.values())
        out[name]["missing"] = sorted(" ".join(filter(None, u)) for u, c in counts.items() if not c)
    return out


# --- main ----------------------------------------------------------------------------------------


def write(path: Path, text: str) -> None:
    """Replace a file in one step, because other jobs may still use the old one."""
    part = path.with_suffix(".part")
    part.write_text(text, encoding="utf-8", newline="\n")
    part.replace(path)


def conversation_rows(n_voices: int) -> list[dict]:
    """Short replies for dialogue ("Dạ.", "Được rồi."), each read by every voice.

    The other sources have nothing under three syllables. These rows go to the end of the
    train split, one per voice in turn, so that all rows before them keep their voices.
    """
    rows = []
    for i, text in enumerate(CONVERSATION.read_text(encoding="utf-8").split("\n")):
        if not text:
            continue
        norm = normalize_vi(text)
        ipa = phonemize_vi(norm)
        n_syll = sum(t in TONE_TOKENS for t in tokenize_ipa(ipa))
        rows += [{"id": f"conv_{i:03d}{chr(97 + k)}", "text": text, "norm": norm, "ipa": ipa,
                  "n_syll": n_syll, "source": "conversation", "split": "train"} for k in range(n_voices)]
    return rows


def save(out: Path, splits: dict[str, list[Line]], extra: list[dict] = ()) -> None:
    numbers, corpus, refs = Counter(), [], []
    for split in ("train", "val", "test"):
        for x in splits[split]:
            numbers[x.source] += 1
            row = {"id": f"{x.source[:4]}_{numbers[x.source]:05d}", "text": x.text, "norm": x.norm,
                   "ipa": x.ipa, "n_syll": x.n_syll, "source": x.source, "split": split}
            corpus.append(json.dumps(row, ensure_ascii=False) + "\n")
            if x.source in LENGTHS:  # for the attribution that both licences ask for
                refs.append(f"{row['id']}\t{x.ref}\n")
    corpus += [json.dumps(row, ensure_ascii=False) + "\n" for row in extra]
    write(out / "corpus.jsonl", "".join(corpus))
    write(out / "refs.tsv", "".join(refs))


def build(args: argparse.Namespace) -> None:
    from training.hub import get_vocab_path

    out = args.out / "corpus"
    out.mkdir(parents=True, exist_ok=True)
    vocab = build_vi_vocab(json.loads(Path(get_vocab_path()).read_text(encoding="utf-8")))
    write(args.out / "vocab.json", json.dumps(vocab, ensure_ascii=False, indent=0))

    rng, dropped = random.Random(args.seed), Counter()
    n = {source: round(args.train * share) for source, share in TRAIN_SHARE.items()}
    rows, counts = collect(args.out / "cache", n["practical"], rng, dropped)
    with ProcessPoolExecutor(args.workers) as workers:
        make_lines = LineMaker(workers, vocab, counts, dropped)
        splits = {}
        for split, held_out in read_held_out().items():
            splits[split] = make_lines(held_out)
            if len(splits[split]) < len(held_out):
                raise SystemExit(f"{split} sentences in {HELD_OUT.name} are misread: {dropped}")
        lines = make_lines(rows)
        pool = [x for x in lines if x.source in LENGTHS and stratum(x)]
        pool_summary = summary(pool)
        attested = {u for x in pool for s in x.syllables for u in (s, s[1:])}
        held_out = splits["val"] + splits["test"]
        pool = without_near_duplicates(pool, held_out)
        practical = [x for x in lines if x.source == "practical"]
        practical = without_near_duplicates(practical, held_out)

        texts = coverage_texts(pool, counts, n["coverage"], rng)
        train = make_lines([("coverage", "", t, t) for t in texts]) + practical[: n["practical"]]

    # The rest comes from the real sources: rare units first, then weighted random sentences.
    n["wikipedia"] = args.train - len(train) - n["tatoeba"]
    room = make_room({source: n[source] for source in LENGTHS})
    rare = cover(pool, room, rng)
    taken = {id(x) for x in rare}
    train += rare + fill([x for x in pool if id(x) not in taken], room, rng)
    n_voices = len(json.loads(VOICES.read_text(encoding="utf-8")))
    splits["train"] = train = balanced_order(train, rng, n_voices)
    save(out, splits, conversation_rows(n_voices))

    stats = {
        "seed": args.seed,
        "dropped": dict(dropped.most_common()),
        "pool": pool_summary,
        "chosen_for_rare_units": len(rare),
        "splits": {k: summary(v) for k, v in splits.items()},
        "length_histogram": dict(sorted(Counter(x.n_syll for x in train).items())),
        "questions": sum(x.norm[-1] == "?" for x in train),
        "exclamations": sum(x.norm[-1] == "!" for x in train),
        "with_foreign_words": sum(x.n_foreign > 0 for x in train),
        "with_digits": sum(bool(re.search(r"\d", x.text)) for x in train),
        "onsets": onsets(train),
        "coverage": coverage(train, attested),
        "balance": {
            **{f"first_{k}": summary(train[:k]) for k in (10000, 20000) if k < len(train)},
            **{f"voice_{k}": summary(train[k::n_voices]) for k in range(n_voices)},
        },
    }
    write(out / "corpus_stats.json", json.dumps(stats, ensure_ascii=False, indent=1))
    shown = {k: v for k, v in stats.items() if k not in ("balance", "coverage", "onsets")}
    print(json.dumps(shown, ensure_ascii=False, indent=1))


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--out", type=Path, default=Path("runs/vi"), help="run directory")
    ap.add_argument("--train", type=int, default=30000, help="number of training sentences")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--workers", type=int, default=4)
    build(ap.parse_args(argv))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
