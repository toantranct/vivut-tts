"""From words such as "Speak in a cheerful tone" or "giọng buồn, đọc chậm" to a mood and a speed.

The rules are simple, so that anybody can foresee what happens:

1. The word of the table below that comes first in the text decides on the mood. No word: no mood.
2. A word does not count within three words after a "no" ("not sad", "đừng buồn", "less angry").
3. Slow and fast change the speed: slow x 0.85, very slow x 0.7, fast x 1.2, very fast x 1.4.

Everything else, such as accents, ages or whispering, is beyond this voice and changes nothing. The header
"x-vivut-mood" of every answer tells which mood was chosen.
"""

from __future__ import annotations

import re
import unicodedata
from bisect import bisect_right
from typing import NamedTuple

# English words as regular expressions of whole words, Vietnamese ones as they are.
MOODS = {
    "vui": (
        r"cheer\w*|happ(?:y|ily|iness)|joy\w*|excit\w*|enthusias\w*|energetic\w*|upbeat|playful\w*|lively|positive\w*"
        r"|delight\w*|fun|laugh\w*|smil\w*|bubbly|merr(?:y|ily)|elated|gleeful\w*|amused",
        "vui|vui vẻ|vui tươi|hào hứng|phấn khởi|phấn khích|tươi tắn|tươi vui|hớn hở|sôi nổi|nhí nhảnh|tích cực|háo hức|buồn cười|hài hước",
    ),
    "an-can": (
        r"caring\w*|warm\w*|gentl[ey]\w*|kind(?:ly|ness)?(?! of)|soft\w*|sooth\w*|calm\w*|friendl\w*|compassion\w*|empath\w*"
        r"|sympath\w*|tender\w*|reassur\w*|comfort\w*|loving\w*|relax\w*|patient\w*",
        "ân cần|ấm áp|dịu dàng|nhẹ nhàng|thân thiện|trìu mến|quan tâm|an ủi|êm ái|từ tốn|điềm đạm|bình tĩnh|chăm sóc|cảm thông|đồng cảm",
    ),
    "buon": (
        r"sad(?:ly|ness|der)?|sorrow\w*|mourn\w*|melanchol\w*|gloom\w*|somb(?:er|re)\w*|depress\w*|heartbroken|tearful\w*"
        r"|cry|crying|griev\w*|grief|disappoint\w*|lonel\w*|unhapp\w*|apologetic\w*|regret\w*",
        "buồn|buồn bã|buồn rầu|u sầu|đau khổ|đau buồn|sầu thảm|nghẹn ngào|thất vọng|ủ rũ|cô đơn|tiếc nuối|hối lỗi|xin lỗi",
    ),
    "ngac-nhien": (
        r"surpris\w*|amaz\w*|astonish\w*|shock\w*|stunned|startl\w*|disbelief|incredulous\w*",
        "ngạc nhiên|bất ngờ|kinh ngạc|sửng sốt|sốc|ngỡ ngàng",
    ),
    "gap": (
        r"urgen\w*|hurr(?:y|ied|iedly)|rush\w*|hast[ey]\w*|panick\w*|breathless\w*|alarm\w*",
        "gấp|gấp gáp|khẩn cấp|khẩn trương|vội|vội vàng|vội vã|hối hả|cấp bách",
    ),
    "buc": (
        r"ang(?:ry|rily|er)|annoy\w*|irritat\w*|frustrat\w*|furious\w*|mad|grump\w*|outrag\w*|resent\w*",
        "bực|bực bội|bực mình|bực tức|tức giận|giận|giận dữ|cáu|cáu kỉnh|gắt|gắt gỏng|khó chịu",
    ),
}
_SPEEDS = (
    (r"slow(?:ly|er)?|unhurried\w*", "chậm|chậm rãi|thong thả|từ từ", 0.85, 0.7),
    (r"fast(?:er)?|quick(?:ly|er)?|rapid(?:ly)?|brisk(?:ly)?", "nhanh|nhanh nhẹn|liến thoắng", 1.2, 1.4),
)
# These hide the word in them: "vui lòng" is "please", "gấp đôi" is "twice", "buồn ngủ" is "sleepy".
_NOT_MEANT = re.compile(r"\b(?:vui lòng|gấp (?:đôi|ba|bốn|nhiều)|buồn ngủ|warm[- ]?up)\b")
_NO = frozenset("not never no without less avoid stop nor không đừng chớ bớt chẳng tránh chưa".split())
_NO_T = frozenset("isn don doesn aren".split())  # "isn't" is "isn t" here
_VERY = frozenset("very really extremely super so much rất thật cực".split())


class Manner(NamedTuple):
    mood: str = ""  # one of our ids, "" for the normal voice
    speed: float = 1.0


def _finder(english: str, vietnamese: str) -> re.Pattern[str]:
    words = sorted(vietnamese.split("|"), key=len, reverse=True)  # the longest first
    return re.compile(rf"\b(?:{english}|{'|'.join(words)})\b")


_FIND = {mood: _finder(*words) for mood, words in MOODS.items()}
_FIND_SPEED = [(_finder(english, vietnamese), much, more) for english, vietnamese, much, more in _SPEEDS]


def _before(words: list[str], at: int) -> tuple[bool, bool]:
    """Whether a "no" and whether a "very" stands before the word with this number."""
    very = 0
    if at and words[at - 1] in _VERY:
        very = 1
    elif words[max(at - 2, 0) : at] == ["cực", "kỳ"]:
        very = 2
    for i in range(at - very - 1, max(at - very - 4, -1), -1):
        if words[i] == "|":
            break
        if words[i] in _NO or words[i] == "t" and i and words[i - 1] in _NO_T:
            return True, bool(very)
    return False, bool(very)


def understand(words: str) -> Manner:
    """What an instruction in English or Vietnamese asks for, by the rules above."""
    text = unicodedata.normalize("NFC", words[:4096]).lower()
    # One mark between two sentences, so that a "no" does not reach into the next one.
    text = re.sub(r"[.,;:!?|\n]+", " | ", text)
    text = _NOT_MEANT.sub(" | ", re.sub(r"[^\w|]+", " ", text))
    starts, said = [m.start() for m in re.finditer(r"\S+", text)], text.split()

    def meant(find: re.Pattern[str]) -> tuple[int, bool] | None:
        """Where the first of these words is that counts, and whether it is "very" much so."""
        for m in find.finditer(text):
            no, very = _before(said, bisect_right(starts, m.start()) - 1)
            if not no:
                return m.start(), very
        return None

    found = [(first[0], mood) for mood, find in _FIND.items() if (first := meant(find))]
    speed = 1.0
    for find, much, more in _FIND_SPEED:
        if first := meant(find):
            speed = more if first[1] else much
            break
    return Manner(min(found)[1] if found else "", speed)
