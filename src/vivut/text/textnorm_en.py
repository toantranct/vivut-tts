"""English text frontend: everything that is not a plain word, written out as American English says it.

``normalize_en`` takes a clause or some sentences (a Vietnamese name may be in it) and returns the
same text with numbers, dates, money, units, abbreviations, addresses and symbols in words. Spelled
letters are single capitals ("G P T"). Punctuation that makes a pause stays, emoji are dropped.

The rules run in a fixed order, the most specific first. Every run of characters without a space is
cut at ``MAX_RUN``, which keeps each regular expression linear in the length of the text.
"""
from __future__ import annotations

import re
import unicodedata

MAX_RUN = 64

_ONES = ("zero one two three four five six seven eight nine ten eleven twelve thirteen fourteen "
         "fifteen sixteen seventeen eighteen nineteen").split()
_TENS = "_ _ twenty thirty forty fifty sixty seventy eighty ninety".split()
_SCALES = ((10**12, "trillion"), (10**9, "billion"), (10**6, "million"), (1000, "thousand"))
_IRREGULAR = {"one": "first", "two": "second", "three": "third", "five": "fifth", "eight": "eighth",
              "nine": "ninth", "twelve": "twelfth"}

_MONTHS = ("January February March April May June July August September October November "
           "December").split()
_MONTH_OF = {m[:3]: m for m in _MONTHS} | {m: m for m in _MONTHS} | {"Sept": "September"}
_MONTH = "(?:" + "|".join(sorted(_MONTH_OF, key=len, reverse=True)) + ")"

# all-capital words that are said as words; the others of 2 to 5 letters are spelled
_SAID = set("""NASA NATO UNESCO UNICEF AIDS RAM ROM SIM PIN GIF COVID SARS OPEC ASEAN LASER RADAR SCUBA
NASDAQ IKEA SWAT FIFA UEFA NASCAR YOLO FOMO SEAL SWOT CAPTCHA WIFI LAN WAN SAT MERS IELTS TOEFL TOEIC""".split())
# words that people write in capitals for emphasis
_EMPHASIS = set("""A I AM AN AS AT BE BY DO GO HE IF IN IS IT ME MY NO OF ON OR SO UP WE ALL AND ANY ARE BIG
BUT CAN DAY END FOR GET HAS HOT HOW NEW NOT NOW OFF ONE OUT THE TWO WAS WAY WHO WHY YES YOU BEST CALL COME
DONE DOWN EVER FREE FROM GOOD HAVE HELP HERE JUST LOVE MORE MUST NEED ONLY OPEN OVER SALE SAVE STOP THAT
THIS VERY WAIT WANT WHAT WHEN WILL WITH YOUR AFTER AGAIN ALERT CLOSE ENTER GREAT HELLO NEVER PLEASE
TODAY SORRY THANK WORLD""".split())

# unit -> (singular, plural); matched only after a number
_UNITS = {
    "km/h": ("kilometer per hour", "kilometers per hour"), "km/s": ("kilometer per second", "kilometers per second"),
    "m/s": ("meter per second", "meters per second"), "mph": ("mile per hour", "miles per hour"),
    "km2": ("square kilometer", "square kilometers"), "m2": ("square meter", "square meters"),
    "m3": ("cubic meter", "cubic meters"), "km": ("kilometer", "kilometers"),
    "cm": ("centimeter", "centimeters"), "mm": ("millimeter", "millimeters"), "m": ("meter", "meters"),
    "kg": ("kilogram", "kilograms"), "mg": ("milligram", "milligrams"), "g": ("gram", "grams"),
    "lbs": ("pound", "pounds"), "lb": ("pound", "pounds"), "oz": ("ounce", "ounces"), "ft": ("foot", "feet"),
    "ml": ("milliliter", "milliliters"), "mL": ("milliliter", "milliliters"), "L": ("liter", "liters"),
    "°C": ("degree Celsius", "degrees Celsius"), "°F": ("degree Fahrenheit", "degrees Fahrenheit"),
    "°": ("degree", "degrees"), "%": ("percent", "percent"),
    "KB": ("kilobyte", "kilobytes"), "MB": ("megabyte", "megabytes"), "GB": ("gigabyte", "gigabytes"),
    "TB": ("terabyte", "terabytes"), "Mbps": ("megabit per second", "megabits per second"),
    "Gbps": ("gigabit per second", "gigabits per second"), "kbps": ("kilobit per second", "kilobits per second"),
    "Hz": ("hertz", "hertz"), "kHz": ("kilohertz", "kilohertz"), "MHz": ("megahertz", "megahertz"),
    "GHz": ("gigahertz", "gigahertz"), "kW": ("kilowatt", "kilowatts"), "kWh": ("kilowatt hour", "kilowatt hours"),
    "mAh": ("milliamp hour", "milliamp hours"), "ms": ("millisecond", "milliseconds"),
    "secs": ("second", "seconds"), "sec": ("second", "seconds"), "s": ("second", "seconds"),
    "mins": ("minute", "minutes"), "min": ("minute", "minutes"),
    "hrs": ("hour", "hours"), "hr": ("hour", "hours"), "h": ("hour", "hours"),
}
_UNIT = "|".join(re.escape(u) for u in sorted(_UNITS, key=len, reverse=True))

# (one, many, hundredth, hundredths)
_DOLLAR = ("dollar", "dollars", "cent", "cents")
_POUND = ("pound", "pounds", "penny", "pence")
_EURO = ("euro", "euros", "cent", "cents")
_DONG = ("Vietnamese dong", "Vietnamese dong", "", "")
_MONEY = {"$": _DOLLAR, "USD": _DOLLAR, "£": _POUND, "GBP": _POUND, "€": _EURO, "EUR": _EURO,
          "₫": _DONG, "VND": _DONG, "VNĐ": _DONG, "¥": ("yen", "yen", "", "")}
_MAGNITUDE = {"k": "thousand", "K": "thousand", "m": "million", "M": "million", "bn": "billion",
              "B": "billion", "thousand": "thousand", "million": "million", "billion": "billion",
              "trillion": "trillion"}
_NUM = r"\d{1,3}(?:,\d{3})+(?:\.\d+)?|\d+(?:\.\d+)?"
_MAG = r"(?:\s?(?:thousand|million|billion|trillion)\b|(?:bn|[kKmMB])(?![^\W_]))?"
_CODE = r"(?:USD|GBP|EUR|VNĐ|VND)"

# counted things: a number before them is no year
_COUNTED = set("""people children men women feet students users words times pages miles meters units items copies
votes cases employees homes cars dollars euros points steps calories members subscribers followers views
downloads jobs seats tickets books houses families workers residents soldiers files rows records orders
shares products customers patients pieces boxes bottles kilometers pounds yards acres person""".split())
_YEAR_CUE = set("""in since by from until till of year during before after circa around early late mid summer
winter spring fall autumn class""".split()) | {m.lower() for m in _MONTHS}

_TLD = r"(?:com|org|net|edu|gov|vn|io|ai|co|uk|us|info|app|dev|me|biz)"
_EXTENSION = r"(?:pdf|docx?|xlsx?|pptx?|txt|csv|jpe?g|png|gif|mp3|mp4|zip|html?|json|py|js|exe|apk)"


def _cardinal(n: int) -> str:
    if n < 20:
        return _ONES[n]
    if n < 100:
        return _TENS[n // 10] + (f" {_ONES[n % 10]}" if n % 10 else "")
    if n < 1000:
        return f"{_ONES[n // 100]} hundred" + (f" {_cardinal(n % 100)}" if n % 100 else "")
    for size, name in _SCALES:
        if n >= size:
            return f"{_cardinal(n // size)} {name}" + (f" {_cardinal(n % size)}" if n % size else "")
    return ""  # unreachable


def _digits(s: str) -> str:
    """Digit by digit, long strings in groups with a short pause."""
    s = re.sub(r"\D", "", s)
    size = 3 if len(s) % 4 else 4
    groups = [s[i:i + size] for i in range(0, len(s), size)] if len(s) > 4 else [s]
    if len(groups) > 1 and len(groups[-1]) == 1:
        groups[-2:] = [groups[-2] + groups[-1]]
    return ", ".join(" ".join(_ONES[int(d)] for d in g) for g in groups)


def _number(s: str) -> str:
    """"1,250", "3.05", "0912" in words."""
    whole, dot, frac = s.partition(".")
    plain = whole.replace(",", "")
    if len(plain) > 15 or (len(plain) > 1 and plain[0] == "0"):
        words = _digits(plain)
    elif "," not in whole and not dot and len(plain) > 7 and not plain.endswith("000"):
        words = _digits(plain)
    else:
        words = _cardinal(int(plain or 0))
    if frac:
        words += " point " + " ".join(_ONES[int(d)] for d in frac)
    return words


def _ordinal(n: int) -> str:
    head, _, last = _cardinal(n).rpartition(" ")
    if last in _IRREGULAR:
        last = _IRREGULAR[last]
    elif last.endswith("y"):
        last = last[:-1] + "ieth"
    else:
        last += "th"
    return f"{head} {last}".strip()


def _paired(s: str) -> str:
    """Room, flight and model numbers: "215" -> "two fifteen", "305" -> "three oh five"."""
    if len(s) > 4:
        return _digits(s)
    if len(s) < 3 or s[0] == "0" or s.endswith("00"):
        return _number(s)
    head, tail = int(s[:-2]), int(s[-2:])
    return f"{_cardinal(head)} {'oh ' if tail < 10 else ''}{_cardinal(tail)}"


def _year(n: int) -> str:
    if 2000 <= n < 2010 or n % 1000 == 0:
        return _cardinal(n)
    head, tail = divmod(n, 100)
    if not tail:
        return f"{_cardinal(head)} hundred"
    return f"{_cardinal(head)} {'oh ' if tail < 10 else ''}{_cardinal(tail)}"


def _plural(words: str) -> str:
    if words.endswith("y"):
        return words[:-1] + "ies"
    return words + ("es" if words.endswith("x") else "s")


def _spell(s: str) -> str:
    return " ".join(s.upper())


def _sentence_end(m: re.Match) -> str:
    """The full stop of an abbreviation that also ends the sentence."""
    rest = m.string[m.end():m.end() + 3].lstrip(" \"'”)")
    return "." if m[0].endswith(".") and (not rest or rest[0].isupper()) else ""


# ---------------------------------------------------------------- cleaning

def _clean(text: str) -> str:
    """One form for quotes, digits and spaces; emoji and unknown signs out."""
    text = unicodedata.normalize("NFC", text)
    text = text.translate({0x2019: "'", 0x2018: "'", 0x02BC: "'", 0x2212: "-", 0x2010: "-", 0x2011: "-",
                           0x00BD: " 1/2", 0x00BC: " 1/4", 0x00BE: " 3/4", 0x00B2: "2", 0x00B3: "3",
                           0x2103: "°C", 0x2109: "°F", 0x00BA: "°", 0x2264: " at most ", 0x2265: " at least "})
    out = []
    for c in text:
        kind = unicodedata.category(c)
        if c.isspace():
            out.append(" ")
        elif kind[0] in "LM":
            out.append(c if not 0xFE00 <= ord(c) <= 0xFE0F else "")
        elif kind == "Nd":
            out.append(str(unicodedata.digit(c)))
        elif c in ",.?!;:…—–\"“”'-$£€₫¥%°&+=/@#~*×÷<>()[]_":
            out.append(c)
        elif kind != "Cf":
            out.append(" ")
    text = " ".join("".join(out).split())
    return re.sub(r"\S{%d}(?=\S)" % MAX_RUN, lambda m: m[0] + " ", text)


# ---------------------------------------------------------------- addresses

def _address(s: str) -> str:
    names = {".": "dot", "@": "at", "/": "slash", "-": "dash", "_": "underscore", "+": "plus",
             "#": "hash", "=": "equals", "&": "and", "?": "question mark", "%": "percent", "~": "tilde"}
    out = []
    for part in re.findall(r"[^\W\d_]+|\d+|.", s):
        if part.isdigit():
            out.append(_number(part))
        elif part.isalpha():
            short = part.lower() in {"www", "vn", "uk", "io", "ai", "pdf", "csv", "html", "txt", "js"}
            out.append(_spell(part) if short or len(part) == 1 else part)
        else:
            out.append(names.get(part, ""))
    return " ".join(p for p in out if p)


def _addresses(text: str) -> str:
    def speak(m: re.Match) -> str:
        s = m[0].rstrip(".,?!:;")
        return _address(re.sub(r"^https?://|/$", "", s)) + m[0][len(s):]

    text = re.sub(r"(?<![\w.+-])[\w.+-]+@[\w-]+(?:\.[\w-]+)+", speak, text)
    text = re.sub(r"(?<!\w)(?:https?://|www\.)[^\s\"”<>()]+", speak, text)
    text = re.sub(r"(?<![\w.-])(?:[A-Za-z0-9-]+\.)+" + _TLD + r"(?![\w-])(?:/[\w./?=&%#-]*)?", speak, text)
    text = re.sub(r"(?<![\w.-])[\w-]+\." + _EXTENSION + r"(?![\w-])", speak, text)

    def tag(m: re.Match) -> str:
        words = re.sub(r"(?<=[a-z])(?=[A-Z])|(?<=[^\W\d_])(?=\d)|_", " ", m[1])
        return f"hashtag {words}"

    text = re.sub(r"(?<![\w&])#(?=\d*[^\W\d])(\w+)", tag, text)
    text = re.sub(r"#\s?(?=\d)", " number ", text)
    return re.sub(r"(?<![\w.])@(?=\w)", " at ", text)


# ---------------------------------------------------------------- abbreviations

_PLAIN = {"Mr": "Mister", "Mrs": "Missus", "Ms": "Miz", "Dr": "Doctor", "Prof": "Professor", "Jr": "Junior",
          "Sr": "Senior", "Mt": "Mount", "vs": "versus", "Vs": "versus", "etc": "et cetera",
          "approx": "approximately", "Approx": "Approximately", "dept": "department", "Dept": "Department",
          "Inc": "Incorporated", "Ltd": "Limited", "Co": "Company", "Corp": "Corporation", "Ave": "Avenue",
          "Blvd": "Boulevard", "Rd": "Road", "Gov": "Governor", "Gen": "General", "Sen": "Senator",
          "max": "maximum", "Max": "Maximum", "est": "estimated", "Est": "Established"}


def _abbreviations(text: str) -> str:
    text = re.sub(r"(?<![\w.])e\.\s?g\.", "for example", text, flags=re.I)
    text = re.sub(r"(?<![\w.])i\.\s?e\.", "that is", text, flags=re.I)
    text = re.sub(r"(?<![\w.])([ap])\.\s?m(?:\.|(?![\w]))",
                  lambda m: f"{m[1].upper()} M{_sentence_end(m)}", text, flags=re.I)
    text = re.sub(r"(?<!\w)Ph\.?\s?D(?:\.|(?!\w))", lambda m: "P H D" + _sentence_end(m), text)
    # U.S., U.K., J.K.
    text = re.sub(r"(?<![\w.])(?:[A-Z]\.){2,}(?!\w)",
                  lambda m: _spell(m[0].replace(".", "")) + _sentence_end(m), text)
    text = re.sub(r"(?<![\w.])p\.a\.", lambda m: "per annum" + _sentence_end(m), text)
    text = re.sub(r"(?<!\w)w/o(?!\w)", "without", text)
    text = re.sub(r"(?<!\w)w/(?=\s|\w)", "with ", text)
    text = re.sub(r"\b[Nn]o\.\s?(?=\d)", "number ", text)

    def saint_or_street(m: re.Match) -> str:
        before = m.string[max(0, m.start() - 30):m.start()].split()
        after = m.string[m.end():].lstrip()
        street = before and (before[-1][0].isupper() and before[-1][-1].isalpha()
                             and before[-1] not in ("In", "At", "The", "Visit", "Near", "To", "On")
                             or re.search(r"\d(?:st|nd|rd|th)$", before[-1]))
        if after[:1].isupper() and not street:
            return "Saint"
        return "Street" + _sentence_end(m)

    text = re.sub(r"\bSt\b\.?", saint_or_street, text)
    # "min." is minutes after a number (the units take it), minimum elsewhere
    text = re.sub(r"(?<![\d ])( ?)\b([Mm])in\.", lambda m: f"{m[1]}{m[2]}inimum", text)

    def plain(m: re.Match) -> str:
        word = _PLAIN[m[1]]
        titles = {"Mister", "Missus", "Miz", "Doctor", "Professor", "Mount", "versus", "Governor",
                  "General", "Senator", "approximately", "Approximately"}
        joined = re.match(r" (?:Ltd|Inc)\b", m.string[m.end():m.end() + 5])
        return word + ("" if word in titles or joined else _sentence_end(m))

    dotted = "|".join(_PLAIN)
    text = re.sub(rf"(?<![\w.])({dotted})\.", plain, text)
    text = re.sub(r"(?<![\w.])(Mr|Mrs|Ms|Dr|Prof)(?= [A-Z])", lambda m: _PLAIN[m[1]], text)
    text = re.sub(r"(?<![\w.])(vs|etc|approx)(?![\w.])", lambda m: _PLAIN[m[1]], text)
    return re.sub(rf"\b({_MONTH})\.(?=\s?\d)|\b(Jan|Feb|Aug|Sept|Sep|Oct|Nov|Dec)\.",
                  lambda m: _MONTH_OF[m[1] or m[2]] + ("" if m[1] else _sentence_end(m)), text)


# ---------------------------------------------------------------- dates and times

def _day(s: str) -> str:
    return _ordinal(int(s))


def _dates(text: str) -> str:
    day = r"(0?[1-9]|[12]\d|3[01])(?:st|nd|rd|th)?(?![\w/]|[.,:]\d)"
    year = r"(1[1-9]\d\d|20\d\d)(?![\w]|[.,]\d)"

    def numeric(y: str, mon: int, d: str) -> str:
        return f"{_MONTHS[mon - 1]} {_day(d)}, {_year(int(y))}"

    text = re.sub(r"(?<![\d/.-])(\d{4})-(0[1-9]|1[0-2])-(0[1-9]|[12]\d|3[01])(?![\d/-])",
                  lambda m: numeric(m[1], int(m[2]), m[3]), text)
    text = re.sub(r"(?<![\d/.-])(0?[1-9]|1[0-2])([/.-])(0?[1-9]|[12]\d|3[01])\2(\d{4})(?![\d/-])",
                  lambda m: numeric(m[4], int(m[1]), m[3]), text)
    # 31/12/2026 can only be day/month
    text = re.sub(r"(?<![\d/.-])(1[3-9]|2\d|3[01])/(0?[1-9]|1[0-2])/(\d{4})(?![\d/-])",
                  lambda m: numeric(m[3], int(m[2]), m[1]), text)

    def month_day(m: re.Match) -> str:
        out = f"{_MONTH_OF[m[1]]} {_day(m[2])}"
        if m[3]:
            out += f" to {_day(m[3])}"
        if m[4]:
            out += f", {_year(int(m[4]))}"
        return out

    text = re.sub(rf"\b({_MONTH}) {day}(?:\s?[–-]\s?{day})?(?:,? {year})?", month_day, text)

    def day_month(m: re.Match) -> str:
        the = "" if m.string[max(0, m.start() - 4):m.start()].lower() == "the " else "the "
        out = f"{the}{_day(m[1])} of {_MONTH_OF[m[2]]}"
        return out + (f", {_year(int(m[3]))}" if m[3] else "")

    text = re.sub(rf"(?<![\w.,:$/-]){day} (?:of )?({_MONTH})(?![a-z])(?:,? {year})?", day_month, text)
    return re.sub(rf"\b({_MONTH}),? {year}", lambda m: f"{_MONTH_OF[m[1]]} {_year(int(m[2]))}", text)


_DAYS = {d[:3]: d for d in "Monday Tuesday Wednesday Thursday Friday Saturday Sunday".split()}


def _weekdays(text: str) -> str:
    """"Mon-Fri": only as a range, "Sat" and "Sun" alone are words."""
    day = "(" + "|".join(_DAYS) + r")\b\.?"
    return re.sub(rf"\b{day}\s?[–-]\s?{day}", lambda m: f"{_DAYS[m[1]]} to {_DAYS[m[2]]}", text)


def _times(text: str) -> str:
    half = r"(?:\s?([AaPp])(?:\.\s?[Mm]\.|[Mm](?![\w])| M(?![\w'])))"

    def clock(m: re.Match) -> str:
        hour, minute, second, ap = int(m[1]), int(m[2]), m[3], m[4]
        words = _cardinal(hour)
        if minute:
            words += (" oh " if minute < 10 else " ") + _cardinal(minute)
        elif not ap and not second:
            words += " hundred" if hour > 12 or hour == 0 else " o'clock"
        if second:
            words += f" and {_cardinal(int(second))} seconds"
        if ap:
            words += f" {ap.upper()} M" + ("." if m[0].endswith(".") and _sentence_end(m) else "")
        return words

    text = re.sub(rf"(?<![\d:.])([01]?\d|2[0-4]):([0-5]\d)(?::([0-5]\d))?(?![\d:]){half}?", clock, text)

    def hour_only(m: re.Match) -> str:
        return f"{_cardinal(int(m[1]))} {m[2].upper()} M" + ("." if m[0].endswith(".") and _sentence_end(m) else "")

    text = re.sub(rf"(?<![\d:.,])(1[0-2]|0?[1-9]){half}", hour_only, text)
    # scores and ratios
    return re.sub(r"(?<![\d:.])(\d{1,3}):(\d)(?![\d:])", lambda m: f"{_number(m[1])} to {_number(m[2])}", text)


# ---------------------------------------------------------------- phones, versions, money

def _phones(text: str) -> str:
    def speak(m: re.Match) -> str:
        s = m[0]
        if re.match(r"(?:1[5-9]|20)\d\d-(?:1[5-9]|20)\d\d$", s):  # years
            return s
        groups = re.findall(r"\d+", s)
        total = sum(map(len, groups))
        marked = s[0] in "+(0"
        dashed = "-" in s or (s.count(".") >= 2 and len(groups[-1]) >= 3)
        short = len(groups) == 2 and len(groups[0]) == 3 and len(groups[1]) == 4 and "-" in s
        if not (short or (total >= 8 and len(groups) >= 2 and (marked or dashed))):
            return s
        words = ", ".join(" ".join(_ONES[int(d)] for d in g) for g in groups)
        return ("plus " if s[0] == "+" else "") + words

    return re.sub(r"(?<![\w$£€.,])(?:\+\d{1,3}[ .-]?)?(?:\(\d{1,4}\) ?|(?<![\d-])\d)\d*(?:[ .-]\d+)*(?![\w%])",
                  speak, text)


def _amount(number: str, magnitude: str, unit: tuple[str, str, str, str], attributive: bool) -> str:
    one, many, small, smalls = unit
    magnitude = _MAGNITUDE.get(magnitude.strip(), "")
    whole, dot, frac = number.partition(".")
    if magnitude:
        return f"{_number(number)} {magnitude} {many}"
    if small and len(frac) == 2:
        cents = int(frac)
        parts = []
        if int(whole.replace(",", "")) or not cents:
            parts.append(f"{_number(whole)} {one if whole == '1' else many}")
        if cents:
            parts.append(f"{_cardinal(cents)} {small if cents == 1 else smalls}")
        return " and ".join(parts)
    return f"{_number(number)} {one if number == '1' or attributive else many}"


def _dong(text: str) -> str:
    """Prices in Vietnamese money have dots between the thousands, in an English sentence, too: "1.500.000đ"."""
    grouped = r"(?<![\w.,])\d{1,3}(?:\.\d{3})+"
    text = re.sub(rf"{grouped}(?=\s?(?:₫|(?:đ|VNĐ|VND)(?![^\W_])))", lambda m: m[0].replace(".", ","), text)
    return re.sub(r"((?:₫|\b(?:VNĐ|VND))\s?)(\d{1,3}(?:\.\d{3})+)(?![\w]|[.,]\d)", lambda m: m[1] + m[2].replace(".", ","), text)


def _money(text: str) -> str:
    def symbol(m: re.Match) -> str:
        before = m.string[max(0, m.start() - 3):m.start()].lower().split()
        attributive = bool(before and before[-1] in ("a", "an")
                           and re.match(r"[ -](?:bill|note|coin|fee|ticket|gift)\b", m.string[m.end():m.end() + 8]))
        return _amount(m[2], m[3], _MONEY[m[1]], attributive)

    def code(m: re.Match) -> str:
        return _amount(m[1], m[2], _MONEY[m[3]], False)

    # "$5-10" and "$5 - $10"
    text = re.sub(rf"([$£€])({_NUM})({_MAG})\s?[–-]\s?[$£€]?(?=\d)", r"\1\2\3 to \1", text)
    text = re.sub(rf"([$£€₫¥])\s?({_NUM})({_MAG})(?:\s?{_CODE}\b)?", symbol, text)
    text = re.sub(rf"\b({_CODE})\s?({_NUM})({_MAG})", lambda m: _amount(m[2], m[3], _MONEY[m[1]], False), text)
    text = re.sub(rf"(?<![\w.,])({_NUM})({_MAG})\s?(₫|€|£|\$(?!\d)|đ(?![^\W_])|{_CODE}(?!\w))",
                  lambda m: code(m) if m[3] != "đ" else _amount(m[1], m[2], _DONG, False), text)
    return text


# ---------------------------------------------------------------- numbers in context

def _roman_value(s: str) -> int:
    values = [{"I": 1, "V": 5, "X": 10, "L": 50}[c] for c in s]
    return sum(-v if v < max(values[i + 1:], default=0) else v for i, v in enumerate(values))


def _romans(text: str) -> str:
    numeral = r"(?=[IVXL])(?:XL|L?X{0,3})(?:IX|IV|V?I{0,3})"
    after = r"(Chapter|Part|Volume|World War|Section|Act|Phase|Stage|Book|Super Bowl|Type|Level|Grade|Unit)"
    text = re.sub(rf"\b{after} ({numeral})(?![\w'])",
                  lambda m: m[0] if m[2] == "I" and re.match(r" [a-z]", m.string[m.end():m.end() + 2])
                  else f"{m[1]} {_cardinal(_roman_value(m[2]))}", text)
    kings = "Henry|Louis|Elizabeth|George|Charles|Richard|Edward|James|William|John|Paul|Philip|Benedict|Napoleon"
    return re.sub(rf"\b({kings}) ({numeral})(?![\w'])",
                  lambda m: m[0] if m[2] in ("I", "L") else f"{m[1]} the {_ordinal(_roman_value(m[2]))}", text)


def _ranges(text: str) -> str:
    """A dash between two numbers is "to", before "=" it is "minus"."""
    text = re.sub(r"(\d)\s?-\s?(?=\d+(?:\.\d+)?\s?=)", r"\1 minus ", text)
    end = r"(?:[$£€])?\d"
    text = re.sub(rf"(?<![A-Za-z\d.,-])((?:{_NUM})(?:\s?%|°[CF]?)?)\s?[–-]\s?(?={end})", r"\1 to ", text)
    return re.sub(rf"(\d)\s?–\s?(?={end})", r"\1 to ", text)


def _fraction(a: int, b: int) -> str:
    name = {2: "half", 4: "quarter"}.get(b) or _ordinal(b)
    if a != 1:
        name = "halves" if b == 2 else name + "s"
    return f"{_cardinal(a)} {name}"


def _fractions(text: str) -> str:
    text = re.sub(r"(?<![\w/])24/7(?![\w/])", "twenty four seven", text)
    text = re.sub(r"(?<![\w/])9/11(?![\w/])", "nine eleven", text)
    proper = {2, 3, 4, 5, 6, 8, 16}

    def speak(m: re.Match) -> str:
        whole, a, b = m[1], int(m[2]), int(m[3])
        if 0 < a < b and b in proper:
            words = _fraction(a, b)
            if whole:
                words = f"{_number(whole)} and " + ("a " + words[4:] if a == 1 else words)
            return words
        link = "out of" if b in (5, 10, 100) and a <= b else "over" if a > 31 or b > 31 else "slash"
        return (f"{_number(whole)} " if whole else "") + f"{_number(m[2])} {link} {_number(m[3])}"

    return re.sub(r"(?<![\w/.,])(?:(\d{1,4}) )?(\d{1,6})/(\d{1,6})(?![\w/]|[.,]\d)", speak, text)


def _math(text: str) -> str:
    text = re.sub(r"(?<=\d)\s?(?:[x×*])\s?(?=\d)", " times ", text)
    text = re.sub(r"(?<=\d)[x×](?![^\W_])", " times", text)
    for sign, word in (("×", "times"), ("÷", "divided by"), ("=", "equals")):
        text = text.replace(sign, f" {word} ")
    text = re.sub(r"<=", " at most ", text)
    text = re.sub(r">=", " at least ", text)
    text = re.sub(r"<(?=\s?[$£€]?\d)", " less than ", text)
    text = re.sub(r">(?=\s?[$£€]?\d)", " more than ", text)
    text = re.sub(r"~\s?(?=[$£€]?\d)", " about ", text)
    text = re.sub(r"(?<=\d)\+(?![\w])(?!\s?\d)", " plus", text)
    # a minus sign before a number
    text = re.sub(r"(?<![\w.)-])-(?=[$£€]?\.?\d)", " minus ", text)
    return re.sub(r"(?<=\d) - (?=\d)", " minus ", text)


def _per(text: str) -> str:
    """"$20/month", "5 GB/day"."""
    each = "second|minute|hour|day|night|week|month|year|person|user|kg|km"
    text = re.sub(rf"(?<=\d)([kKMB]?(?: ?[A-Za-z]{{1,3}})?) ?/ ?({each})\b", r"\1 per \2", text)
    return re.sub(rf"\b(dollars?|cents?|pounds?|euros?|dong|yen) ?/ ?({each})\b", r"\1 per \2", text)


def _heights(text: str) -> str:
    """6'2\" is six foot two."""
    return re.sub(r"(?<![\w.,'])([3-8])'\s?(1[01]|\d)(?:\"|”|''|(?![\w']))",
                  lambda m: f"{_number(m[1])} foot {_number(m[2])}", text)


def _units(text: str) -> str:
    def speak(m: re.Match) -> str:
        number, unit = m[1], m[2]
        return f"{_number(number)} {_UNITS[unit][number != '1']}"

    # "5 s" and "3 m" with a space stay apart from "Plan 5 s"; a capital after a number is no unit
    text = re.sub(rf"(?<![\w.,])({_NUM})\s?({_UNIT})(?![^\W_]|['/])", speak, text)
    text = re.sub(rf"(?<![\w.,])({_NUM})\s?in(?=\.(?!\w)|[,;:!?)]|$)",
                  lambda m: f"{_number(m[1])} {'inch' if m[1] == '1' else 'inches'}", text)
    return re.sub(r"°\s?([CF])?(?!\w)", lambda m: " degrees " + {"C": "Celsius", "F": "Fahrenheit"}.get(m[1], ""), text)


def _decades(text: str) -> str:
    """"1990s", "the 90s": before the units, which would read seconds."""
    text = re.sub(r"(?<![\w.,])(1[1-9]\d0|20\d0)'?s(?![^\W_])", lambda m: _plural(_year(int(m[1]))), text)
    text = re.sub(r"(?<![\w.,])'?([2-9]0)'?s(?![^\W_])", lambda m: _plural(_cardinal(int(m[1]))), text)
    text = re.sub(r"\b(the|mid|early|late|his|her|my|their)([ -])'?(10)'?s(?![^\W_])",
                  lambda m: f"{m[1]}{m[2]}tens", text)
    return text


def _suffixed(text: str) -> str:
    """Ordinals, "500k", "4K"."""
    text = re.sub(r"(?<![\w.,])(\d{1,3}(?:,\d{3})+|\d{1,12})(?:st|nd|rd|th)(?![^\W_])",
                  lambda m: _ordinal(int(m[1].replace(",", ""))), text, flags=re.I)
    text = re.sub(r"(?<![\w.,])(\d+(?:\.\d+)?)k(?= (?:run|race)\b)", lambda m: f"{_number(m[1])} K", text)
    text = re.sub(rf"(?<![\w.,])({_NUM})k(?![^\W_])", lambda m: f"{_number(m[1])} thousand", text)
    return re.sub(rf"(?<![\w.,])({_NUM})([A-Z])(?![^\W_])", lambda m: f"{_number(m[1])} {m[2]}", text)


def _versions(text: str) -> str:
    """"v1.0.2", and "C#", which has no other place."""
    text = re.sub(r"(?<![\w.])(?:[Vv]ersion )?v(\d+(?:\.\d+)+)(?![\w]|\.\d)",
                  lambda m: "version " + " point ".join(_number(p) for p in m[1].split(".")), text)
    return re.sub(r"(?<![\w])([CF])#(?![\w])", lambda m: f"{m[1]} sharp", text)


def _codes(text: str) -> str:
    """Words with digits in them: "GPT-4", "VN215", "B2B", "mp3"."""
    def speak(m: re.Match) -> str:
        parts = re.findall(r"\d+|[^\W\d_]+(?:'[^\W\d_]+)?", m[0])
        out, lettered = [], False
        for p in parts:
            if p.isdigit():
                out.append(_paired(p) if lettered else _number(p))
                continue
            lettered = True
            caps = p.isascii() and p.isupper() and len(p) <= 5 and p not in _SAID
            short = p.isascii() and len(p) <= 2 and p.lower() not in ("of", "to", "in", "on", "at", "is", "no")
            out.append(_spell(p) if caps or short else p)
        return " ".join(out)

    return re.sub(r"(?<![\w'])(?=[^\W\d_]*\d|\d+-?[^\W\d_])(?=(?:\d|-)*[^\W\d_])[^\W_]+(?:-[^\W_]+)*", speak,
                  re.sub(r"(?<=\b[A-Z])-(?=\d)|(?<=[A-Za-z]{2})-(?=\d)", "", text))


def _plain_numbers(text: str) -> str:
    text = re.sub(r"(?i)\b(room|flight|suite|bus|route|apartment|apt\.?) (\d{3,4})(?![\w]|[.,]\d)",
                  lambda m: f"{m[1]} {_paired(m[2])}", text)
    # in a text about software, "3.12" is three point twelve
    if re.search(r"\b(?:Python|[Vv]ersion|iOS|Java|PHP|Node|v(?=\d))", text):
        text = re.sub(r"(?<![\w.,$])v?(\d{1,2})\.([1-9]\d)(?![\w]|[.,]\d|\s?%)",
                      lambda m: f" {_number(m[1])} point {_number(m[2])}", text)
    # versions and addresses of machines
    text = re.sub(r"(?<![\w.])v?(\d+(?:\.\d+){2,})(?![\w]|\.\d)",
                  lambda m: " point ".join(_number(p) for p in m[1].split(".")), text)

    def year(m: re.Match) -> str:
        n = int(m[0])
        before = m.string[max(0, m.start() - 20):m.start()].split()
        cue = before and before[-1].strip("(\"'").lower() in _YEAR_CUE
        after = re.match(r"\s([a-z]+)", m.string[m.end():m.end() + 20])
        if after and after[1] in _COUNTED:
            return _number(m[0])
        dated = re.search(r"(?:nineteen|twenty|thousand)[a-z ]{0,14} (?:to|and) $",
                          m.string[max(0, m.start() - 40):m.start()])
        return _year(n) if cue or dated or n >= 1900 else _number(m[0])

    text = re.sub(r"(?<![\w.,$])(?:1[1-9]\d\d|20\d\d)(?![\w]|[.,]\d)", year, text)
    text = re.sub(r"(?<![\w.])\.(?=\d)", " point ", text)
    return re.sub(_NUM, lambda m: f" {_number(m[0])} ", text)


# ---------------------------------------------------------------- capitals and signs

def _all_capitals(text: str) -> bool:
    """A whole text in capitals, not a lone abbreviation."""
    if any(c.islower() for c in text):
        return False
    words = [w for w in re.findall(r"[^\W\d_]+", text) if len(w) > 1]
    return len(words) >= 3 or any(len(w) > 5 or w in _EMPHASIS for w in words)


def _capitals(text: str) -> str:
    def speak(m: re.Match) -> str:
        word, plural = m[1], m[2] or ""
        if word == "OK":
            return "okay" + plural
        if word == "JPEG":
            return "jay peg" + plural
        if word in ("VND", "USD"):
            return _MONEY[word][1] + plural
        if word in _SAID or word in _EMPHASIS:
            return m[0]
        return _spell(word) + ("'s" if plural else "")

    return re.sub(r"(?<![^\W\d_])([A-Z]{2,5})(s)?(?![^\W\d_])", speak, text)


def _signs(text: str) -> str:
    text = re.sub(r"(?i)\band/or\b", "and or", text)
    for sign, word in (("&", "and"), ("+", "plus"), ("@", "at"), ("%", "percent"), ("$", "dollars"),
                       ("£", "pounds"), ("€", "euros"), ("₫", "dong"), ("¥", "yen")):
        text = text.replace(sign, f" {word} ")
    text = re.sub(r"(?<=\w)/(?=\w)", " slash ", text)
    text = re.sub(r"[(\[]|[)\]]", ",", text)
    text = re.sub(r"(?<= )[-–]+(?= )|–|--+", " — ", text)
    # what is left of a hyphen is only inside a word
    text = re.sub(r"(?<![^\W\d_])-|-(?![^\W\d_])", " ", text)
    return re.sub(r"[/#~*<>=°_]", " ", text)


def _tidy(text: str) -> str:
    text = " ".join(text.split())
    text = re.sub(r" (?=[,.?!;:…](?!\w))", "", text)
    # one mark where signs that were dropped left several
    text = re.sub(r",(?: ?,)+", ",", text)
    text = re.sub(r",(?: ?(?=[.?!;:]))", "", text)
    text = re.sub(r"([.?!;:]) ?,", r"\1", text)
    return text.lstrip(",;: ").rstrip(", ")


_STEPS = (_dong, _addresses, _abbreviations, _dates, _weekdays, _times, _heights, _phones, _money, _per, _romans, _ranges, _fractions,
          _math, _decades, _units, _suffixed, _versions, _codes, _plain_numbers)


def _pass(text: str) -> str:
    text = _clean(text)
    capitals = _all_capitals(text)
    for step in _STEPS:
        text = step(text)
    if not capitals:
        text = _capitals(text)
    text = _tidy(_signs(text))
    return text.upper() if capitals else text


def normalize_en(text: str) -> str:
    """A stretch of English text with numbers, abbreviations and signs in words."""
    # what one pass leaves behind can give a later rule something new to read
    for _ in range(3):
        new = _pass(text)
        if new == text:
            break
        text = new
    return text
