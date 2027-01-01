import random
import re

import pytest

from vivut.text.textnorm_en import normalize_en

GROUPS = {
    "cardinals": [
        ("I have 12 cats.", "I have twelve cats."),
        ("1,250 seats", "one thousand two hundred fifty seats"),
        ("1000000", "one million"),
        ("It was -5 outside", "It was minus five outside"),
        ("3.5", "three point five"),
        ("0.05", "zero point zero five"),
        (".5", "point five"),
        ("007", "zero zero seven"),
    ],
    "fractions_and_percent": [
        ("1/2 cup", "one half cup"),
        ("3/4 full", "three quarters full"),
        ("2 1/2 hours", "two and a half hours"),
        ("½ price", "one half price"),
        ("50% off", "fifty percent off"),
        ("open 24/7", "open twenty four seven"),
        ("8/10 overall", "eight out of ten overall"),
    ],
    "ranges_and_math": [
        ("5-10 minutes", "five to ten minutes"),
        ("2019–2024", "twenty nineteen to twenty twenty four"),
        ("10-15%", "ten to fifteen percent"),
        ("a 3x4 grid", "a three times four grid"),
        ("2x faster", "two times faster"),
        ("2+2=4", "two plus two equals four"),
        ("7 - 3 = 4", "seven minus three equals four"),
        ("a well-known 9-year-old", "a well-known nine year old"),
    ],
    "ordinals_and_roman": [
        ("3rd floor", "third floor"),
        ("the 21st century", "the twenty first century"),
        ("100th", "one hundredth"),
        ("Chapter IV", "Chapter four"),
        ("World War II ended", "World War two ended"),
        ("Henry VIII", "Henry the eighth"),
        ("John I think so", "John I think so"),
        ("Part I, the start", "Part one, the start"),
        ("Malcolm X spoke", "Malcolm X spoke"),
    ],
    "years": [
        ("in 1998", "in nineteen ninety eight"),
        ("in 2005", "in two thousand five"),
        ("2026 will be busy", "twenty twenty six will be busy"),
        ("the 1900s", "the nineteen hundreds"),
        ("the 90s", "the nineties"),
        ("the 1980s", "the nineteen eighties"),
        ("in 1905", "in nineteen oh five"),
        ("1998 people came", "one thousand nine hundred ninety eight people came"),
        ("It costs $1998", "It costs one thousand nine hundred ninety eight dollars"),
        ("1500 chairs", "one thousand five hundred chairs"),
    ],
    "dates": [
        ("Dec 31, 2026", "December thirty first, twenty twenty six"),
        ("31 December", "the thirty first of December"),
        ("on the 4th of July", "on the fourth of July"),
        ("12/25/2026", "December twenty fifth, twenty twenty six"),
        ("2026-01-02", "January second, twenty twenty six"),
        ("Jan. 5", "January fifth"),
        ("May 2025", "May twenty twenty five"),
        ("June 3-5", "June third to fifth"),
        ("I may 5 times", "I may five times"),
        ("Mon-Fri only", "Monday to Friday only"),
        ("we Sat down", "we Sat down"),
    ],
    "times": [
        ("9:30", "nine thirty"),
        ("at 3 pm", "at three P M"),
        ("at 3pm today", "at three P M today"),
        ("12:05 a.m.", "twelve oh five A M."),
        ("14:00", "fourteen hundred"),
        ("9:00", "nine o'clock"),
        ("9:00 am sharp", "nine A M sharp"),
        ("They won 3:1", "They won three to one"),
        ("I am 3 amps short", "I am three amps short"),
    ],
    "money": [
        ("$20", "twenty dollars"),
        ("$1.50", "one dollar and fifty cents"),
        ("$1", "one dollar"),
        ("$0.99", "ninety nine cents"),
        ("£5", "five pounds"),
        ("€3.20", "three euros and twenty cents"),
        ("$2.5 million", "two point five million dollars"),
        ("500,000 VND", "five hundred thousand Vietnamese dong"),
        ("20 USD", "twenty dollars"),
        ("$5k", "five thousand dollars"),
        ("$5-10", "five dollars to ten dollars"),
        ("a $20 bill", "a twenty dollar bill"),
    ],
    "units": [
        ("5 km", "five kilometers"),
        ("1 kg", "one kilogram"),
        ("180cm tall", "one hundred eighty centimeters tall"),
        ("60 mph", "sixty miles per hour"),
        ("80 km/h", "eighty kilometers per hour"),
        ("$20/month", "twenty dollars per month"),
        ("20 USD/month", "twenty dollars per month"),
        ("6'2\" tall", "six foot two tall"),
        ("6% p.a. today", "six percent per annum today"),
        ("25°C", "twenty five degrees Celsius"),
        ("70 °F", "seventy degrees Fahrenheit"),
        ("16 GB", "sixteen gigabytes"),
        ("44.1 kHz", "forty four point one kilohertz"),
        ("200ms", "two hundred milliseconds"),
        ("2 hrs 5 min", "two hours five minutes"),
        ("3 lb and 4 oz", "three pounds and four ounces"),
        ("6 ft", "six feet"),
        ("It is 5 in.", "It is five inches."),
        ("5 in the morning", "five in the morning"),
    ],
    "long_numbers": [
        ("555-1234", "five five five, one two three four"),
        ("+84 912 345 678", "plus eight four, nine one two, three four five, six seven eight"),
        ("(555) 123-4567", "five five five, one two three, four five six seven"),
        ("0912345678", "zero nine one, two three four, five six seven eight"),
        ("Python 3.12", "Python three point twelve"),
        ("Python 3.11 beats 3.10", "Python three point eleven beats three point ten"),
        ("it weighs 3.10 pounds", "it weighs three point one zero pounds"),
        ("version 1.0.2", "version one point zero point two"),
        ("update to v1.0.2 today", "update to version one point zero point two today"),
        ("the plan for 2026-2030", "the plan for twenty twenty six to twenty thirty"),
        ("The price is 250.000đ.", "The price is two hundred fifty thousand Vietnamese dong."),
        ("It costs 1.500.000 VND", "It costs one million five hundred thousand Vietnamese dong"),
        ("pay VND 2.500.000 now", "pay two million five hundred thousand Vietnamese dong now"),
        ("1.250 kg of rice", "one point two five zero kilograms of rice"),
        ("C# and F# code", "C sharp and F sharp code"),
        ("use ≤ 5 and ≥ 3 cups", "use at most five and at least three cups"),
    ],
    "products": [
        ("iPhone 15", "iPhone fifteen"),
        ("GPT-4", "G P T four"),
        ("Windows 11", "Windows eleven"),
        ("B2B sales", "B two B sales"),
        ("4K video", "four K video"),
        ("5G and 3D", "five G and three D"),
        ("seat A2", "seat A two"),
        ("flight VN215", "flight V N two fifteen"),
        ("room 305", "room three oh five"),
        ("COVID-19", "COVID nineteen"),
        ("an mp3 file", "an M P three file"),
        ("a 5k run", "a five K run"),
    ],
    "abbreviations": [
        ("Mr. and Mrs. Lee", "Mister and Missus Lee"),
        ("Dr. Trần is here.", "Doctor Trần is here."),
        ("St. Paul", "Saint Paul"),
        ("12 Main St.", "twelve Main Street."),
        ("cats vs. dogs, etc.", "cats versus dogs, et cetera."),
        ("e.g. this, i.e. that", "for example this, that is that"),
        ("approx. 5", "approximately five"),
        ("No. 7", "number seven"),
        ("No. I won't.", "No. I won't."),
        ("the U.S. and U.K. agree", "the U S and U K agree"),
        ("a Ph.D. student", "a P H D student"),
        ("Acme Co. Ltd.", "Acme Company Limited."),
        ("w/o sugar, w/ milk", "without sugar, with milk"),
    ],
    "capitals": [
        ("the CEO of NASA", "the C E O of NASA"),
        ("GPT and API", "G P T and A P I"),
        ("a JPEG or a GIF", "a jay peg or a GIF"),
        ("OK, ASAP", "okay, A S A P"),
        ("two CEOs", "two C E O's"),
        ("Do NOT stop", "Do NOT stop"),
        ("PLEASE DO NOT SMOKE HERE", "PLEASE DO NOT SMOKE HERE"),
        ("ROOM 12 IS CLOSED", "ROOM TWELVE IS CLOSED"),
    ],
    "addresses_and_signs": [
        ("example.com", "example dot com"),
        ("a.b@c.org", "A dot B at C dot org"),
        ("see https://www.vivut.org/docs.", "see W W W dot vivut dot org slash docs."),
        ("#MondayMotivation", "hashtag Monday Motivation"),
        ("We are #1", "We are number one"),
        ("Tom & Jerry", "Tom and Jerry"),
        ("R&D", "R and D"),
        ("and/or", "and or"),
        ("yes/no", "yes slash no"),
        ("meet @ noon", "meet at noon"),
        ("Great job 🎉👍!", "Great job!"),
        ("(see below)", "see below"),
    ],
    "plain_text": [
        ("don't, it's, I'd've", "don't, it's, I'd've"),
        ("it’s fine", "it's fine"),
        ("Nguyễn Thị Hương said “hello” — twice…", "Nguyễn Thị Hương said “hello” — twice…"),
        ("Wait; really? Yes: really!", "Wait; really? Yes: really!"),
        ("", ""),
        ("***", ""),
    ],
}


@pytest.mark.parametrize("group", GROUPS)
def test_group(group):
    wrong = [(text, want, got) for text, want in GROUPS[group] if (got := normalize_en(text)) != want]
    assert not wrong


def test_enough_examples():
    assert sum(map(len, GROUPS.values())) >= 120


PIECES = list("0123456789" * 3 + "abcxyzABCIVX" + "     " + ",.?!;:…—–-\"'’“”$£€₫%°&+=/@#~*×÷<>()[]_") + [
    "½", "²", "١", "Ⅻ", "😀", "ệ", "Đ", "漢", "\n", "\u200b", "St.", "Dr.", "pm", "km", "st", "USD", "www.",
    ".com", "No.", "Dec ", "in ", "a.m.", "e.g.", "w/", "°C"]


def check(text):
    out = normalize_en(text)
    assert not re.search(r"\d", out), (text, out)
    assert normalize_en(out) == out, (text, out)


def test_random_strings():
    random.seed(0)
    for _ in range(3000):
        check("".join(random.choice(PIECES) for _ in range(random.randint(0, 40))))


@pytest.mark.parametrize("text", ["9" * 5000, "a." * 3000, "1-" * 3000, "a@" * 3000, "1,000" * 1000,
                                  "$" * 5000, "1 " * 3000, "A" * 5000, "😀" * 100])
def test_hostile_input(text):
    check(text)
