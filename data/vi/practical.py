"""Everyday Vietnamese sentences with numbers, dates, prices, units, phone numbers, addresses.

Every value is made in two forms, as written ("7h30") and as spoken ("bảy giờ ba mươi phút").
The corpus keeps a sentence only if the frontend reads both forms the same way, so a pattern
that the normalizer gets wrong never becomes training speech.

Template syntax: ``{slot}`` is a random value, ``[written|spoken]`` a fixed abbreviation.
"""
from __future__ import annotations

import random
import re

_DIGITS = "không một hai ba bốn năm sáu bảy tám chín".split()
_SCALES = ((10**9, "tỷ"), (10**6, "triệu"), (1000, "nghìn"), (100, "trăm"))


def read_int(n: int) -> str:
    """25 -> "hai mươi lăm", 1005 -> "một nghìn không trăm lẻ năm"."""
    if n < 10:
        return _DIGITS[n]
    if n < 100:
        tens, unit = divmod(n, 10)
        head = "mười" if tens == 1 else f"{_DIGITS[tens]} mươi"
        tail = {0: "", 1: "một" if tens == 1 else "mốt", 5: "lăm"}.get(unit, _DIGITS[unit])
        return f"{head} {tail}".strip()
    size, name = next(s for s in _SCALES if n >= s[0])
    head, rest = divmod(n, size)
    out = f"{read_int(head)} {name}"
    if not rest:
        return out
    group = rest if size == 100 else rest // (size // 1000)  # the next digits to be read
    if size > 100 and group < 100:
        out += " không trăm"
    return f"{out}{' lẻ' if group < 10 else ''} {read_int(rest)}"


def read_digits(s: str) -> str:
    """"0912 345" -> "không chín một hai, ba bốn năm"."""
    return ", ".join(" ".join(_DIGITS[int(d)] for d in group) for group in s.split())


def read_month(m: int) -> str:
    return "tư" if m == 4 else read_int(m)


def spell_numbers(text: str) -> str:
    """Read the plain numbers of ordinary prose: integers, "3,5", "15%", "tháng 4", "thứ 4"."""

    def read(m: re.Match) -> str:
        n, word = int(m["int"].replace(".", "")), m["lead"] or ""
        if word and n == 4:
            return f"{word}tư"
        if word.lower() == "thứ " and n == 1:
            return f"{word}nhất"
        frac = f" phẩy {read_int(int(m['frac']))}" if m["frac"] else ""
        return word + read_int(n) + frac + (" phần trăm" if m["pct"] else "")

    return re.sub(
        r"(?P<lead>\b(?:[Tt]háng|[Tt]hứ) )?(?<![\w.,])(?P<int>\d{1,3}(?:\.\d{3})+|\d+)"
        r"(?:,(?P<frac>\d))?(?P<pct>%)?(?![\w%])", read, text)


# --- values: every function returns a maker, rng -> (written, spoken) ----------------------------

# The usual spellings of each unit, written and spoken.
_UNITS = {
    "%": [("%", " phần trăm"), ("%", " phần trăm"), (" phần trăm", " phần trăm")],
    "kg": [(" kg", " ki lô gam"), ("kg", " ki lô gam"), (" ký", " ký")],
    "g": [("g", " gam"), (" gam", " gam"), (" g", " gam")],
    "lít": [(" lít", " lít")],
    "ml": [("ml", " mi li lít"), (" ml", " mi li lít")],
    "km": [(" km", " ki lô mét"), ("km", " ki lô mét"), (" cây số", " cây số")],
    "km/h": [(" km/h", " ki lô mét trên giờ"), ("km/h", " ki lô mét trên giờ")],
    "m": [("m", " mét"), (" mét", " mét"), (" m", " mét")],
    "cm": [("cm", " xen ti mét"), (" cm", " xen ti mét"), (" phân", " phân")],
    "m2": [("m2", " mét vuông"), (" m2", " mét vuông"), ("m²", " mét vuông"),
           (" mét vuông", " mét vuông")],
    "°C": [(" độ", " độ"), ("°C", " độ xê"), (" độ C", " độ xê")],
    "GB": [("GB", " gigabyte")],
    "": [("", "")],
}


def _group(n: int) -> str:
    return f"{n:,}".replace(",", ".")


def _int(lo: int, hi: int, step: int = 1, unit: str = ""):
    def make(rng: random.Random) -> tuple[str, str]:
        n = rng.randrange(lo, hi + 1, step)
        written, spoken = rng.choice(_UNITS[unit])
        return _group(n) + written, read_int(n) + spoken
    return make


def _dec(lo: int, hi: int, unit: str = ""):
    """A value with one decimal ("3,5"); the limits are in tenths."""
    def make(rng: random.Random) -> tuple[str, str]:
        whole, tenth = divmod(rng.randint(lo, hi), 10)
        tenth = tenth or 5
        written, spoken = rng.choice(_UNITS[unit])
        return f"{whole},{tenth}{written}", f"{read_int(whole)} phẩy {read_int(tenth)}{spoken}"
    return make


def _clock(lo: int, hi: int):
    def make(rng: random.Random) -> tuple[str, str]:
        h, m = rng.randint(lo, hi), rng.choice([0, 0, 0, 30, 30, 30, 15, 45, *range(5, 60, 5)])
        hour = f"{read_int(h)} giờ"
        if not m:
            return rng.choice([f"{h}h", f"{h} giờ", f"{h}h00"]), hour
        if m == 30 and rng.random() < 0.3:
            return f"{h} giờ rưỡi", f"{hour} rưỡi"
        minutes = f"{hour} {read_int(m)} phút"
        return rng.choice([
            (f"{h}h{m:02d}", minutes), (f"{h}h{m:02d}", minutes), (f"{h}:{m:02d}", minutes),
            (f"{h} giờ {m} phút", minutes), (f"{h} giờ {m}", minutes.removesuffix(" phút")),
        ])
    return make


def _date(with_year: bool):
    def make(rng: random.Random) -> tuple[str, str]:
        d, m, y = rng.randint(1, 28), rng.randint(1, 12), rng.randint(1985, 2026)
        written, spoken = f"{d}/{m}", f"{read_int(d)} tháng {read_month(m)}"
        return (f"{written}/{y}", f"{spoken} năm {read_int(y)}") if with_year else (written, spoken)
    return make


def _price(lo: int, hi: int, step: int):
    """A price; the limits are in thousands of đồng."""
    def make(rng: random.Random) -> tuple[str, str]:
        k = rng.randrange(lo, hi + 1, step)
        digits, words = _group(k * 1000), read_int(k * 1000)
        forms = [(f"{digits}đ", f"{words} đồng"), (f"{digits}đ", f"{words} đồng"),
                 (f"{digits} đồng", f"{words} đồng")]
        if k < 1000:
            forms += [(f"{k} nghìn", words), (f"{k}k", words),
                      (f"{k} ngàn", words.replace("nghìn", "ngàn"))]
        return rng.choice(forms)
    return make


def _millions(lo: int, hi: int, scale: str):
    """"3,5 triệu" or "3 triệu đồng"; the limits are in tenths."""
    def make(rng: random.Random) -> tuple[str, str]:
        written, spoken = rng.choice([_dec(lo, hi), _int(max(lo // 10, 1), hi // 10)])(rng)
        end = rng.choice(["", " đồng"])
        return f"{written} {scale}{end}", f"{spoken} {scale}{end}"
    return make


def _digit_string(*groups: int, prefixes: str = ""):
    """Groups of digits that are read one by one; one of the prefixes starts the first group."""
    def make(rng: random.Random) -> tuple[str, str]:
        s = rng.choice(prefixes.split() or [""])
        s += " ".join("".join(rng.choices("0123456789", k=k)) for k in groups)
        return s, read_digits(s)
    return make


def _height(rng: random.Random) -> tuple[str, str]:
    cm = rng.randint(48, 85)
    return f"1m{cm}", f"một mét {read_int(cm)}"


def _score(rng: random.Random) -> tuple[str, str]:
    a = rng.randint(1, 5)
    b = rng.randrange(a)  # the winner is named first
    return f"{a}-{b}", f"{read_int(a)} {read_int(b)}"


def _range(rng: random.Random) -> tuple[str, str]:
    a = rng.choice([1, 2, 3, 5, 7, 10, 15, 20])
    b = a + (rng.choice([1, 2, 5]) if a < 5 else 5)
    written = rng.choice([f"{a}-{b}", f"{a} - {b}", f"{a} đến {b}"])
    return written, f"{read_int(a)} đến {read_int(b)}"


def _fraction(rng: random.Random) -> tuple[str, str]:
    a, b = rng.choice([(1, 3), (2, 3), (1, 4), (3, 4), (2, 5), (3, 5), (4, 5), (1, 10)])
    return f"{a}/{b}", f"{read_int(a)} phần {read_month(b)}"


def _ordinal(rng: random.Random) -> tuple[str, str]:
    n = rng.randint(1, 12)
    return str(n), "nhất" if n == 1 else read_month(n)


def _weekday(rng: random.Random) -> tuple[str, str]:
    n = rng.randint(2, 8)
    spoken = "chủ nhật" if n == 8 else f"thứ {read_month(n)}"
    return (spoken if n == 8 or rng.random() < 0.3 else f"thứ {n}"), spoken


def _month(rng: random.Random) -> tuple[str, str]:
    m = rng.randint(1, 12)
    return str(m), read_month(m)


def _year(lo: int, hi: int):
    def make(rng: random.Random) -> tuple[str, str]:
        y = rng.randint(lo, hi)
        return str(y), read_int(y)
    return make


def _word(words: str):
    """One of the words, which are the same in both forms."""
    options = [" ".join(w.split()) for w in words.split(",")]
    return lambda rng: (rng.choice(options),) * 2


# Prefixes that no Vietnamese operator uses, so that no line contains somebody's number.
_FREE_PREFIXES = "030 031 050 051 053 054 057 071 072 073 074 075 080"

_WOMEN = """Lan, Hương, Thảo, Quỳnh, Ngọc, Trang, Nhã, Thủy, Diễm, Kiều, Phượng, Duyên, Huyền,
    Loan, Hạnh, Yến, Nhung, Oanh, Tuyết, Mỹ Linh"""
_MEN = """Hùng, Minh, Tuấn, Dũng, Hải, Khánh, Vĩnh, Bảo, Vũ, Nghĩa, Toàn, Trí, Cường, Thịnh,
    Hiển, Quý, Đạt, Tú, Khoa, Thắng, Dương, Quang Huy"""

SLOTS = {
    # counts
    "small": _int(2, 12), "kid": _int(3, 9), "teen": _int(11, 29), "adult": _int(18, 59),
    "age": _int(61, 95), "size": _int(35, 44), "n": _int(21, 299), "big": _int(1050, 98500, 50),
    "huge_n": _int(105000, 2950000, 5000), "ord": _ordinal, "range": _range,
    "fraction": _fraction, "score": _score, "gpa": _dec(71, 98), "pct": _int(5, 95, unit="%"),
    "pct_dec": _dec(11, 99, "%"),
    # time
    "am": _clock(6, 11), "pm": _clock(13, 17), "eve": _clock(18, 22), "five": _int(5, 55, 5),
    "mins": _int(31, 95), "weekday": _weekday, "day": _int(1, 28), "month": _month,
    "quarter": _int(1, 3), "dm": _date(False), "dmy": _date(True), "year": _year(1986, 2026),
    "old_year": _year(1931, 1979),
    # money
    "fee": _price(3, 30, 1), "price": _price(15, 950, 5), "big_price": _price(1050, 9850, 50),
    "million": _millions(12, 295, "triệu"), "billion": _millions(12, 95, "tỷ"),
    # measures
    "liters": _dec(11, 45, "lít"), "ml": _int(50, 750, 50, "ml"), "grams": _int(50, 750, 50, "g"),
    "kilos": _int(2, 9, unit="kg"), "baby": _dec(25, 42, "kg"), "kg": _int(41, 89, unit="kg"),
    "km": _int(2, 145, unit="km"), "km_dec": _dec(11, 95, "km"), "kmh": _int(30, 120, 5, "km/h"),
    "m": _int(50, 950, 50, "m"), "deep": _dec(11, 28, "m"), "cm": _int(15, 185, unit="cm"),
    "long_cm": _int(80, 220, 5, "cm"), "height": _height, "area": _int(18, 145, unit="m2"),
    "hot": _int(29, 41, unit="°C"), "cold": _int(3, 14, unit="°C"), "gb": _int(64, 512, 64, "GB"),
    # digit strings
    "phone": _digit_string(1, 3, 3, prefixes=_FREE_PREFIXES), "code": _digit_string(6),
    "hotline": _digit_string(0, 4, prefixes="1900"), "pin": _digit_string(4),
    "account": _digit_string(3, 3, 3, prefixes="0"), "room": _digit_string(2, prefixes="1 2 3 4"),
    # names
    "house": _int(3, 498), "dist": _int(1, 12), "floor": _int(2, 25),
    "name": _word(_WOMEN + "," + _MEN), "woman": _word(_WOMEN),
    "who": _word("""mẹ tôi, bố tôi, anh Hùng, chị Thảo, cô giáo, ông nội, bà ngoại, chú Dũng,
        thầy Minh, em gái tôi, bạn tôi, cậu Vĩnh, dì Phượng, bác hàng xóm, chị kế toán, anh bảo vệ,
        vợ chồng Hiển, ba má em"""),
    "city": _word("""Hà Nội, Đà Nẵng, Huế, Cần Thơ, Hải Phòng, Nha Trang, Đà Lạt, Vũng Tàu, Vinh,
        Quy Nhơn, Buôn Ma Thuột, Thanh Hóa, Hội An, Phan Thiết, Quảng Ngãi, Lạng Sơn, Phú Quốc,
        Long Xuyên, Mỹ Tho, Biên Hòa, Thái Nguyên, Nam Định, Bắc Ninh, Rạch Giá, Sóc Trăng,
        Đồng Hới, Hạ Long, Điện Biên"""),
    "street": _word("""Nguyễn Trãi, Lê Lợi, Trần Hưng Đạo, Hai Bà Trưng, Lý Thường Kiệt, Nguyễn Huệ,
        Điện Biên Phủ, Cách Mạng Tháng Tám, Phan Chu Trinh, Võ Thị Sáu, Hoàng Diệu, Ngô Quyền,
        Bà Triệu, Quang Trung, Nguyễn Thị Minh Khai, Lê Duẩn, Phạm Ngũ Lão, Nguyễn Văn Cừ,
        Tôn Đức Thắng, Hùng Vương, Đội Cấn"""),
    "school": _word("""Lê Quý Đôn, Nguyễn Du, Chu Văn An, Trần Phú, Phan Bội Châu, Nguyễn Khuyến,
        Lương Thế Vinh, Nguyễn Hiền"""),
    "fruit": _word("""xoài, nho, táo, ổi, vải, nhãn, bưởi, dưa hấu, chuối, măng cụt, sầu riêng, mận,
        quýt, chôm chôm, đu đủ, hồng xiêm"""),
    "food": _word("""phở bò, bún chả, cơm tấm, bún bò, bánh xèo, cháo gà, hủ tiếu, mì vằn thắn,
        bánh cuốn, xôi gấc, bún riêu, cơm gà"""),
    "thing": _word("""chiếc áo khoác, đôi giày, cái quạt điện, nồi cơm điện, cái tủ lạnh,
        chiếc xe đạp, bộ bàn ghế, cái đèn bàn, chiếc ba lô, chăn bông, cuốn từ điển, cái ấm nước,
        đôi dép, chiếc nón, tấm thảm, cái kệ sách"""),
}

TEMPLATES = """
Sáng mai {am} anh qua đón em đi làm nhé.
Cuộc họp dời sang {pm} chiều nay, mọi người nhớ đến đúng giờ.
Tàu khởi hành lúc {am}, quý khách vui lòng có mặt trước {five} phút.
Phòng khám mở cửa từ {am} đến {pm}, trừ chủ nhật.
Tối nay {eve} có trận bóng đá hay lắm, nhớ xem nha.
Siêu thị đóng cửa lúc {eve} nên mình phải đi nhanh lên.
Con tôi thường đi ngủ lúc {eve} và dậy lúc {am}.
Bây giờ mới {am}, sao em dậy sớm thế?
Chuyến xe đi {city} chạy lúc {am}, chỉ còn {small} chỗ trống.
Mới {pm} mà trời đã tối sầm, chắc sắp mưa to.
Lớp học bắt đầu lúc {am}, nghỉ giải lao {five} phút rồi học tiếp.
{who} hẹn gặp khách lúc {pm} ở quán cà phê gần bưu điện.
Cửa hàng chỉ nhận đơn trước {pm} mỗi ngày.
Máy bay hạ cánh lúc {eve}, trễ {five} phút so với dự kiến.
Ca đêm bắt đầu lúc {eve} và kết thúc vào sáng hôm sau.
Xin lỗi, tôi đến muộn {small} phút vì kẹt xe.
Chờ mẹ {five} phút nữa thôi, sắp xong rồi.
Bài thi kéo dài {mins} phút, không được dùng tài liệu.
Luộc trứng khoảng {small} phút là vừa chín tới.
Đi bộ từ đây ra chợ mất chừng {five} phút.
Anh ấy chạy hết quãng đường trong {mins} phút {five} giây.
Chiều {weekday}, {pm}, em có rảnh không?
Tiệm hớt tóc mở cửa lúc {am}, em đặt lịch trước cho chắc.
Mấy giờ rồi? Dạ, {pm} rồi ạ.
{who} bảo {eve} mới về đến nhà, cứ ăn cơm trước đi.
Chương trình thời sự phát lúc {eve} hằng ngày.
Ngủ có {small} tiếng một đêm thì làm sao mà khỏe được!
Thư viện mở cửa từ {am}, bạn nào đến trước thì giữ chỗ giúp mình nhé.
Sinh nhật của {name} là ngày {dm}, đừng quên mua bánh nhé.
Hạn nộp hồ sơ là ngày {dmy}, quá hạn sẽ không được nhận.
Lễ khai giảng diễn ra vào sáng ngày {dm}.
Tôi sinh ngày {day} tháng {month} năm {year}.
Hợp đồng có hiệu lực kể từ ngày {dmy}.
Hôm nay là {weekday}, ngày {dm}.
Chúng tôi cưới nhau ngày {dmy}, nhanh thật đấy.
Đám cưới của {name} tổ chức vào {weekday} tuần sau, ngày {dm}.
Vé có giá trị đến hết ngày {dm}.
{who} sẽ về {city} vào ngày {day} tháng {month}.
Cửa hàng khai trương ngày {dm}, giảm giá {pct} cho khách đến sớm.
Ngôi trường này được xây từ năm {old_year}.
Ông nội tôi sinh năm {old_year}, năm nay vẫn còn khỏe.
Kết quả thi sẽ có trước ngày {dm}.
Lịch tiêm phòng của bé là {weekday}, ngày {dm}, lúc {am}.
Báo cáo tháng {month} phải gửi trước {weekday}.
Cuối tháng {month} là hạn chót để đăng ký môn học.
Từ tháng {month}, giá vé sẽ tăng thêm {pct}.
Năm {year}, cả nhà tôi chuyển vào {city} sinh sống.
Bảo tàng mở cửa trở lại vào ngày {dmy} sau {small} tháng sửa chữa.
Mùng {kid} Tết, cả họ tập trung ở nhà {who}.
Em xin nghỉ phép từ {weekday} đến {weekday} tuần sau ạ.
Khóa học ngắn hạn khai giảng ngày {dm}, học vào tối {weekday}.
Hẹn gặp lại các bạn vào {eve} {weekday} tuần tới!
Bức ảnh này chụp hồi tháng {month} năm {year}.
Cái này bao nhiêu tiền? Dạ, {price} ạ.
Cho tôi {kilos} {fruit}, loại {price} một ký.
{thing} này giá {price}, có bớt được không em?
Hôm nay {fruit} rẻ lắm, chỉ {price} một ký thôi.
Tổng cộng của anh là {price}, anh trả tiền mặt hay quẹt thẻ?
Tiền nhà tháng này là {big_price}, chưa tính điện nước.
Anh chuyển khoản cho em {price} nhé.
Một phần {food} ở đây giá {price}, ăn rất no.
Vé người lớn {price}, vé trẻ em {fee}.
Lương khởi điểm khoảng {million} một tháng, có thưởng cuối năm.
Căn hộ {small} phòng ngủ này đang bán với giá {billion}.
Em gửi lại chị {price}, chị đếm lại giúp em ạ.
Phí giao hàng trong nội thành là {fee}.
Hóa đơn trên {price} được miễn phí vận chuyển.
Hôm qua {price}, bữa nay còn có {fee} à, mua đi chị.
Điện tháng rồi nhà mình hết {big_price}, nhiều quá trời!
Sửa cái này hết {price}, chú lấy luôn không?
Học phí mỗi kỳ là {million}, đóng trước ngày {dm}.
Công ty đạt doanh thu {billion} trong quý {quarter}.
Một phần {food} mà {price}, đắt quá trời đắt!
Gửi xe máy {fee}, gửi ô tô thì {price}.
Trả góp mỗi tháng {big_price} trong {teen} tháng.
Sao {thing} này đắt thế, những {price} cơ à?
Bớt cho em còn {price} được không cô?
Tôi mới rút {million} để đóng tiền học cho con.
Vé xe đi {city} giá {price}, ngày lễ thì tăng thêm {pct}.
Xăng tăng giá, mỗi lần đổ đầy bình hết {price}.
Cả nhà ăn hết {big_price}, tính ra mỗi người chưa tới {price}.
Tháng trước tôi để dành được {million}.
Ngân sách dự kiến cho dự án là {billion}.
Nếu mua {small} cái thì tính {price} một cái thôi.
Đặt cọc trước {million}, phần còn lại trả khi nhận nhà.
Pin điện thoại chỉ còn {pct}, cho mình mượn cục sạc với.
Khoảng {pct} học sinh trong lớp bị cận thị.
Cửa hàng đang giảm giá {pct} cho tất cả các mặt hàng.
Độ ẩm không khí hôm nay lên tới {pct}.
Dân số của huyện là {huge_n} người.
Hơn {big} khán giả đã đến sân vận động.
Lớp em có {teen} bạn, trong đó có {kid} bạn nữ.
Lãi suất gửi tiết kiệm hiện nay là {pct_dec} một năm.
Số ca mắc cúm giảm {pct_dec} so với tuần trước.
Quyển sách này dày {n} trang, tôi đọc trong {small} ngày.
Bài tập {small} ở trang {n} khó quá.
Tòa nhà cao {floor} tầng, có {small} thang máy.
Tỉ lệ sinh viên có việc làm sau khi tốt nghiệp đạt {pct}.
Điểm trung bình của {name} là {gpa}, cao nhất lớp.
Mỗi ngày nên uống khoảng {liters} nước.
Kinh tế của tỉnh tăng trưởng {pct_dec} trong năm {year}.
Trường tuyển {big} sinh viên cho năm học tới.
Cuộc khảo sát có {big} người tham gia, {pct} trong số đó là nữ.
Tôi đồng ý với bạn đến {pct}, chỉ còn vài điểm chưa rõ.
Bão làm hơn {big} ngôi nhà bị tốc mái.
Thư viện của trường có {huge_n} quyển sách.
Em bé nặng {baby} lúc mới sinh.
Cho em {kilos} {fruit} với nửa ký {fruit}.
Thêm {grams} đường và {ml} sữa vào bát rồi khuấy đều.
Từ nhà đến trường khoảng {km_dec}, đi xe buýt mất {five} phút.
Xe đang chạy với tốc độ {kmh}.
Đoạn đường này chỉ được chạy tối đa {kmh}.
Nó cao {height}, nặng {kg}.
Nhiệt độ ngoài trời lên đến {hot}, nhớ mang theo nước.
Sáng nay trên núi chỉ có {cold}, lạnh cóng cả tay.
Căn phòng rộng {area}, có cửa sổ nhìn ra sông.
Miếng đất này rộng {small} mét, dài {n} mét.
Đổ {liters} xăng giúp tôi.
Cây cầu dài {m}, nối liền hai bờ sông.
Cái bàn dài {long_cm}, kê vừa góc phòng.
Mưa to quá, nước ngập tới {cm}.
Bể bơi sâu {deep}, trẻ em không được xuống một mình.
Điện thoại này có bộ nhớ {gb}, chụp ảnh khá đẹp.
Còn {km} nữa là tới {city}, mình nghỉ một chút nhé?
Mỗi tuần nó chạy bộ khoảng {km}.
Gói hàng nặng {kilos}, gửi về {city} mất {small} ngày.
Bé nhà em được {small} ngày, nặng {baby}, ngủ rất ngoan.
Nước sôi thì cho {grams} thịt vào, đun nhỏ lửa {five} phút.
Cây xoài trước ngõ cao gần {small} mét.
Từ {city} ra {city} còn khoảng {km}.
{who} giảm được {small} ký trong {small} tháng.
Trời đang {hot} mà tắt máy lạnh thì chịu sao nổi!
Dự báo đêm nay nhiệt độ giảm còn {cold}.
Cơn bão đang di chuyển với tốc độ {kmh}.
Số điện thoại của tôi là {phone}.
Có gì gấp thì gọi cho {name} theo số {phone}.
Tổng đài hỗ trợ khách hàng là {hotline}.
Mã xác nhận của bạn là {code}, vui lòng không chia sẻ cho ai.
Mật khẩu là {pin}, bạn nhập thử xem.
Số tài khoản của em là {account}.
Đọc lại giúp em số {phone} với ạ.
Anh ghi số này nhé, {phone}.
Alô, đây có phải là số {phone} không ạ?
Muốn đặt bàn, xin gọi {hotline} trước {small} tiếng.
Tôi gọi vào số {phone} mà không ai bắt máy.
Em để lại số {phone}, khi nào có hàng thì báo em nha.
Cháy nhà thì gọi ngay số [114|một một bốn].
Có người ngất xỉu, gọi [115|một một năm] nhanh lên!
Gặp cướp thì phải gọi [113|một một ba] ngay.
Nhà tôi ở số {house} đường {street}, quận {dist}, [TP.HCM|thành phố Hồ Chí Minh].
Giao hàng đến số {house} phố {street}, Hà Nội giúp em.
Quán nằm ở ngõ {house} phố {street}, đi thẳng {m} là tới.
Anh rẽ phải ở ngã tư {street}, nhà số {house} có cổng màu xanh.
Công ty chuyển về tầng {floor}, tòa nhà số {house} đường {street}.
Cho tôi đến {house} {street}, phường {dist}, quận {dist}.
Phòng khám ở {house} {street}, [P.|phường ]{dist}, [Q.|quận ]{dist}.
Chung cư của mình ở tầng {floor}, phòng {room}, khu {dist}.
Xe buýt số {house} có đi qua đường {street} không ạ?
Đi theo quốc lộ khoảng {km} thì rẽ trái.
Bệnh viện nằm trên đường {street}, cách đây chừng {km_dec}.
Phòng thi số {small} ở tầng {small}, bên tay phải cầu thang.
Bưu điện ở số {house} {street}, đối diện công viên.
{who} mới thuê nhà ở hẻm {house} đường {street}.
Em học trường [THPT|trung học phổ thông] {school}.
Trường [THCS|trung học cơ sở] {school} có {teen} lớp.
Anh ấy làm việc ở [UBND|ủy ban nhân dân] phường {dist}.
Nhớ mang theo [CCCD|căn cước công dân] và thẻ [BHYT|bảo hiểm y tế].
[CSGT|Cảnh sát giao thông] đang phân luồng ở ngã tư {street}.
[CLB|Câu lạc bộ] cờ vua của trường tập vào {weekday} hằng tuần.
[HLV|Huấn luyện viên] cho biết đội sẽ đá với đội hình mạnh nhất.
[GS. |Giáo sư ]{name} sẽ giảng bài vào sáng {weekday}, ngày {dm}.
[BS. |Bác sĩ ]{name} khám ở phòng số {small}.
[TS. |Tiến sĩ ]{name} đã nghiên cứu đề tài này suốt {small} năm.
Chợ bán đủ thứ, nào là rau, cá, thịt, trái cây, [v.v.|vân vân]
{name} vừa đỗ [ĐH|đại học] với số điểm rất cao.
Chị cho em xin [SĐT|số điện thoại] để tiện liên lạc.
Bay từ [TP.HCM|thành phố Hồ Chí Minh] ra {city} mất bao lâu?
Em ở [KTX|ký túc xá], phòng {room}.
Đóng [BHXH|bảo hiểm xã hội] được {teen} năm rồi.
[TP. Hồ Chí Minh|Thành phố Hồ Chí Minh] hôm nay nóng {hot}.
[TP. Đà Nẵng|Thành phố Đà Nẵng] bắn pháo hoa vào tối {weekday}.
Công ty [TNHH|trách nhiệm hữu hạn] này cần tuyển {small} nhân viên bán hàng.
[NXB|Nhà xuất bản] vừa in thêm {big} cuốn.
Đội tuyển Việt Nam thắng {score} trong trận khai mạc.
Tỉ số đang là {score}, còn {small} phút nữa là hết giờ.
Khoảng {range} phút nữa xe sẽ tới.
Hàng sẽ được giao trong vòng {range} ngày.
Thuốc này uống sau khi ăn, mỗi lần {range} viên.
Khoảng {fraction} dân số ở đây sống bằng nghề trồng lúa.
Mới đi được {fraction} quãng đường mà đã mệt rồi.
Còn {fraction} số ghế chưa có người đặt.
Bà ngoại năm nay {age} tuổi mà vẫn đi chợ mỗi ngày.
Nhà có {small} người nên phải thuê phòng lớn.
Con bé mới {kid} tuổi đã biết đọc.
{name} đứng thứ {ord} trong cuộc thi chạy.
Đây là lần thứ {ord} tôi đến {city}.
Tập {small} sẽ chiếu vào tối {weekday}.
Áo này có cỡ {size} không chị?
Đôi giày này cỡ {size}, hơi rộng so với chân em.
Lớp {small} học buổi sáng, lớp {small} học buổi chiều.
Đã {small} năm rồi mà {who} vẫn chưa quên chuyện đó.
Trong {teen} người dự thi, chỉ có {kid} người đỗ.
Tuyển nữ từ [18|mười tám] đến {size} tuổi.
Cô ấy {adult} tuổi, đang làm kỹ sư ở {city}.
Uống mỗi ngày {small} viên, chia làm hai lần.
Cả đội tập từ {weekday} đến {weekday}, mỗi buổi {five} phút.
Có {teen} cuộc gọi nhỡ, toàn là của {who}.
Vòng {small} bắt đầu lúc {pm}, ai chậm sẽ bị loại.
Đếm đến {small} rồi mở mắt ra nhé!
Bấm phím {kid} để gặp nhân viên tư vấn.
Mỗi người được mang tối đa {teen} ký hành lý.
Tôi đã xem bộ phim này {small} lần mà vẫn thấy hay.
Phần {small} của bộ phim dài {mins} phút.
Khu vườn có {teen} cây xoài và {small} cây bưởi.
Hồi đó, một phần {food} chỉ có {fee}.
Lô hàng {big} sản phẩm sẽ về kho vào {weekday}.
Thời gian bảo hành là {teen} tháng, tính từ ngày {dm}.
Gửi [STK|số tài khoản] cho mình nhé, mình chuyển luôn.
Mở [SGK|sách giáo khoa] trang {n}, làm bài {small}.
Giá [BĐS|bất động sản] ở {city} tăng {pct} so với năm ngoái.
Việt Nam giành {small} [HCV|huy chương vàng] trong ngày thi đấu đầu tiên.
Văn phòng làm việc từ [T2-T6|thứ hai đến thứ sáu], nghỉ cuối tuần.
Bán nhà {area}, {kid} tầng, gần chợ và trường học.
Trận đấu diễn ra lúc {eve} ngày {dm} trên sân nhà.
Một ly trà sữa {fee}, thêm trân châu {fee} nữa.
Cho em hai phần {food} mang về, hết {price} phải không chị?
Quãng đường {km} mà đi mất {small} tiếng đồng hồ.
Cách đây {small} năm, chỗ này còn là ruộng lúa.
Đợt này giảm tới {pct}, mua nhanh kẻo hết.
Con được {gpa} điểm môn toán, mẹ ạ!
Mỗi phòng ở tối đa {kid} người.
Nhóm mình có {small} người, đặt bàn lúc {eve} nhé.
Đợi em {range} phút nhé, em đang ra.
Con đường dài {km_dec} này sẽ hoàn thành trong quý {quarter}.
Tháng này em tiêu hết {million} rồi, phải tiết kiệm lại thôi.
Ngủ trưa {five} phút là đủ tỉnh táo.
Làm thủ tục mất {range} tuần mới xong.
Đội khách gỡ hòa ở phút thứ {mins}.
Hồ sơ gồm {small} tấm ảnh và {small} bản sao giấy khai sinh.
Em nợ anh {price}, mai em trả nhé.
Thuế là {pct} trên tổng hóa đơn.
Tuần này tăng ca {teen} tiếng, đến {weekday} mới được nghỉ.
Uống thuốc {range} lần mỗi ngày, sau bữa ăn.
Con cá này nặng {range} kg chứ không ít.
Thi xong ngày {dm} là cả lớp đi {city} chơi.
Phòng {room} còn trống, một đêm {price}.
Bà mua chục trứng hết {fee}, bó rau {fee}.
Hết pin rồi, cho mình cắm sạc nhờ {five} phút nhé.
Thay pin đồng hồ hết {fee} thôi.
Pin mặt trời trên mái nhà giúp tiết kiệm {pct} tiền điện.
Đèn pin để trong ngăn kéo thứ {ord}.
Ống pô xe của {name} bị thủng, sửa hết {price}.
Nó nẹt pô ầm ĩ giữa đêm, {who} bực lắm.
Bác thợ hàn lại cái pô, lấy có {fee}.
Chụp cho cả nhà một pô ảnh ở {city} đi.
Hang Pác Bó ở Cao Bằng, từ đây lên đó còn {km}.
Lán Khuổi Nậm cách hang Pác Bó khoảng {km_dec}.
Lên đỉnh Phan Xi Păng mất {small} tiếng, mệt mà vui.
Đạp mạnh vào pê đan thì mới lên được con dốc {m} này.
Pê đan xe đạp gãy rồi, thay cái mới hết {price}.
Pít tông hỏng rồi, đợi {range} ngày mới có đồ thay.
Bé {name} thích mặc đồ pi gia ma đi ngủ.
Bộ pi gia ma này giá {price}, còn đúng cỡ {size}.
Căn nhà gỗ pơ mu này có giá {billion}.
Tủ gỗ pơ mu thơm lắm, dùng {teen} năm vẫn tốt.
{name} học đàn pi a nô từ năm {kid} tuổi.
Cây đàn pi a nô cũ này nặng gần {n} ký.
Từ bản Pà Cò đến thị trấn còn {km}.
Vườn quốc gia Pù Mát đón {big} lượt khách trong tháng {month}.
Chúng tôi đi bộ ở Pù Luông suốt {small} ngày.
Ban nhạc pốp này có {kid} thành viên.
{name} mê nhạc pốp từ hồi {teen} tuổi.
Thằng bé giơ súng nhựa lên, pằng, pằng, pằng!
Đồng pê xô mất giá {pct} so với tháng trước.
Nước Pê Ru nằm ở phía tây Nam Mỹ, cách đây rất xa.
Pê Lê ghi bàn ở phút thứ {mins}.
Thuốc pê ni xi lin được tìm ra gần {age} năm trước.
Ông ngoại ngậm cái píp gỗ, ngồi đọc báo từ {am}.
Xe cứu hỏa hú còi pí po, pí po chạy qua lúc {eve}.
Người Pà Thẻn tổ chức lễ nhảy lửa vào ngày {dm}.
Hồ Pá Khoang đẹp nhất vào tháng {month}.
Cầu Pắc Ngà dài {m}, bắc qua sông Đà.
Xã Pà Vầy Sủ họp chợ vào {weekday} hằng tuần.
Bản Pú Đao nằm trên núi cao, có {n} nóc nhà.
Sông Pô Cô mùa này nước dâng cao {small} mét.
Tháp Pô Na Ga mở cửa từ {am} đến {pm}.
Huyện Pác Nặm cách thành phố Bắc Kạn chừng {km}.
Vải pô pơ lin này {price} một mét, mặc mát lắm.
Chị Pao là người Mông, năm nay {adult} tuổi.
Pi và Pô là tên hai con mèo của {name}.
""".strip().splitlines()


def render(template: str, rng: random.Random) -> tuple[str, str]:
    """Fill the slots of a template: (as written, as spoken)."""
    values: list[tuple[str, str]] = []
    for name in re.findall(r"\{(\w+)\}", template):
        value = SLOTS[name](rng)
        while value in values:  # "từ Huế đến Huế"
            value = SLOTS[name](rng)
        values.append(value)
    forms = []
    for side in (0, 1):
        filled = iter(values)
        text = re.sub(r"\{\w+\}", lambda _: next(filled)[side], template)
        text = re.sub(r"\[([^|\]]*)\|([^\]]*)\]", lambda m: m[side + 1], text)
        text = text[0].upper() + text[1:]
        forms.append(text if text[-1] in ".!?" else text + ".")
    return forms[0], forms[1]
