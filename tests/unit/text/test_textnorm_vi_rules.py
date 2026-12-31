from __future__ import annotations

import random
from pathlib import Path

import pytest

pytest.importorskip("sea_g2p")

from vivut.text import textnorm_vi, textnorm_vi_rules  # noqa: E402
from vivut.text.textnorm_vi import normalize_vi, phonemize_vi, read_text, tokenize_ipa  # noqa: E402
from vivut.text.textnorm_vi_rules import expand  # noqa: E402


@pytest.mark.parametrize(
    ("text", "spoken"),
    [
        # Money and quantities
        ("Giá 1,5tr một tháng.", "giá một triệu rưỡi một tháng."),
        ("Rau 99k/kg hôm nay.", "rau chín mươi chín nghìn một ki lô gam hôm nay."),
        ("Vé giá $50 thôi.", "vé giá năm mươi đô la thôi."),
        ("Mật độ 425 người/km².", "mật độ bốn trăm hai mươi lăm người trên ki lô mét vuông."),
        # Clock times
        ("Mở cửa 7h-11h30.", "mở cửa bảy giờ đến mười một giờ ba mươi phút."),
        ("Làm từ 7-11h sáng.", "làm từ bảy đến mười một giờ sáng."),
        ("Chờ 15' nhé bạn ơi.", "chờ mười lăm phút nhé bạn ơi."),
        # a/b is a date, a share or a house number depending on the words around it
        ("Ở đường 3/2, quận 10.", "ở đường ba tháng hai, quận mười."),
        ("Chiếm 1/4 dân số thế giới.", "chiếm một phần tư dân số thế giới."),
        ("Số nhà 12/5 đường Lê Lợi.", "số nhà mười hai trên năm đường lê lợi."),
        # Abbreviations
        ("Mở cửa T2-T6, nghỉ CN.", "mở cửa thứ hai đến thứ sáu, nghỉ chủ nhật."),
        ("TP. Hồ Chí Minh đông dân.", "thành phố hồ chí minh đông dân."),
        ("Gửi file PDF cho FPT nhé.", "gửi file pê đê ép cho ép pê tê nhé."),
        # Digit by digit
        ("Gọi 113/114/115 ngay đi.", "gọi một một ba, một một bốn, một một năm ngay đi."),
        ("Việt Nam thắng Thái Lan 2-1.", "việt nam thắng thái lan hai một."),
        ("Tỉ số đang là 3-1.", "tỉ số đang là ba một."),
        ("Số tài khoản 0123 456 789.", "số tài khoản không một hai ba, bốn năm sáu, bảy tám chín."),
        ("Mã xác nhận là 564392.", "mã xác nhận là năm sáu bốn ba chín hai."),
        ("Mã OTP của bạn là 529772.", "mã ô tê pê của bạn là năm hai chín bảy bảy hai."),
        # Fractions, decimal commas and doses: a wrong reading changes the amount
        ("Mua 1/2kg thịt.", "mua một phần hai ki lô gam thịt."),
        ("Cho 1½ chén bột.", "cho một chén rưỡi bột."),
        ("Nặng 0,125 kg.", "nặng không phẩy một trăm hai mươi lăm ki lô gam."),
        ("Chạy 42,195 km.", "chạy bốn mươi hai phẩy một trăm chín mươi lăm ki lô mét."),
        ("Có 1,234 người.", "có một nghìn hai trăm ba mươi bốn người."),
        ("Uống 1 viên x 2 lần/ngày.", "uống một viên, hai lần một ngày."),
        # Bank messages and labels
        ("SD TK 1234: 5.000.000 VND.", "số dư tài khoản một hai ba bốn, năm triệu việt nam đồng."),
        ("TK 0123 -500.000 VND.", "tài khoản không một hai ba trừ năm trăm nghìn việt nam đồng."),
        ("NSX: 01/2026, HSD: 12 tháng.",
         "ngày sản xuất, tháng một năm hai nghìn không trăm hai mươi sáu, hạn sử dụng, mười hai tháng."),
        ("Căn hộ 2PN, LH: 113.", "căn hộ hai phòng ngủ, liên hệ, một trăm mười ba."),
        ("Nghị định 100/2019/NĐ-CP.",
         "nghị định một trăm, năm hai nghìn không trăm mười chín, nghị định chính phủ."),
        ("BS.CKII Trần Hoa.", "bác sĩ chuyên khoa hai trần hoa."),
        # The same letters with different meanings
        ("Sở GD họp, GD thành công.", "sở giáo dục họp, giao dịch thành công."),
        ("Sàn CK giảm, đã CK.", "sàn chứng khoán giảm, đã chuyển khoản."),
        ("Ký HĐ, xuất HĐ.", "ký hợp đồng, xuất hoá đơn."),
        ("Bộ KH&CN mời KH.", "bộ khoa học công nghệ mời khách hàng."),
        ("Đi 20 KM, KM 50%.", "đi hai mươi ki lô mét, khuyến mãi năm mươi phần trăm."),
        ("Ck em đã ck tiền.", "chồng em đã chuyển khoản tiền."),
        # A range is not a subtraction
        ("Giá 350.000 - 400.000đ/chiều.", "giá ba trăm năm mươi nghìn đến bốn trăm nghìn đồng một chiều."),
        ("Khoảng 5 - 10 triệu, 5 - 3 = 2.", "khoảng năm đến mười triệu, năm trừ ba bằng hai."),
        # Single letters for people, only in a chat
        ("E nt a mà k thấy rep j hết.", "em nhắn tin anh mà không thấy rep gì hết."),
        ("Ok b, mk ck cọc r đó.", "ô kê bạn, mình chuyển khoản cọc rồi đó."),
        ("Lớp a học về a và b.", "lớp a học về a và bê."),
        # Short questions and exclamations keep their melody
        ("Hả?", "hả?"),
        ("Hay quá!!", "hay quá!"),
        ("Ừ. Thật không?", "ừ, thật không?"),
        ("Vâng.", "vâng."),
        # Weekdays, months, scores
        ("Học thứ 2, 4, 6.", "học thứ hai, tư, sáu."),
        ("Thứ 2-6 mở cửa.", "thứ hai đến thứ sáu mở cửa."),
        ("Thưởng T13 rồi.", "thưởng tháng mười ba rồi."),
        ("Họp CN, 8/11.", "họp chủ nhật, ngày tám tháng mười một."),
        ("Đá sơ đồ 4-3-3.", "đá sơ đồ bốn ba ba."),
        ("Tour 3N2Đ, báo cáo Q4.", "tour ba ngày hai đêm, báo cáo quý bốn."),
        ("Thắng 2 set: 6-4, 3-6.", "thắng hai set, sáu bốn, ba sáu."),
        # Chat
        ("Câu nào k biết thì nói tôi.", "câu nào không biết thì nói tôi."),
        ("Chào mn, sp này giá bn, còn size M k?",
         "chào mọi người, sản phẩm này giá bao nhiêu, còn size <en>m</en> không?"),
        ("Xong r nhé, đi vs mình k?", "xong rồi nhé, đi với mình không?"),
        ("ĐẠI HỘI XIII HỌP TẠI Q.1.", "đại hội mười ba họp tại quận một."),
        ("Alô, ok bạn nhé!", "a lô, ô kê bạn nhé!"),
        ("Hihi, hmm, uhm, hehehe.", "hi hi, hừm, ừm, hê hê hê."),
        # ... and what only looks like it
        ("Giá trị của k, số thực r, trục z.", "giá trị của ca, số thực rờ, trục dét."),
        ("Rườm rà như rơm rạ, sợi ny lon.", "rườm rà như rơm rạ, sợi ny lon."),
        ("Vitamin K có trong rau.", "vitamin ca có trong rau."),
        # Tone marks typed on the wrong vowel
        ("Qúy khách đựơc hòan tiền cuả mình.", "quý khách được hoàn tiền của mình."),
        # A range, not a date
        ("Giao trong vòng 1-2 ngày.", "giao trong vòng một đến hai ngày."),
        ("Mất 2-3 tuần là xong.", "mất hai đến ba tuần là xong."),
        # sea-g2p reads numbers in English between words without diacritics
        ("Lan mua 3 lon bia.", "lan mua ba lon bia."),
        ("Cho 2 kg cam.", "cho hai ki lô gam cam."),
    ],
)
def test_spoken_form(text, spoken):
    assert normalize_vi(text) == spoken


@pytest.mark.parametrize(
    "text",
    [
        "Tôi làm bài tập về nhà.",  # "tập" + "v" once matched an empty Roman numeral
        "Loài này được P. J. Lange mô tả.",
        "Anh ấy uống cà phê ở nhà.",
        "Hồ Hà đi hái hoa ở Hòa Hảo.",
    ],
)
def test_rules_leave_ordinary_text_alone(text):
    assert expand(text) == text


def test_spelled_out_date_survives_a_second_pass():
    once = normalize_vi("Phim ra mắt ngày 27 tháng 5 năm 2020 tại Mỹ.")
    assert "tháng năm năm hai nghìn" in once
    assert normalize_vi(once) == once


def _tones(text: str) -> list[str]:
    return [t for t in tokenize_ipa(phonemize_vi(text)) if t.startswith("<")]


def test_vietnamese_words_next_to_foreign_ones_stay_vietnamese():
    # sea-g2p alone reads these as English "bay", "sang" and "do".
    assert phonemize_vi("Anh ấy bay sang Iran.").split()[2:4] == ["bˈaj", "sˈaːŋ"]
    assert "dˈuː" not in phonemize_vi("Phim do Charlie Nguyễn đạo diễn.")
    assert _tones("An!") == ["<ngang>"]


@pytest.mark.parametrize(
    ("text", "tokens"),
    [
        ("Trời trong veo.", "v <ngang> ɛ -w"),  # sea-g2p: English "vee-oh"
        ("Theo qui định.", "k w <ngang> i"),  # without a vowel
        ("Bé vin tường.", "v <ngang> i -n"),  # with the tone of "vịn"
        ("Cùng một giuộc cả.", "z <nang_nhap> uə -k"),
    ],
)
def test_words_that_sea_g2p_reads_wrongly(text, tokens):
    assert tokens in " ".join(tokenize_ipa(phonemize_vi(text)))


def test_english_phrases_stay_english():
    assert phonemize_vi("Can you help me?").startswith("kˈæn")
    assert "ˈaɪ fˈoʊn" in phonemize_vi("Tôi mua iPhone mới.")


@pytest.mark.parametrize("sign", [".", "-", ",", "/"])
def test_long_number_chains_do_not_crash_sea_g2p(sign):
    assert normalize_vi(f"1{sign}" * 300).startswith("một, một")


@pytest.mark.parametrize(("text", "spoken"), [
    ("Mình là ViVut, bản ViVut-1.0.", "mình là vi vút, bản vi vút một chấm không."),
    ("Mình là ViVút, bản ViVút-1.0.", "mình là vi vút, bản vi vút một chấm không."),
    ("Dự án ViVút-TTS.", "dự án vi vút <en>t t s</en>."),
    ("VIVÚT", "vi vút."),
    ("Model Qwen-2.5 khá nhanh.", "model qwen hai chấm năm khá nhanh."),
    ("Llama-3.1-8B chạy được.", "llama ba chấm một tám bê chạy được."),
    ("Bản v1.5 ổn định hơn.", "bản vê một chấm năm ổn định hơn."),
    ("Mình dùng CX-5, F-16.", "mình dùng xê ích năm, ép mười sáu."),  # these were right before
    ("Xe BKS 29B-123.45 bị tạm giữ.", "xe biển kiểm soát hai mươi chín bê, một hai ba bốn năm bị tạm giữ."),
])
def test_names_with_a_version(text, spoken):
    assert normalize_vi(text) == spoken


SPOKEN = [
    # Two messages with everything at once
    ("Hẹn 7h30 T2 ngày 25/12 tại Q.1.", "hẹn bảy giờ ba mươi phút thứ hai ngày hai mươi lăm tháng mười hai tại quận một."),
    ("Mk k ăn cay đc, vs lại h cũng trễ r.", "mình không ăn cay được, với lại giờ cũng trễ rồi."),
    # Money
    ("Vay 2tr7/ng, trả 180tr.", "vay hai triệu bảy một người, trả một trăm tám mươi triệu."),
    ("Giá gốc 1.690K, còn ₫259.000.", "giá gốc một triệu sáu trăm chín mươi nghìn, còn hai trăm năm mươi chín nghìn đồng."),
    ("Thuê 100k-150k, lương 25-28k/h.", "thuê một trăm nghìn đến một trăm năm mươi nghìn, lương hai mươi lăm đến hai mươi tám nghìn một giờ."),
    # "VND" is said in full, "đ" and "₫" are not (decided by the project owner)
    ("Học phí 1.000.000 VND.", "học phí một triệu việt nam đồng."),
    ("Vé 50.000VNĐ/người, trẻ em 25,000 VND.", "vé năm mươi nghìn việt nam đồng một người, trẻ em hai mươi lăm nghìn việt nam đồng."),
    ("Từ 500.000-700.000 VND, gửi 5000 VND.", "từ năm trăm nghìn đến bảy trăm nghìn việt nam đồng, gửi năm nghìn việt nam đồng."),
    ("Thu 5 triệu đồng VND.", "thu năm triệu việt nam đồng."),
    ("Đơn vị tính: VNĐ.", "đơn vị tính, việt nam đồng."),
    ("Rau 45.000đ, cá 99.000₫, thịt 3 triệu đồng.", "rau bốn mươi lăm nghìn đồng, cá chín mươi chín nghìn đồng, thịt ba triệu đồng."),
    ("Vốn $1.5M, 20 USD/tháng.", "vốn một chấm năm triệu đô la, hai mươi đô la một tháng."),
    ("Phí ship 0đ, được 0đ.", "phí ship không đồng, được không điểm."),
    # Clock, days
    ("Từ 13h30-17h00, họp lúc 2:30pm.", "từ mười ba giờ ba mươi phút đến mười bảy giờ, họp lúc hai giờ ba mươi phút chiều."),
    ("Vào hồi 14 giờ 00 phút hôm nay.", "vào hồi mười bốn giờ hôm nay."),
    ("Họp T2,19:45 nhé.", "họp thứ hai, mười chín giờ bốn mươi lăm phút nhé."),  # a time directly behind a comma
    ("Phòng 20,19:45 bắt đầu.", "phòng hai mươi, mười chín giờ bốn mươi lăm phút bắt đầu."),
    ("Pha tỉ lệ 1,5:10.", "pha tỉ lệ một phẩy năm trên mười."),
    ("Mở cửa CN,8h.", "mở cửa chủ nhật, tám giờ."),
    ("Tàu chạy từ 5g đến 23g30.", "tàu chạy từ năm giờ đến hai mươi ba giờ ba mươi phút."),
    ("Clip dài 12:45, phút 12:35.", "clip dài mười hai phút bốn mươi lăm giây, phút mười hai giây ba mươi lăm."),
    ("Ảnh chụp 24 thg 12, 2026.", "ảnh chụp hai mươi bốn tháng mười hai năm hai nghìn không trăm hai mươi sáu."),
    ("Sinh ngày: 05/08/1990.", "sinh ngày, năm tháng tám năm một nghìn chín trăm chín mươi."),
    ("Ghi ngày/tháng/năm sinh.", "ghi ngày, tháng, năm sinh."),
    ("Mùa giải 2026/27 bắt đầu.", "mùa giải hai nghìn không trăm hai mươi sáu, hai mươi bảy bắt đầu."),
    # Codes, numbers that are partly hidden
    ("TK 10238xxx89 vừa nhận tiền.", "tài khoản một không hai ba tám, ích ích ích, tám chín vừa nhận tiền."),
    ("Mã mở tủ của bạn là 604718.", "mã mở tủ của bạn là sáu không bốn bảy một tám."),
    ("Khoản vay HĐ 2609-118842.", "khoản vay hợp đồng hai sáu không chín, một một tám tám bốn hai."),
    ("Toà S2.05, số máy 7HX2K93.", "toà ét hai chấm không năm, số máy bảy hát ích hai ca chín ba."),
    # Licence plates: every digit, without a word for the point (decided by the project owner)
    ("Xe 29B-123.45 và 51F 678.90.", "xe hai mươi chín bê, một hai ba bốn năm và năm mươi mốt ép, sáu bảy tám chín không."),
    ("Xe máy 59-X1 234.56, 59X1-234.56.", "xe máy năm mươi chín ích một, hai ba bốn năm sáu, năm mươi chín ích một, hai ba bốn năm sáu."),
    ("Biển 29B123.45, 30A – 012.34.", "biển hai mươi chín bê, một hai ba bốn năm, ba mươi a, không một hai ba bốn."),
    ("Gọi 1900 0000 88 nhé.", "gọi một chín không không, không không không không, tám tám nhé."),
    # What a slash and a dash mean
    ("Còn 7/42 bạn, 2/3 dân số.", "còn bảy trên bốn mươi hai bạn, hai phần ba dân số."),
    ("Vòng 1/8, đạt 8/10 điểm.", "vòng một phần tám, đạt tám trên mười điểm."),
    ("Ăn dưới 5g muối/ngày.", "ăn dưới năm gam muối một ngày."),
    ("Uống 10mg/kg/ngày, 200 kcal/100g.", "uống mười mi li gam trên ki lô gam trên ngày, hai trăm ki lô ca lo trên một trăm gam."),
    ("Máy 8/256GB, RAM 6.2/16GB.", "máy tám, hai trăm năm mươi sáu ghi ga bai, ram sáu chấm hai trên mười sáu ghi ga bai."),
    ("Tính 3/4 + 5/6 - 1/2 = 13/12.", "tính ba phần tư cộng năm phần sáu trừ một phần hai bằng mười ba phần mười hai."),
    ("Toạ độ 6°50'–12°00' vĩ Bắc.", "toạ độ sáu độ năm mươi phút đến mười hai độ vĩ bắc."),
    ("Hà Nội ở 21°01'B 105°51'Đ.", "hà nội ở hai mươi mốt độ một phút bắc một trăm lẻ năm độ năm mươi mốt phút đông."),
    # Abbreviations with several meanings
    ("Có ĐH, NL, MG; phí MG 1%.", "có điều hoà, nóng lạnh, máy giặt, phí môi giới một phần trăm."),
    ("Giá 6 tỷ TL, gần TL 8.", "giá sáu tỷ thương lượng, gần tỉnh lộ tám."),
    ("KS Mường Thanh, KS. Trần Bình.", "khách sạn mường thanh, kỹ sư trần bình."),
    ("Nộp hs photo, hs đi học.", "nộp hồ sơ photo, học sinh đi học."),
    ("Còn BH hãng, đóng phí BH.", "còn bảo hành hãng, đóng phí bảo hiểm."),
    ("Bài KT, KT 60x80cm (RxC).", "bài kiểm tra, kích thước sáu mươi nhân tám mươi xen ti mét, rộng, cao."),
    ("Ung thư GĐ 2, GĐ công ty.", "ung thư giai đoạn hai, giám đốc công ty."),
    ("Trường THCS&THPT Đông Đô.", "trường trung học cơ sở và trung học phổ thông đông đô."),
    ("Theo BS. Sau đó gặp BS. Hương.", "theo bác sĩ. sau đó gặp bác sĩ hương."),
    # A lone letter keeps the full stop of its sentence and has a name
    ("Hà Nội 11 độ C. Trời rét.", "hà nội mười một độ xê. trời rét."),
    ("Sách của J. K. Rowling hay.", "sách của giây ca rowling hay."),
    ("Khu Đ, chữ ă, chữ â.", "khu đê, chữ á, chữ ớ."),
    # Chat
    ("E mới tắm xong, a qua đón e nha.", "em mới tắm xong, anh qua đón em nha."),
    ("Bt j chưa, con H nghỉ việc r đó.", "biết gì chưa, con hát nghỉ việc rồi đó."),
    ("Có giao về Huế kg shop ơi?", "có giao về huế không shop ơi?"),
    ("Tôi e là không kịp.", "tôi e là không kịp."),
    # Sciences
    ("Giải x² - 5x + 6 = 0.", "giải ích bình phương trừ năm ích cộng sáu bằng không."),
    ("Ta có y' = 0 <=> x = 2.", "ta có y phẩy bằng không tương đương ích bằng hai."),
    ("Khi x → 0 thì V = 4/3πr³.", "khi ích tiến tới không thì vê bằng bốn phần ba pi rờ mũ ba."),
    ("Cho 5,6g Fe vào dd HCl 0,5M.", "cho năm phẩy sáu gam ép e vào dung dịch hát xê lờ không phẩy năm mờ."),
    ("2KOH + CO₂ → K₂CO₃ + H₂O", "hai ca ô hát cộng xê ô hai tạo thành ca hai xê ô ba cộng hát hai ô."),
    ("Ion Al³⁺, máu nhóm O+.", "ion a lờ ba cộng, máu nhóm ô cộng."),
    ("Nêm 2M đường, 1m tiêu.", "nêm hai muỗng canh đường, một muỗng cà phê tiêu."),
    ("Bé 8m+, thai 32w, sốt 38,5oC.", "bé tám tháng trở lên, thai ba mươi hai tuần, sốt ba mươi tám phẩy năm độ xê."),
    # Capitals
    ("FLASH SALE 50%, thẻ VISA.", "flash sale năm mươi phần trăm, thẻ visa."),
    ("TS. NGUYỄN VĂN A PHÁT BIỂU LÚC 8H30", "tiến sĩ nguyễn văn a phát biểu lúc tám giờ ba mươi phút."),
    ("KPI, OKR và BMI = 22.", "<en>k p i</en>, <en>o k r</en> và <en>b m i</en> bằng hai mươi hai."),
    # Typing mistakes
    ("Nguời ta nói đuợc, qúa hay.", "người ta nói được, quá hay."),
    # Technology
    ("Quay 4K@60fps, chip 155H.", "quay bốn ca, sáu mươi khung hình trên giây, chip một trăm năm mươi lăm hát."),
    ("Biết Node.js/Go, đọc file .pdf.", "biết node <en>j s</en>, go, đọc file chấm pê đê ép."),
]


@pytest.mark.parametrize(("text", "spoken"), SPOKEN)
def test_more_spoken_forms(text, spoken):
    assert normalize_vi(text) == spoken


@pytest.mark.parametrize(("text", "spoken"), [
    # Vietnamese without its marks, as in messages of banks and shops: "the", "it", "that" are no English there
    ("The tin dung duoi 4417 vua tra 1.289.000 VND.", "the tin dung duoi bốn bốn một bảy vua tra một triệu hai trăm tám mươi chín nghìn việt nam đồng."),
    ("Con it lam, gia 50.000d thoi.", "con it lam, gia năm mươi nghìn đồng thoi."),
    ("Thanks shop, 5 sao.", "thanks shop, năm sao."),
    ("iPhone 15 Pro", "i phone mười lăm pro."),
    # Codes, account and telephone numbers and plates there are read digit by digit, sums are not
    ("Ma OTP cua ban la 482913", "ma ô tê pê cua ban la bốn tám hai chín một ba."),
    ("Ma xac nhan: 7391", "ma xac nhan, bảy ba chín một."),
    ("Ma don hang 5842 dang giao", "ma don hang năm tám bốn hai dang giao."),
    ("So tai khoan 1903 5566 7788", "so tai khoan một chín không ba, năm năm sáu sáu, bảy bảy tám tám."),
    ("The tin dung duoi 4417", "the tin dung duoi bốn bốn một bảy."),
    ("The tin dung duoi 5000 dong", "the tin dung duoi năm nghìn dong."),
    ("Tong dai 1009, hotline 5000 dong", "tong dai một không không chín, hotline năm nghìn dong."),
    ("Bien so 51F-1234", "bien so năm mươi mốt ép, một hai ba bốn."),
    ("Ma gia la 5000 dong", "ma gia la năm nghìn dong."),
    # English, also when it is short
    ("Is it 12:39?", "is it twelve thirty nine?"),
    ("He is 12.", "he is twelve."),
    ("It costs $5.", "it costs five dollars."),
    ("The meeting is on 12 May.", "the meeting is on twelve may."),
    # The words that decide the language for sea-g2p are never said
    ("!!B2B", "<en>b two b</en>."),
    (". Is it 5?", "is it five?"),
    ("...", ""),
])
def test_texts_without_vietnamese_letters(text, spoken):
    assert normalize_vi(text) == spoken


@pytest.mark.parametrize(("text", "spoken"), [
    ("Tiền nhà là 3.500.000Đ, chưa tính điện.", "tiền nhà là ba triệu năm trăm nghìn đồng, chưa tính điện."),
    ("GIÁ CHỈ 299.000Đ", "giá chỉ hai trăm chín mươi chín nghìn đồng."),
    ("Giá 299.000 Đ/tháng", "giá hai trăm chín mươi chín nghìn đồng một tháng."),
    ("Pin 5000 mAh dùng hai ngày", "pin năm nghìn mi li am pe giờ dùng hai ngày."),
    ("Mã PIN 4829", "mã pin bốn tám hai chín."),
    ("Họp thứ 6,ngày 25/8", "họp thứ sáu, ngày hai mươi lăm tháng tám."),
    ("Hạn chót:ngày 3/4", "hạn chót, ngày ba tháng tư."),
])
def test_amounts_and_days_as_people_type_them(text, spoken):
    assert normalize_vi(text) == spoken


@pytest.mark.parametrize("code", ["VN215", "VN 215", "VN-215"])
@pytest.mark.parametrize("sentence", ["Chuyến bay {} đã hạ cánh.", "Vé về Huế là chuyến {}.", "Hãng báo {} bị hoãn.", "{} cất cánh lúc chín giờ."])
def test_one_flight_is_read_in_one_way(code, sentence):
    """ "vê en" and the number as a whole: the decision of the project owner."""
    assert normalize_vi(sentence.format(code)) == normalize_vi(sentence.format("vê en hai trăm mười lăm"))


@pytest.mark.parametrize(("text", "spoken"), [
    ("Chuyến VJ-123, VJ123 và VJ 123.", "chuyến vê giây một trăm hai mươi ba, vê giây một trăm hai mươi ba và vê giây một trăm hai mươi ba."),
    ("QH202 bay lúc 6h.", "qui hát hai trăm lẻ hai bay lúc sáu giờ."),
    ("Chuyến bay BL-6015 trễ.", "chuyến bay bê lờ sáu không một năm trễ."),
    ("VU-750 đi Phú Quốc.", "vê u bảy trăm năm mươi đi phú quốc."),
    ("Lịch bay VN215/216.", "lịch bay vê en hai trăm mười lăm, hai trăm mười sáu."),
    ("Chuyến bay SQ186 và TG-564.", "chuyến bay ét qui một trăm tám mươi sáu và tê gờ năm trăm sáu mươi bốn."),
    ("chuyến bay vn215 bị hoãn", "chuyến bay vê en hai trăm mười lăm bị hoãn."),
    ("Chuyến bay VN 050.", "chuyến bay vê en không năm không."),
    ("Chuyến VN 1105 lùi giờ.", "chuyến vê en một một không năm lùi giờ."),
    ("Chuyến VN 3 ngày 2 đêm.", "chuyến việt nam ba ngày hai đêm."),
    ("Chuyến VN 500.000 đồng.", "chuyến việt nam năm trăm nghìn đồng."),
    ("Ghế của anh là 12K.", "ghế của anh là mười hai ca."),
    ("Số ghế 27H và 27K.", "số ghế hai mươi bảy hát và hai mươi bảy ca."),
    ("Máy bay VN-A899 hạ cánh.", "máy bay vê en a tám trăm chín mươi chín hạ cánh."),
    ("Tàu bay mang số hiệu VN-A636.", "tàu bay mang số hiệu vê en a sáu trăm ba mươi sáu."),
    ("Vé VJ giá rẻ, vé VJ 123 giá rẻ.", "vé vê giây giá rẻ, vé vê giây một trăm hai mươi ba giá rẻ."),
    ("Thuê ghế 50K.", "thuê ghế năm mươi nghìn."),
])
def test_flights_and_seats(text, spoken):
    assert normalize_vi(text) == spoken


@pytest.mark.parametrize("text", [
    "Chỉ số VN30 tăng.", "VN-30 và VN-100 giảm.", "Đội U23 VN 2024 thắng.", "Giải VN 2025 bắt đầu.", "SEA Games VN-2021.", "Hệ toạ độ VN-2000.", "Tại VN 215 người được cứu.",
    "Bay về VN 215 khách.", "Chuyến bay VN 215 người ngồi kín.", "Sân bay ở VN 300 tỷ đồng.", "Từ VN 3 giờ bay.", "Nghị quyết 41/2017/QH14.", "Khoá QH 15 họp.", "Trả vé vào TK 1234 của hãng.", "Tiểu hành tinh 1999 VN106.",
])
def test_what_is_no_flight(text):
    assert "vê en" not in normalize_vi(text) and "tê ca" not in normalize_vi(text)


@pytest.mark.parametrize(("text", "spoken"), [
    ("Phòng HR gọi em lên.", "phòng hát a gọi em lên."),
    ("Chị làm HR Manager.", "chị làm hát a manager."),
    ("Bộ phận HR cần 2 người.", "bộ phận hát a cần hai người."),
])
def test_letters_with_a_name_of_their_own(text, spoken):
    assert normalize_vi(text) == spoken


def sounds(text: str) -> str:
    return " ".join(tokenize_ipa(phonemize_vi(text)))


@pytest.mark.parametrize(("word", "like"), [
    ("deadline", "đét lai"), ("backup", "béc ấp"), ("setup", "sét ấp"), ("font", "phông"), ("tour", "tua"), ("app", "áp"), ("bug", "bấc"), ("delay", "đi lây"), ("mic", "mích"),
    ("API", "ây pi ai"), ("KPI", "cây pi ai"), ("OT", "ô ti"), ("VPN", "vi pi en"), ("CEO", "xi i ô"), ("B2B", "bi tu bi"),
])
def test_loans_are_said_with_vietnamese_sounds(word, like):
    """Listeners did not understand these words from the English sounds, which the voices have hardly ever heard."""
    assert sounds(f"Còn {word} này nữa.") == sounds(f"Còn {like} này nữa.")
    assert word.lower() in normalize_vi(f"Còn {word} này nữa.").replace("<en>", "").replace("</en>", "").replace(" two ", "2").replace(" ", "")


def test_loans_with_a_plural_and_marks():
    assert sounds("Hai bugs, ba apps!") == sounds("Hai bấc, ba áp!")
    assert sounds("Quét QR code nhé.") == sounds("Quét kiu a cốt nhé.")
    assert " <ngang> ɔ -k" not in sounds("Căn hộ ở block A.") and "b l <sac_nhap> ɔ" in sounds("Căn hộ ở block A.")


def test_english_stays_english():
    sentence = "The team has a deadline and a backup."
    assert "<" not in sounds(sentence)
    assert sounds("Nó nói <en>I have a cat</en> đấy.").count("<") == sounds("Nó nói đấy.").count("<")
    for name in ("Facebook", "Google", "Boston", "Netflix"):
        assert "<" not in sounds(name)


def test_the_english_t_is_not_the_vietnamese_th():
    assert "t̪ ˈ i m" in sounds("Cả team đi ăn.") and "t̪ Y" not in sounds("Xe Toyota mới.")
    assert sounds("Cả team thêm người.").split().count("t") == 1  # only "thêm"
    assert "s t" in sounds("Bay tới Boston rồi.")


def test_tags_around_anything():
    for text in ("<en>a T5\ncode\nAI/ML. b</en>", "<en>QR</en> code", "<en></en> code", "r</en> code", "<en>team", "QR-code, QR CODE"):
        assert isinstance(sounds(text), str)


def test_every_sound_of_the_loans_is_known():
    known = set(textnorm_vi.VI_TOKEN_IDS) | set(";:,.!?—… ˈˌabdfhijklmnpstvwzæðŋɑɔəɛɡɣɪɲɹʃʊʌʒʤʧθᵊᵻxuoeycAIOWYT")
    for phones in [*textnorm_vi._LOANS.values(), *textnorm_vi._LETTERS_IN_ENGLISH.values()]:
        assert set(tokenize_ipa(phones)) <= known
        assert any(t in textnorm_vi.TONE_TOKENS for t in tokenize_ipa(phones))


def test_repair_does_not_depend_on_the_order_of_the_words():
    spoken = "mờ pê e gờ, mờ pê e gờ pê ét"
    assert textnorm_vi_rules.repair("MPEG, MPEGPS", spoken.replace("pê", "phê")) == spoken
    assert textnorm_vi_rules.repair("MPEGPS, MPEG", spoken.replace("pê", "phê")) == spoken


def test_the_day_is_named_once():
    assert "ngày ngày" not in expand("Họp thứ 6,ngày 25/8, và thứ 7,ngày 26/8/2026")


def test_an_answer_in_markdown():
    text = """## Gói cước

| Gói | Giá/tháng |
|---|---|
| **Pro** | 249.000đ |

- [x] Khách sạn 4*, xem [bảng giá](https://vivut.org/gia)
- Công thức: $S = \\pi r^2$

```python
print(1)
```
Xong."""
    assert read_text(text).split("\n") == [
        "gói cước.",
        "gói, giá một tháng.",
        "pro, hai trăm bốn mươi chín nghìn đồng.",
        "khách sạn bốn sao, xem bảng giá.",
        "công thức, ét bằng pi rờ bình phương.",
        "xong.",
    ]


def test_normalized_text_is_not_normalized_again():
    once = normalize_vi("Báo cáo KPI, sale up to 50%, lớp 4E vào học.")
    assert normalize_vi(once) == once
    assert phonemize_vi(once, normalized=True) == phonemize_vi("Báo cáo KPI, sale up to 50%, lớp 4E vào học.")


def test_the_first_column_of_the_rules_never_hides_a_match(monkeypatch):
    tests = (test_spoken_form, test_names_with_a_version)
    texts = [text for t in tests for text, _ in t.pytestmark[0].args[1]] + [text for text, _ in SPOKEN]
    held_out = Path(__file__).parents[3] / "data/vi/heldout.tsv"
    if held_out.exists():
        texts += [line.split("\t")[2] for line in held_out.read_text(encoding="utf-8").splitlines() if line.count("\t") > 1]
    with_column = [expand(text) for text in texts]
    monkeypatch.setattr(textnorm_vi_rules, "_NEEDS", [[] for _ in textnorm_vi_rules._RULES])  # try all rules
    assert [expand(text) for text in texts] == with_column


@pytest.mark.parametrize(("text", "spoken"), [
    ("đi <en> người <en>", "đi người."), ("người </en> đi", "người đi."), ("<en>", ""), ("<en><en>a", "a."),
    ("dùng <en>machine learning</en> <en> nhé", "dùng <en>machine learning</en> nhé."),
    ("<en>5 kg, <en>k p i</en> 3 kg", "năm ki lô gam, <en>k p i</en> ba ki lô gam."),
])
def test_a_language_tag_without_its_other_half_is_left_out(text, spoken):
    assert normalize_vi(text).strip(" ,") == spoken


def test_plain_sentences_are_normalized_as_sea_g2p_does():
    normalizer = textnorm_vi._pipeline().normalizer
    held_out = Path(__file__).parents[3] / "data/vi/heldout.tsv"
    texts = ["Thật không?", "Hay quá!", "Vâng ạ", "Mẹ nói: con về; ăn cơm.", "Trời đẹp, đi chơi thôi bạn ơi!"]
    if held_out.exists():
        texts += [line.split("\t")[2] for line in held_out.read_text(encoding="utf-8").splitlines() if line.count("\t") > 1]
    short = [(text, plain) for text in map(expand, texts) if (plain := textnorm_vi._plain(text)) is not None]
    assert len(short) > 0.7 * len(texts)
    assert [plain for _, plain in short] == [normalizer.normalize(text, punc_norm=True) for text, _ in short]
    assert textnorm_vi._plain("Hôm nay là lớp a") is textnorm_vi._plain("Đi xe AN toàn") is None


def test_no_text_makes_the_rules_fail():
    """Pieces of numbers, signs and short forms in any order. What fails here would stop the voice in the middle of a text."""
    pieces = (
        "0 00 1 7 24 59 100 2026 1.5 1,5 1.234 1,234.5 0912345678 12:30 7h30 7g 1/2 30/4 1-2 -5 +5 ² ₂ ½ a A đ Đ e k r T2 CN Q. TP. BS. XIV xxx <en> </en> <3 :D 😀 → . , ; : ? ! - – / | ( ) [ ] { } "
        "< > = + * x × ÷ % ° ' ’ \" ” @ # & _ ~ ^ $ € ₫ … mg/kg/ngày km/h 29A-123.45 100/2019/NĐ-CP a@b.c http://a.b/ H2O NaCl size tỉ mã là ngày năm"
    ).split(" ")
    rng = random.Random(1)
    for _ in range(3000):
        text = "".join(rng.choice(pieces) + rng.choice(["", "", " "]) for _ in range(rng.randint(1, 12)))
        expand(text)
        textnorm_vi_rules.without_markdown(text)
