"""How written Vietnamese is said: numbers, dates, units, abbreviations, chat language.

``expand`` puts everything that is not a plain word into words before sea-g2p sees the text. What a sign means is decided
by its form and by the words around it: "đường 3/2" is a date, "2/3 dân số" a share, "45/12 Lê Lợi" a house, "8/10 điểm" a
mark. sea-g2p then only spells unknown abbreviations and finds the English words. ``repair`` corrects its output.

The JavaScript version is generated from this file. Therefore the rules are a table, and the functions use nothing but
plain statements: no default arguments, no ``while``, no list in the place of a truth value.
"""
from __future__ import annotations

import re
from functools import lru_cache

_LOWER = "a-zàáảãạăằắẳẵặâầấẩẫậèéẻẽẹêềếểễệìíỉĩịòóỏõọôồốổỗộơờớởỡợùúủũụưừứửữựỳýỷỹỵđ"
_UPPER = "A-ZÀÁẢÃẠĂẰẮẲẴẶÂẦẤẨẪẬÈÉẺẼẸÊỀẾỂỄỆÌÍỈĨỊÒÓỎÕỌÔỒỐỔỖỘƠỜỚỞỠỢÙÚỦŨỤƯỪỨỬỮỰỲÝỶỸỴĐ"
_DAY = r"(?:0?[1-9]|[12]\d|3[01])"
_MONTH = r"(?:0?[1-9]|1[0-2])"
_YEAR = r"(?:1\d|2[01])\d\d"
_RECENT = r"(?:1[6-9]|20)\d\d"
_DASH = r"\s*[-–—−~]\s*"
_AMOUNT = r"\d+(?:[.,]\d+)*"  # a number with its marks

# -- abbreviations -----------------------------------------------------------------------------------

_TITLES = {
    "GS": "giáo sư", "PGS": "phó giáo sư", "TSKH": "tiến sĩ khoa học", "TS": "tiến sĩ", "ThS": "thạc sĩ", "Ths": "thạc sĩ", "NCS": "nghiên cứu sinh",
    "BSCKII": "bác sĩ chuyên khoa hai", "BSCKI": "bác sĩ chuyên khoa một", "BSCK2": "bác sĩ chuyên khoa hai", "BSCK1": "bác sĩ chuyên khoa một",
    "CKII": "chuyên khoa hai", "CKI": "chuyên khoa một", "CK2": "chuyên khoa hai", "CK1": "chuyên khoa một", "BSNT": "bác sĩ nội trú",
    "BS": "bác sĩ", "Bs": "bác sĩ", "DS": "dược sĩ", "ĐD": "điều dưỡng", "LS": "luật sư", "KTS": "kiến trúc sư", "KS": "kỹ sư", "HLV": "huấn luyện viên",
    "NSND": "nghệ sĩ nhân dân", "NSƯT": "nghệ sĩ ưu tú", "NGND": "nhà giáo nhân dân", "NGƯT": "nhà giáo ưu tú", "NS": "nghệ sĩ", "CN": "cử nhân",
    "TTND": "thầy thuốc nhân dân", "TTƯT": "thầy thuốc ưu tú",
}
_PLACES = {"Q": "quận", "P": "phường", "H": "huyện", "X": "xã", "Đ": "đường", "T": "tỉnh"}
_ABBREVIATIONS = {
    # The state, its offices and its papers
    "UBND": "uỷ ban nhân dân", "HĐND": "hội đồng nhân dân", "UBMTTQ": "uỷ ban mặt trận tổ quốc", "MTTQ": "mặt trận tổ quốc", "QH": "quốc hội",
    "ĐBQH": "đại biểu quốc hội", "UBTVQH": "uỷ ban thường vụ quốc hội", "VPQH": "văn phòng quốc hội", "VPCP": "văn phòng chính phủ",
    "TTCP": "thanh tra chính phủ", "TTg": "thủ tướng", "TƯ": "trung ương", "TW": "trung ương", "TBT": "tổng bí thư", "BCH": "ban chấp hành",
    "BCĐ": "ban chỉ đạo", "BTC": "ban tổ chức", "BGK": "ban giám khảo", "BQL": "ban quản lý", "BQLDA": "ban quản lý dự án", "BĐH": "ban điều hành",
    "BGĐ": "ban giám đốc", "BLĐ": "ban lãnh đạo", "HĐBT": "hội đồng bộ trưởng", "NQ": "nghị quyết", "NĐ": "nghị định", "QĐ": "quyết định",
    "BCA": "bộ công an", "BQP": "bộ quốc phòng", "BYT": "bộ y tế", "BNG": "bộ ngoại giao", "BGDĐT": "bộ giáo dục và đào tạo",
    "BKHCN": "bộ khoa học và công nghệ", "BKHĐT": "bộ kế hoạch và đầu tư", "BTNMT": "bộ tài nguyên và môi trường",
    "BNNPTNT": "bộ nông nghiệp và phát triển nông thôn", "BGTVT": "bộ giao thông vận tải", "BLĐTBXH": "bộ lao động thương binh và xã hội",
    "BTTTT": "bộ thông tin và truyền thông", "GTVT": "giao thông vận tải", "GDĐT": "giáo dục đào tạo", "TNMT": "tài nguyên môi trường",
    "KHCN": "khoa học công nghệ", "KHĐT": "kế hoạch đầu tư", "LĐTBXH": "lao động thương binh xã hội", "NNPTNT": "nông nghiệp phát triển nông thôn",
    "TTTT": "thông tin truyền thông", "TBXH": "thương binh xã hội", "VHTT": "văn hoá thể thao", "VHXH": "văn hoá xã hội",
    "VKS": "viện kiểm sát", "VKSND": "viện kiểm sát nhân dân", "VKSNDTC": "viện kiểm sát nhân dân tối cao", "TAND": "toà án nhân dân",
    "TANDTC": "toà án nhân dân tối cao", "TANDCC": "toà án nhân dân cấp cao", "THADS": "thi hành án dân sự", "CQĐT": "cơ quan điều tra",
    "CSĐT": "cảnh sát điều tra", "CSHS": "cảnh sát hình sự", "CSGT": "cảnh sát giao thông", "CSCĐ": "cảnh sát cơ động", "CSKV": "cảnh sát khu vực",
    "CSND": "cảnh sát nhân dân", "CAND": "công an nhân dân", "CATP": "công an thành phố", "ANTT": "an ninh trật tự", "ANQP": "an ninh quốc phòng",
    "QPAN": "quốc phòng an ninh", "ANTQ": "an ninh tổ quốc", "PCCC": "phòng cháy chữa cháy", "CNCH": "cứu nạn cứu hộ", "PCTT": "phòng chống thiên tai",
    "TKCN": "tìm kiếm cứu nạn", "QĐND": "quân đội nhân dân", "QĐNDVN": "quân đội nhân dân việt nam", "BĐBP": "bộ đội biên phòng", "BTL": "bộ tư lệnh",
    "BCHQS": "ban chỉ huy quân sự", "LLVT": "lực lượng vũ trang", "LLVTND": "lực lượng vũ trang nhân dân", "DQTV": "dân quân tự vệ",
    "NVQS": "nghĩa vụ quân sự", "TQLC": "thuỷ quân lục chiến", "BLHS": "bộ luật hình sự", "BLTTHS": "bộ luật tố tụng hình sự", "BLDS": "bộ luật dân sự",
    "BLTTDS": "bộ luật tố tụng dân sự", "BLLĐ": "bộ luật lao động", "KSV": "kiểm sát viên", "ĐTV": "điều tra viên", "ATGT": "an toàn giao thông",
    "TTATGT": "trật tự an toàn giao thông", "TNGT": "tai nạn giao thông", "TNLĐ": "tai nạn lao động", "ATLĐ": "an toàn lao động",
    "ATVSLĐ": "an toàn vệ sinh lao động", "GPLX": "giấy phép lái xe", "GPMB": "giải phóng mặt bằng", "TĐC": "tái định cư", "TTHC": "thủ tục hành chính",
    "CCHC": "cải cách hành chính", "DVC": "dịch vụ công", "CCCD": "căn cước công dân", "CMND": "chứng minh nhân dân", "CMTND": "chứng minh thư nhân dân",
    "CMT": "chứng minh thư", "HKTT": "hộ khẩu thường trú", "GKS": "giấy khai sinh", "ĐKKD": "đăng ký kinh doanh", "ĐKKH": "đăng ký kết hôn",
    "GPXD": "giấy phép xây dựng", "GPKD": "giấy phép kinh doanh", "GCN": "giấy chứng nhận", "GCNQSDĐ": "giấy chứng nhận quyền sử dụng đất",
    "QSDĐ": "quyền sử dụng đất", "NSNN": "ngân sách nhà nước", "KBNN": "kho bạc nhà nước", "QLNN": "quản lý nhà nước", "CBCC": "cán bộ công chức",
    "CBCCVC": "cán bộ công chức viên chức", "CCVC": "công chức viên chức", "CNVC": "công nhân viên chức", "CNVCLĐ": "công nhân viên chức lao động",
    "BHXH": "bảo hiểm xã hội", "BHYT": "bảo hiểm y tế", "BHTN": "bảo hiểm thất nghiệp", "ASXH": "an sinh xã hội", "BTXH": "bảo trợ xã hội",
    "NLĐ": "người lao động", "NSDLĐ": "người sử dụng lao động", "BHLĐ": "bảo hộ lao động", "HĐLĐ": "hợp đồng lao động", "XKLĐ": "xuất khẩu lao động",
    "LĐLĐ": "liên đoàn lao động", "CĐCS": "công đoàn cơ sở", "ĐTN": "đoàn thanh niên", "ĐVTN": "đoàn viên thanh niên", "TNCS": "thanh niên cộng sản",
    "TNTP": "thiếu niên tiền phong", "TNXP": "thanh niên xung phong", "LHPN": "liên hiệp phụ nữ", "HLHPN": "hội liên hiệp phụ nữ", "CCB": "cựu chiến binh",
    "NCT": "người cao tuổi", "NKT": "người khuyết tật", "KHHGĐ": "kế hoạch hoá gia đình", "XĐGN": "xoá đói giảm nghèo", "NTM": "nông thôn mới",
    "MTQG": "mục tiêu quốc gia", "KTXH": "kinh tế xã hội", "TDP": "tổ dân phố", "ĐCSVN": "đảng cộng sản việt nam", "ĐCS": "đảng cộng sản",
    "CHXHCN": "cộng hoà xã hội chủ nghĩa", "CHXHCNVN": "cộng hoà xã hội chủ nghĩa việt nam", "XHCN": "xã hội chủ nghĩa", "CNXH": "chủ nghĩa xã hội",
    "CNTB": "chủ nghĩa tư bản", "VNDCCH": "việt nam dân chủ cộng hoà", "VNCH": "việt nam cộng hoà", "QLVNCH": "quân lực việt nam cộng hoà",
    "CHDCND": "cộng hoà dân chủ nhân dân", "CHND": "cộng hoà nhân dân", "CHLB": "cộng hoà liên bang", "ĐCSTQ": "đảng cộng sản trung quốc",
    "LHQ": "liên hợp quốc", "HĐBA": "hội đồng bảo an", "ĐSQ": "đại sứ quán", "LSQ": "lãnh sự quán", "TCN": "trước công nguyên", "SCN": "sau công nguyên",
    "VN": "việt nam", "HN": "hà nội", "HCM": "hồ chí minh", "SG": "sài gòn", "BRVT": "bà rịa vũng tàu", "ĐBSCL": "đồng bằng sông cửu long",
    "ĐBSH": "đồng bằng sông hồng", "TP": "thành phố", "KTTV": "khí tượng thuỷ văn", "BĐKH": "biến đổi khí hậu", "CĐS": "chuyển đổi số", "ATTT": "an toàn thông tin",
    "TTXH": "trật tự xã hội", "QLHC": "quản lý hành chính", "CSQLHC": "cảnh sát quản lý hành chính", "TNHS": "trách nhiệm hình sự", "KNTC": "khiếu nại tố cáo",
    "PCTN": "phòng chống tham nhũng", "PCTP": "phòng chống tội phạm", "PCLB": "phòng chống lụt bão", "HCC": "hành chính công", "PVHCC": "phục vụ hành chính công",
    "CBCS": "cán bộ chiến sĩ", "ANCT": "an ninh chính trị", "BCT": "bộ chính trị", "UVBCT": "uỷ viên bộ chính trị", "UBKT": "uỷ ban kiểm tra", "BBT": "ban bí thư",
    "TGTW": "tuyên giáo trung ương",
    "VPĐK": "văn phòng đăng ký", "VPĐD": "văn phòng đại diện", "KTNN": "kiểm toán nhà nước", "NNMT": "nông nghiệp và môi trường", "BNNMT": "bộ nông nghiệp và môi trường",
    "SNNMT": "sở nông nghiệp và môi trường", "ĐTNN": "đầu tư nước ngoài", "GTCC": "giao thông công cộng", "BVTV": "bảo vệ thực vật", "GHPGVN": "giáo hội phật giáo việt nam", "TTXVN": "thông tấn xã việt nam",
    # Companies, banks, trade, houses
    "TNHH": "trách nhiệm hữu hạn", "CTCP": "công ty cổ phần", "TMCP": "thương mại cổ phần", "CP": "cổ phần", "DN": "doanh nghiệp",
    "DNTN": "doanh nghiệp tư nhân", "DNNN": "doanh nghiệp nhà nước", "DNNVV": "doanh nghiệp nhỏ và vừa", "DNVVN": "doanh nghiệp vừa và nhỏ",
    "HTX": "hợp tác xã", "TCT": "tổng công ty", "TGĐ": "tổng giám đốc", "PTGĐ": "phó tổng giám đốc", "GĐ": "giám đốc", "PGĐ": "phó giám đốc",
    "PCT": "phó chủ tịch", "HĐQT": "hội đồng quản trị", "HĐTV": "hội đồng thành viên", "ĐHĐCĐ": "đại hội đồng cổ đông", "ĐHCĐ": "đại hội cổ đông",
    "VĐL": "vốn điều lệ", "VCSH": "vốn chủ sở hữu", "TSCĐ": "tài sản cố định", "TSĐB": "tài sản đảm bảo", "TSBĐ": "tài sản bảo đảm",
    "BCTC": "báo cáo tài chính", "KQKD": "kết quả kinh doanh", "SVCK": "so với cùng kỳ", "SXKD": "sản xuất kinh doanh", "KD": "kinh doanh", "SX": "sản xuất",
    "XNK": "xuất nhập khẩu", "XK": "xuất khẩu", "NK": "nhập khẩu", "KDTM": "kinh doanh thương mại", "LN": "lợi nhuận", "LNST": "lợi nhuận sau thuế",
    "LNTT": "lợi nhuận trước thuế", "DTT": "doanh thu thuần", "GTGT": "giá trị gia tăng", "TNCN": "thu nhập cá nhân", "TNDN": "thu nhập doanh nghiệp",
    "TTĐB": "tiêu thụ đặc biệt", "GTGC": "giảm trừ gia cảnh", "MST": "mã số thuế", "HĐĐT": "hoá đơn điện tử", "HĐMB": "hợp đồng mua bán",
    "HĐKT": "hợp đồng kinh tế", "BBNT": "biên bản nghiệm thu", "BBBG": "biên bản bàn giao", "NCC": "nhà cung cấp", "NPP": "nhà phân phối",
    "KHDN": "khách hàng doanh nghiệp", "CSKH": "chăm sóc khách hàng", "NTD": "người tiêu dùng", "ĐVVC": "đơn vị vận chuyển", "CTV": "cộng tác viên",
    "NV": "nhân viên", "CNV": "công nhân viên", "CBNV": "cán bộ nhân viên", "CBCNV": "cán bộ công nhân viên", "NVBH": "nhân viên bán hàng",
    "NVKD": "nhân viên kinh doanh", "NVVP": "nhân viên văn phòng", "GDV": "giao dịch viên", "HCNS": "hành chính nhân sự", "KTT": "kế toán trưởng",
    "SPDV": "sản phẩm dịch vụ", "DV": "dịch vụ", "SL": "số lượng", "SLL": "số lượng lớn", "ĐG": "đơn giá", "ĐVT": "đơn vị tính", "STT": "số thứ tự",
    "CTKM": "chương trình khuyến mãi", "NVL": "nguyên vật liệu", "CCDC": "công cụ dụng cụ", "VP": "văn phòng", "PGD": "phòng giao dịch",
    "NH": "ngân hàng", "NHNN": "ngân hàng nhà nước", "NHTM": "ngân hàng thương mại", "NHTW": "ngân hàng trung ương",
    "NHCSXH": "ngân hàng chính sách xã hội", "TCTD": "tổ chức tín dụng", "TMĐT": "thương mại điện tử", "TMDV": "thương mại dịch vụ",
    "TTTM": "trung tâm thương mại", "QLTT": "quản lý thị trường", "QLDA": "quản lý dự án", "CĐT": "chủ đầu tư", "NĐT": "nhà đầu tư",
    "TTCK": "thị trường chứng khoán", "CTCK": "công ty chứng khoán", "TPDN": "trái phiếu doanh nghiệp", "UBCKNN": "uỷ ban chứng khoán nhà nước",
    "CCQ": "chứng chỉ quỹ", "CPH": "cổ phần hoá", "SHTT": "sở hữu trí tuệ", "BĐS": "bất động sản", "XD": "xây dựng", "VLXD": "vật liệu xây dựng",
    "MBKD": "mặt bằng kinh doanh", "VNXK": "việt nam xuất khẩu", "LĐPT": "lao động phổ thông", "LCB": "lương cơ bản", "NNT": "người nộp thuế", "CSVC": "cơ sở vật chất",
    "HĐTD": "hợp đồng tín dụng", "MSDN": "mã số doanh nghiệp", "NSLĐ": "năng suất lao động", "KPCĐ": "kinh phí công đoàn", "HHDV": "hàng hoá dịch vụ", "NLMT": "năng lượng mặt trời",
    "TSLĐ": "tài sản lưu động", "CPSX": "chi phí sản xuất", "CPBH": "chi phí bán hàng", "CPQLDN": "chi phí quản lý doanh nghiệp", "GVHB": "giá vốn hàng bán", "TTS": "thực tập sinh",
    "KCN": "khu công nghiệp", "KCX": "khu chế xuất", "KCNC": "khu công nghệ cao", "KKT": "khu kinh tế", "CCN": "cụm công nghiệp",
    "KĐT": "khu đô thị", "KĐTM": "khu đô thị mới", "KDC": "khu dân cư", "CHCC": "căn hộ chung cư", "CHDV": "căn hộ dịch vụ", "NOXH": "nhà ở xã hội",
    "NƠXH": "nhà ở xã hội", "SHR": "sổ hồng riêng", "SHCC": "sổ hồng chính chủ", "SĐCC": "sổ đỏ chính chủ", "DTSD": "diện tích sử dụng", "HXH": "hẻm xe hơi",
    "STK": "số tài khoản", "TK": "tài khoản", "MK": "mật khẩu", "SĐT": "số điện thoại", "ĐTDĐ": "điện thoại di động", "BKS": "biển kiểm soát",
    "HSD": "hạn sử dụng", "NSX": "ngày sản xuất", "HDSD": "hướng dẫn sử dụng", "NDT": "nhân dân tệ", "TCVN": "tiêu chuẩn việt nam", "QCVN": "quy chuẩn việt nam",
    # Schools
    "THPT": "trung học phổ thông", "THCS": "trung học cơ sở", "TNTHPT": "tốt nghiệp trung học phổ thông", "THPTQG": "trung học phổ thông quốc gia",
    "PTTH": "phổ thông trung học", "PTCS": "phổ thông cơ sở", "PTDT": "phổ thông dân tộc", "PTDTNT": "phổ thông dân tộc nội trú",
    "GDTX": "giáo dục thường xuyên", "GDNN": "giáo dục nghề nghiệp", "GDPT": "giáo dục phổ thông", "GDCD": "giáo dục công dân",
    "GDTC": "giáo dục thể chất", "GDQP": "giáo dục quốc phòng", "ĐH": "đại học", "CĐ": "cao đẳng", "ĐHQG": "đại học quốc gia",
    "ĐHQGHN": "đại học quốc gia hà nội", "ĐHBK": "đại học bách khoa", "ĐHSP": "đại học sư phạm", "ĐHKHTN": "đại học khoa học tự nhiên",
    "ĐHKTQD": "đại học kinh tế quốc dân", "KHTN": "khoa học tự nhiên", "KHXH": "khoa học xã hội", "KHXHNV": "khoa học xã hội và nhân văn",
    "HS": "học sinh", "SV": "sinh viên", "HSSV": "học sinh sinh viên", "HSG": "học sinh giỏi", "HV": "học viên", "NCS": "nghiên cứu sinh",
    "GV": "giáo viên", "GVCN": "giáo viên chủ nhiệm", "GVBM": "giáo viên bộ môn", "CBGV": "cán bộ giáo viên", "BGH": "ban giám hiệu",
    "PHT": "phó hiệu trưởng", "PHHS": "phụ huynh học sinh", "CMHS": "cha mẹ học sinh", "BTVN": "bài tập về nhà", "SGK": "sách giáo khoa",
    "SGV": "sách giáo viên", "SBT": "sách bài tập", "ĐTB": "điểm trung bình", "ĐTBC": "điểm trung bình chung", "ĐGNL": "đánh giá năng lực",
    "ĐGTD": "đánh giá tư duy", "KTX": "ký túc xá", "NCKH": "nghiên cứu khoa học", "KHKT": "khoa học kỹ thuật", "CNTT": "công nghệ thông tin",
    "TTNT": "trí tuệ nhân tạo", "QTKD": "quản trị kinh doanh", "TCNH": "tài chính ngân hàng", "SBD": "số báo danh", "CSDL": "cơ sở dữ liệu",
    "HĐH": "hệ điều hành", "MSSV": "mã số sinh viên", "GVHD": "giảng viên hướng dẫn", "ĐATN": "đồ án tốt nghiệp", "KLTN": "khoá luận tốt nghiệp",
    "CTĐT": "chương trình đào tạo", "GDMN": "giáo dục mầm non", "ĐHSPHN": "đại học sư phạm hà nội", "ĐHBKHN": "đại học bách khoa hà nội", "ĐHKHXHNV": "đại học khoa học xã hội và nhân văn", "ĐHNT": "đại học ngoại thương", "ĐHYD": "đại học y dược",
    "ĐHSPKT": "đại học sư phạm kỹ thuật", "PTHH": "phương trình hoá học", "ĐKTC": "điều kiện tiêu chuẩn", "ĐPCM": "điều phải chứng minh", "ĐKXĐ": "điều kiện xác định", "ƯCLN": "ước chung lớn nhất", "BCNN": "bội chung nhỏ nhất",
    # Health
    "BV": "bệnh viện", "BVĐK": "bệnh viện đa khoa", "TTYT": "trung tâm y tế", "TYT": "trạm y tế", "PK": "phòng khám", "PKĐK": "phòng khám đa khoa",
    "XN": "xét nghiệm", "KCB": "khám chữa bệnh", "ATTP": "an toàn thực phẩm", "VSATTP": "vệ sinh an toàn thực phẩm",
    "ATVSTP": "an toàn vệ sinh thực phẩm", "TPCN": "thực phẩm chức năng", "SXH": "sốt xuất huyết", "TMH": "tai mũi họng", "RHM": "răng hàm mặt",
    "HSCC": "hồi sức cấp cứu", "HSTC": "hồi sức tích cực", "PHCN": "phục hồi chức năng", "YHCT": "y học cổ truyền", "ĐTĐ": "đái tháo đường",
    "TBMMN": "tai biến mạch máu não", "NMCT": "nhồi máu cơ tim", "YTDP": "y tế dự phòng", "CSSK": "chăm sóc sức khoẻ", "KQXN": "kết quả xét nghiệm", "CĐHA": "chẩn đoán hình ảnh", "CTCH": "chấn thương chỉnh hình", "NVYT": "nhân viên y tế",
    "TVĐĐ": "thoát vị đĩa đệm", "SKSS": "sức khoẻ sinh sản",
    # Sport, press, daily life
    "VĐV": "vận động viên", "CĐV": "cổ động viên", "CLB": "câu lạc bộ", "ĐTQG": "đội tuyển quốc gia", "VCK": "vòng chung kết", "BK": "bán kết",
    "HCV": "huy chương vàng", "HCB": "huy chương bạc", "HCĐ": "huy chương đồng", "LĐBĐ": "liên đoàn bóng đá", "BXH": "bảng xếp hạng", "SVĐ": "sân vận động",
    "ĐKVĐ": "đương kim vô địch", "VĐQG": "vô địch quốc gia", "VĐTG": "vô địch thế giới", "TDTT": "thể dục thể thao", "HAGL": "hoàng anh gia lai",
    "SLNA": "sông lam nghệ an", "NXB": "nhà xuất bản", "PV": "phóng viên", "BTV": "biên tập viên", "KTV": "kỹ thuật viên", "QC": "quảng cáo",
    "MXH": "mạng xã hội", "CĐM": "cộng đồng mạng", "CAHN": "công an hà nội", "BLV": "bình luận viên", "LMHT": "liên minh huyền thoại", "VQG": "vườn quốc gia", "VD": "ví dụ", "OK": "ô kê", "PIN": "pin", "KTTT": "kinh tế thị trường",
    # These have several meanings: the common one, confirmed by the project owner. The rules before the table catch the others ("Sở GD", "sàn CK", "xuất HĐ").
    "CK": "chuyển khoản", "KH": "khách hàng", "SP": "sản phẩm", "HĐ": "hợp đồng", "GD": "giao dịch", "ĐK": "đăng ký", "BN": "bệnh nhân",
    "TT": "trung tâm", "TH": "trường hợp",
    # Also with several meanings; the rules before the table catch the rarer ones.
    "BH": "bảo hành", "KS": "khách sạn", "LH": "liên hệ", "KQ": "kết quả", "KN": "kinh nghiệm", "PH": "phụ huynh",
    # Said as letters, but not by the names that the letters have in a word: the decision of the project owner.
    "HR": "hát a", "VJ": "vê giây",
}
# Written in small letters they are clear as well, except where a word or a unit looks the same.
_SMALL = "|".join([k.lower() for k in _ABBREVIATIONS if len(k) > 2 and not re.search("[AEIOUYĂÂÊÔƠƯ]", k) and k not in ("NTM", "TTg", "DTT", "VCK", "TNTHPT", "CMT")])
# Parts of a document number such as "100/2019/NĐ-CP". Alone, most of them are ambiguous.
_DOCUMENT_CODES = {
    "NĐ": "nghị định", "QĐ": "quyết định", "NQ": "nghị quyết", "TT": "thông tư", "TTLT": "thông tư liên tịch", "CV": "công văn", "CT": "chỉ thị", "TB": "thông báo",
    "KH": "kế hoạch", "BC": "báo cáo", "HD": "hướng dẫn", "TTr": "tờ trình", "HS": "hồ sơ", "HĐ": "hợp đồng", "GP": "giấy phép", "CP": "chính phủ", "HĐTN": "hợp đồng thuê nhà", "HĐLĐ": "hợp đồng lao động",
    "UBND": "uỷ ban nhân dân", "HĐND": "hội đồng nhân dân", "HĐBT": "hội đồng bộ trưởng", "TW": "trung ương", "TTg": "thủ tướng", "BTC": "bộ tài chính",
    "BCT": "bộ công thương", "BXD": "bộ xây dựng", "BNV": "bộ nội vụ", "BTP": "bộ tư pháp", "BQP": "bộ quốc phòng", "BYT": "bộ y tế", "BCA": "bộ công an",
    "BVHTTDL": "bộ văn hoá thể thao và du lịch", "SYT": "sở y tế", "SGDĐT": "sở giáo dục và đào tạo", "SXD": "sở xây dựng", "STC": "sở tài chính",
    "NHNN": "ngân hàng nhà nước", "TCT": "tổng cục thuế", "TCHQ": "tổng cục hải quan", "BHXH": "bảo hiểm xã hội", "VPCP": "văn phòng chính phủ",
}

# -- chat language -----------------------------------------------------------------------------------

# Words with one common meaning. "k", "r", "j", "bn", "bt" and others need their neighbours, see _RULES.
_CHAT = {
    # people
    "mn": "mọi người", "mng": "mọi người", "ng": "người", "ngta": "người ta", "nta": "người ta", "ae": "anh em", "ac": "anh chị", "ace": "anh chị em", "cj": "chị",
    "cta": "chúng ta", "ngiu": "người yêu", "gđ": "gia đình", "mk": "mình", "mik": "mình", "mjk": "mình", "vk": "vợ", "ck": "chồng", "vck": "vợ chồng", "ny": "người yêu", "nyc": "người yêu cũ",
    "bme": "bố mẹ", "hs": "học sinh", "sv": "sinh viên", "gv": "giáo viên", "nv": "nhân viên",
    # no, yes, when, how
    "hk": "không", "khg": "không", "kbt": "không biết", "kbh": "không bao giờ", "ksao": "không sao", "kp": "không phải", "vc": "vợ chồng", "onl": "online", "kcj": "không có gì", "kcgi": "không có gì", "chs": "chẳng hiểu sao", "klq": "không liên quan", "kđc": "không được", "đc": "được", "dc": "được", "đr": "đúng rồi", "ch": "chưa",
    "cx": "cũng", "cug": "cũng", "nx": "nữa", "trc": "trước", "trg": "trong", "vs": "với", "ms": "mới", "đg": "đang", "dg": "đang", "đag": "đang", "xog": "xong",
    "nhg": "nhưng", "nhưg": "nhưng", "nhma": "nhưng mà", "nma": "nhưng mà", "nmà": "nhưng mà", "ntn": "như thế nào", "nhtn": "như thế nào", "ntnay": "như thế này", "ntnao": "như thế nào", "tnao": "thế nào", "tnay": "thế này", "nvay": "như vậy", "trog": "trong", "jì": "gì", "nka": "nha",
    "bnhiu": "bao nhiêu", "bnhiêu": "bao nhiêu", "hnay": "hôm nay", "hnai": "hôm nay", "hqua": "hôm qua", "hnao": "hôm nào", "bjo": "bây giờ", "bgio": "bây giờ",
    "bh": "bây giờ", "zậy": "vậy", "dzậy": "vậy", "vz": "vậy", "ak": "à", "wá": "quá",
    # to do, to say, to feel
    "lm": "làm", "hc": "học", "nch": "nói chuyện", "ns": "nói", "bik": "biết", "thik": "thích", "thix": "thích", "zui": "vui", "ktra": "kiểm tra", "cbi": "chuẩn bị",
    "đki": "đăng ký", "đky": "đăng ký", "đkí": "đăng ký", "đký": "đăng ký", "ttoan": "thanh toán", "ttoán": "thanh toán", "trl": "trả lời", "tl": "trả lời",
    "tloi": "trả lời", "tlời": "trả lời", "gthich": "giải thích", "gthích": "giải thích", "gthiệu": "giới thiệu", "hdan": "hướng dẫn", "hdẫn": "hướng dẫn",
    "qa": "qua", "qtam": "quan tâm", "qtâm": "quan tâm", "qtrong": "quan trọng", "qtrọng": "quan trọng", "qđịnh": "quyết định", "sdung": "sử dụng", "sdụng": "sử dụng",
    "tgia": "tham gia", "xly": "xử lý", "xlý": "xử lý", "cmon": "cảm ơn", "cmơn": "cảm ơn", "tks": "cảm ơn", "thks": "cảm ơn", "tnx": "cảm ơn", "sr": "xin lỗi",
    "xl": "xin lỗi", "pls": "làm ơn", "plz": "làm ơn", "dth": "dễ thương", "dthw": "dễ thương", "dthương": "dễ thương", "bth": "bình thường", "bthg": "bình thường", "bthường": "bình thường", "nn": "ngủ ngon", "hh": "hi hi",
    # things
    "sdt": "số điện thoại", "sđt": "số điện thoại", "đt": "điện thoại", "sp": "sản phẩm", "sz": "size", "cmt": "bình luận", "kb": "kết bạn", "nt": "nhắn tin",
    "tn": "tin nhắn", "ib": "inbox", "cf": "cà phê", "ts": "trà sữa", "đthoai": "điện thoại", "đthoại": "điện thoại", "vde": "vấn đề", "vđ": "vấn đề", "vđề": "vấn đề", "tgian": "thời gian", "tg": "thời gian", "kq": "kết quả",
    "kquả": "kết quả", "sn": "sinh nhật", "snvv": "sinh nhật vui vẻ", "ttin": "thông tin", "cviệc": "công việc", "ctrình": "chương trình", "lquan": "liên quan",
    "bv": "bệnh viện", "đh": "đại học", "hn": "hà nội", "sg": "sài gòn", "hcm": "hồ chí minh", "tk": "tài khoản", "fb": "facebook", "zl": "zalo", "gg": "google",
}
# Replies and sounds of a conversation that sea-g2p reads as English: "alô" as "al-o", "hihi" as "hi-hai".
_SPOKEN = {
    "alo": "a lô", "alô": "a lô", "ok": "ô kê", "oke": "ô kê", "oki": "ô kê", "okê": "ô kê", "ôkê": "ô kê", "okie": "ô kê", "okay": "ô kê",
    "okela": "ô kê la", "hjhj": "hi hi", "hic": "hích", "hix": "hích", "uk": "ừ", "uh": "ừ", "ukm": "ừm",
}
# Single letters for "you" and "I", only next to other chat words: elsewhere they are names of things.
_PRONOUNS = {"t": "tớ", "m": "mày", "b": "bạn", "e": "em", "a": "anh", "c": "chị"}
_CHAT_SIGNS = (
    "đc|dc|ko|k0|mn|mng|mk|ntn|cx|trc|nt|ib|cf|hnay|hnao|hqua|bjo|bgio|bh|bn|bt|lm|nhma|nch|vk|ck|ngta|rep|sdt|ac|ae|hc|nx|ny|ch|vs|stk|tks|hk|sr|klq|dth|ktra|sn|inbox"
).split("|")
_CHAT_WORD = re.compile(r"(?<![\w.,/-])(?:" + "|".join([*_CHAT_SIGNS, *[w.capitalize() for w in _CHAT_SIGNS]]) + r")(?![\w/-])")
_CHAT_LETTER = re.compile(rf"(?<![\w.,/-])(?:[kr](?=\s+[{_LOWER}]{{2,}}|\s*[?!.,]|$)|[jz](?=\s*[?!.,]|\s+[{_LOWER}]|$))(?![\w/-])")
_CHAT_ME = re.compile(
    r"(?<![\w.,/-])(?<!chỉ )(?<!Chỉ )(?<!lo )(?<!một )(?<!hai )(?<!bốn )(?<!sáu )(?<!bảy )(?<!tám )(?<!chín )(?<!mười )[Ee]\s+(?:mới|nha|nhé|đang|sẽ|đã|có|không|ko|gửi|cũng|xin|chưa|muốn|cần|thích|biết|hỏi|lên|về|đi|ra|vào|ở|làm|thấy|nghĩ|qua|cảm ơn|ơi|ạ|vừa|còn|với|yêu|nhớ|thương|hứa|bị|"
    r"được|tính|định|phải|chào|ngủ|ăn|học|mua|đặt|lấy|nhận|chuyển|đợi|chờ|gọi|nhắn|báo|check|ship|giao|bán|để|hiểu|nói|kêu|bảo|tới|đón|đưa|cho|rảnh|bận|mệt|đau|giận|buồn|vui|tư vấn|tên|"
    r"tưởng|quên|xem|nghe|dùng|thử|trả|cọc|chốt|fix|up|hết|lỡ|kiểm tra|giữ|giảm)\b|\b(?:cho|đón|với|nhớ|bên|giúp|gửi|nói|hỏi|gọi|nhắn|yêu|để|chờ|đợi|thương|tặng|chở|nhờ|tụi|bọn|của)\s+e(?![\w/-])"
)
# A single letter after these words is a letter, not a word of a chat.
_NAMED = "vitamin|hepatitis|gan|độ|lớp|loại|hạng|nhóm|câu|khối|size|sz|toà|tòa|phòng|điểm|máu|chữ|của|số|trị|biến|trục|cạnh|góc|đỉnh|hàng|cột|bảng|phần|ý|đáp án|tập|block|khu|lô|dãy|cổng|nhà|tầng|đường|bước|mục|chỉ số|kính|bằng|là|âm|giọng|và|theo|x,|a,"

# -- numbers and units -------------------------------------------------------------------------------

_PLAIN_UNITS = {
    "km": "ki lô mét", "Km": "ki lô mét", "KM": "ki lô mét", "dm": "đề xi mét", "cm": "xen ti mét", "mm": "mi li mét", "nm": "na nô mét", "µm": "mic rô mét",
    "μm": "mic rô mét", "m": "mét", "kg": "ki lô gam", "Kg": "ki lô gam", "KG": "ki lô gam", "g": "gam", "gr": "gam", "mg": "mi li gam", "µg": "mic rô gam",
    "μg": "mic rô gam", "mcg": "mic rô gam", "ha": "héc ta", "l": "lít", "L": "lít", "ml": "mi li lít", "mL": "mi li lít", "ML": "mi li lít", "Ml": "mi li lít",
    "dl": "đề xi lít", "dL": "đề xi lít", "cc": "xê xê", "W": "oát", "w": "oát", "kW": "ki lô oát", "KW": "ki lô oát", "kw": "ki lô oát", "MW": "mê ga oát",
    "mW": "mi li oát", "GW": "ghi ga oát", "Wh": "oát giờ", "kWh": "ki lô oát giờ", "KWh": "ki lô oát giờ", "kwh": "ki lô oát giờ", "MWh": "mê ga oát giờ",
    "V": "vôn", "v": "vôn", "kV": "ki lô vôn", "KV": "ki lô vôn", "mV": "mi li vôn", "kVA": "ki lô vôn am pe", "KVA": "ki lô vôn am pe",
    "mA": "mi li am pe", "mAh": "mi li am pe giờ", "mah": "mi li am pe giờ", "Ah": "am pe giờ", "Ω": "ôm", "kΩ": "ki lô ôm", "Hz": "héc", "hz": "héc", "HZ": "héc",
    "kHz": "ki lô héc", "KHz": "ki lô héc", "MHz": "mê ga héc", "Mhz": "mê ga héc", "GHz": "ghi ga héc", "Ghz": "ghi ga héc", "Pa": "pát can",
    "kPa": "ki lô pát can", "MPa": "mê ga pát can", "atm": "át mốt phe", "mmHg": "mi li mét thuỷ ngân", "mmhg": "mi li mét thuỷ ngân",
    "J": "jun", "kJ": "ki lô jun", "cal": "ca lo", "Cal": "ca lo", "kcal": "ki lô ca lo", "Kcal": "ki lô ca lo", "KB": "ki lô bai", "kB": "ki lô bai",
    "MB": "mê ga bai", "Mb": "mê ga bai", "mb": "mê ga bai", "GB": "ghi ga bai", "Gb": "ghi ga bai", "gb": "ghi ga bai", "TB": "tê ra bai", "Tb": "tê ra bai",
    "tb": "tê ra bai", "Mbps": "mê ga bít trên giây", "mbps": "mê ga bít trên giây", "Gbps": "ghi ga bít trên giây", "Kbps": "ki lô bít trên giây",
    "kbps": "ki lô bít trên giây", "MP": "mê ga pích xeo", "px": "pích xeo", "fps": "khung hình trên giây", "rpm": "vòng trên phút", "dB": "đề xi ben",
    "HP": "mã lực", "hp": "mã lực", "Nm": "niu tơn mét", "kN": "ki lô niu tơn", "lm": "lu men", "bpm": "nhịp trên phút", "ppm": "phần triệu", "BTU": "bê tê u",
    "GWh": "ghi ga oát giờ", "TWh": "tê ra oát giờ", "Wp": "oát pích", "kWp": "ki lô oát pích", "UI": "u i", "s": "giây", "ms": "mi li giây", "h": "giờ", "ph": "phút", "p": "phút", "mol": "mol", "mmol": "mi li mol",
    "μmol": "mic rô mol", "µmol": "mic rô mol", "IU": "i u", "oz": "ao xơ", "lbs": "pao", "lb": "pao", "ft": "phít", "mi": "dặm", "mph": "dặm trên giờ",
    "°C": "độ xê", "°c": "độ xê", "ºC": "độ xê", "℃": "độ xê", "°F": "độ ép", "°K": "độ ca", "°": "độ", "%": "phần trăm", "‰": "phần nghìn",
}
_POWERS = {"²": "vuông", "2": "vuông", "³": "khối", "3": "khối"}
_UNITS = {**{k + p: f"{_PLAIN_UNITS[k]} {n}" for k in ("km", "dm", "cm", "mm", "m", "Km", "KM", "ft", "mi") for p, n in _POWERS.items()}, "M2": "mét vuông", "M²": "mét vuông",
          **_PLAIN_UNITS}
_UNIT = "|".join(sorted([re.escape(k) for k in _UNITS], key=len, reverse=True))
# After "/", as in "km/h", "mg/kg/ngày", "người/km²".
_PER = {**{k: v for k, v in _UNITS.items() if k not in ("V", "v", "W", "w", "J", "°", "%", "‰")}, "s2": "giây bình phương", "s²": "giây bình phương",
        **{w: w for w in ("giây", "phút", "giờ", "ngày", "đêm", "tuần", "tháng", "năm", "người", "lần", "liều", "lít", "mét", "mét vuông")}}
_PER_UNIT = "|".join(sorted([re.escape(k) for k in _PER], key=len, reverse=True))
# Nouns after "/" that take "một": "35k/ly", "2 lần/ngày".
_EACH = (
    "ngày|đêm|tuần|tháng|quý|năm|giờ|phút|tiếng|buổi|ca|tiết|ngày đêm|lần|lượt|chuyến|chiều|vòng|người|khách|bé|học sinh|sinh viên|nhân viên|hộ|đầu người|"
    "cái|chiếc|con|quả|trái|củ|bó|cây|chậu|bông|cành|kg|ký|kí|cân|lạng|yến|tạ|tấn|lít|ly|cốc|chén|bát|tô|đĩa|phần|suất|dĩa|chai|lon|hộp|hũ|lọ|gói|túi|bao|"
    "thùng|bịch|vỉ|viên|ống|tuýp|cặp|đôi|bộ|set|combo|chục|tá|cuốn|quyển|tập|tờ|trang|bản|bài|câu|từ|phòng|căn|nền|lô|sào|mẫu|công|ha|mét|km|m|m2|m²|m3|m³|"
    "vé|đơn|sản phẩm|mẻ|lớp|khoá|khóa|môn|kỳ|tín chỉ|trận|hiệp|mùa|xe|máy|ổ|miếng|cuộn|kiện|cont|container|USD|đô|chỉ|lượng|cây vàng|kWh|kwh|số|SP|sp|tháng/người|nồi|bạn|ounce|khoá học|khóa học|ly|suất ăn|thành viên|tài khoản|thiết bị|phút gọi|hs|sv"
)
_DIGITS = "không một hai ba bốn năm sáu bảy tám chín".split()


def _spell(digits: str) -> str:
    """ "405" -> "bốn không năm" """
    return " ".join([_DIGITS[int(c)] for c in digits if c.isdigit()])


def _hundreds(n: int, full: bool) -> str:
    """0 to 999; ``full`` also says the empty hundreds: "không trăm lẻ năm"."""
    hundred, ten, one = n // 100, n // 10 % 10, n % 10
    out = f"{_DIGITS[hundred]} trăm " if hundred > 0 or full else ""
    if ten == 0:
        if one == 0:
            return out.strip()
        return out + ("lẻ " if out != "" else "") + _DIGITS[one]
    out = out + ("mười" if ten == 1 else f"{_DIGITS[ten]} mươi")
    if one == 0:
        return out
    return f"{out} {'mốt' if one == 1 and ten > 1 else 'lăm' if one == 5 else _DIGITS[one]}"


def _groups(n: int, inner: bool) -> str:
    """Below one billion; ``inner`` when a number of billions stands before it."""
    millions, thousands, ones = n // 1000000, n // 1000 % 1000, n % 1000
    out = f"{_hundreds(millions, inner)} triệu" if millions > 0 else ""
    if thousands > 0:
        out = f"{out} {_hundreds(thousands, inner or n >= 1000000)} nghìn"
    if ones > 0:
        out = f"{out} {_hundreds(ones, inner or n >= 1000)}"
    return out.strip()


def _integer(digits: str) -> str:
    """A number of any size; digit by digit when it starts with a zero ("007")."""
    if len(digits) > 1 and digits[0] == "0":
        return _spell(digits)
    if len(digits) > 9:
        rest = _groups(int(digits[-9:]), True)
        return f"{_integer(digits[:-9])} tỷ {rest}".strip()
    return _groups(int(digits), False) or "không"


def _decimals(digits: str) -> str:
    """The digits after the comma, one by one; a last five is "lăm" as in "ba phẩy hai lăm"."""
    out = _spell(digits)
    return out[:-3] + "lăm" if len(digits) > 1 and digits[-1] == "5" and digits[-2] != "0" else out


def _amount(text: str) -> str:
    """ "1.250.000", "9,660,320", "12,35", "3.5", "1.0.4", "2024" in words."""
    if re.fullmatch(r"\d{1,3}(?:\.\d{3})+(?:,\d+)?", text):
        text = text.replace(".", "")
    elif re.fullmatch(r"\d{1,3}(?:,\d{3}){2,}(?:\.\d+)?|\d{1,3}(?:,\d{3})+\.\d+", text):
        text = text.replace(",", "").replace(".", ",")
    if re.fullmatch(r"\d+,\d+", text):
        whole, part = text.split(",")
        part = part.rstrip("0")
        return f"{_integer(whole)} phẩy {_decimals(part)}" if part != "" else _integer(whole)
    if re.fullmatch(r"\d+\.\d+", text):
        whole, part = text.split(".")
        return f"{_integer(whole)} chấm {_decimals(part)}"
    if "." in text or "," in text:  # a version, an address of a computer, a list without spaces
        words = " chấm " if "." in text else ", "
        return words.join([_spell(p) if len(p) > 2 else _integer(p) for p in re.split("[.,]", text)])
    return _integer(text)


def _number(m: re.Match) -> str:
    """A number that no rule has taken. Seven digits and more are a code, unless they are round."""
    text = m["number"]
    if len(text) > 6 and text.isdigit() and not text.endswith("000"):
        return _spell(text)
    return ("âm " if m["minus"] else "") + _amount(text)


def _quantity(m: re.Match) -> str:
    """ "2,5kg", "60 km/h", "10mg/kg/ngày" """
    number = m["number"]
    if "." in number and not re.fullmatch(r"\d{1,3}(?:\.\d{3})+(?:,\d+)?", number):
        number = number.rstrip("0").rstrip(".")  # "2.0%" is "hai phần trăm"
    out = f"{'âm ' if m['minus'] else ''}{_amount(number)} {_UNITS[m['unit']]}"
    for unit in (m["per"] or "").split("/"):
        if unit != "":
            out = f"{out} trên {_PER.get(unit, unit)}"
    return out


def _ordinal(m: re.Match) -> str:
    """ "thứ 1", "thứ 4", "hạng 1" """
    return f"{m[1]} {'nhất' if m[2] == '1' else 'tư'}"

# -- what the words around a sign say about it -------------------------------------------------------

# "2/9 tới" and "2/3 dân số": words that make a day or a share out of two numbers.
_DAY_BEFORE = re.compile(
    r"(?:^|[\s(,;:])(?:ngày|hôm|sáng|trưa|chiều|tối|đêm|khuya|mùng|mồng|rằm|lễ|dịp|nghỉ lễ|sinh nhật|quốc khánh|giải phóng|cách mạng|kỷ niệm|kỉ niệm|giỗ|khai giảng|"
    r"công viên|bệnh viện|quảng trường|đường|phố|phường|chợ|cầu|thứ [2-7]|thứ (?:hai|ba|tư|năm|sáu|bảy)|chủ nhật)(?: nay| qua| mai| này| kia| tới| tuần này| tuần sau)?[\s,:(]*$",
    re.I,
)
# After these words the day needs no "ngày".
_DAY_NAMED = re.compile(
    r"(?:^|[\s(,;:])(?:ngày|hôm|mùng|mồng|rằm|sáng|trưa|chiều|tối|đêm|khuya|lễ|dịp|nghỉ|kỷ niệm|kỉ niệm|quốc khánh|giải phóng|cách mạng|giỗ|tết|đường|phố|phường|chợ|cầu|"
    r"công viên|bệnh viện|quảng trường|trước|sau|từ|đến|tới)\s+$", re.I
)
_DAY_MAYBE = re.compile(r"(?:^|[\s(])(?:từ|đến|tới|trước|sau|qua|hết|vào|nghỉ|đợt|hạn|hẹn|bắt đầu|kết thúc|khai trương|diễn ra|tổ chức|nay|mai|kia|này|họp|cưới|thi|gặp)[\s,:(]*$", re.I)
_DAY_AFTER = re.compile(r"^\)?\s*(?:này|tới|vừa rồi|vừa qua|năm nay|năm ngoái|năm sau|hằng năm|hàng năm|âm lịch|dương lịch|âm|AL|DL|tại|lúc)\b", re.I)
_HOUSE_BEFORE = re.compile(r"(?:^|[\s(,:])(?:số nhà|nhà số|nhà|ngõ|ngách|hẻm|kiệt|lô|căn|căn hộ|địa chỉ|số|(?<!giỗ )tổ|lớp|biển số|quyết định|công văn)[\s:]+$", re.I)
_STREET_AFTER = re.compile(rf"^[A-Z]?,?\s+(?:đường|phố|Đường|Phố|hẻm|ngõ|khu phố|ấp|[{_UPPER}][{_LOWER}]+\s[{_UPPER}][{_LOWER}]+)")
_SHARE_BEFORE = re.compile(r"(?:^|\s)(?:khoảng|gần|hơn|chiếm|còn|bằng|quá|mất|giảm|tăng|mới|đạt|chỉ|được|uống|thêm|lấy|dùng|cần|ăn|mua)\s+$", re.I)
_SHARE_AFTER = re.compile(
    r"^\s+(?:số|dân|diện tích|tổng|cốc|chén|bát|muỗng|thìa|lít|quả|trái|cái|chiếc|giá|thời gian|quãng|thế giới|trong|của|lượng|học sinh|phần|khối|chặng|"
    r"thu nhập|lương|ngân sách|doanh thu|người|nước|bề mặt|cơ thể|hành trình|phiếu|đại biểu|tài sản|thế kỷ|ly|chai|gói|ổ|củ|viên|miếng|đĩa|hộp|lon|giờ|tiếng|"
    r"kg|ký|cân|lớp|đường|công việc|sản lượng|nhân viên|gia đình|khách)\b", re.I
)
_MARK_BEFORE = re.compile(r"(?:điểm|được|đạt|chấm|đúng|trả lời|xếp|hạng|thứ|top|trúng|bắn|câu)\s+(?:thứ\s+)?$", re.I)
_SPORT_BEFORE = re.compile(
    r"\b(?:tỉ số|tỷ số|thắng|thua|hoà|hòa|dẫn|gỡ|hạ|đè bẹp|đánh bại|vượt qua|kết quả|chung cuộc|hiệp|séc|sét|set|ván|game|tie-?break|loạt|luân lưu|bóng đá|sân nhà|sân khách|"
    r"lượt đi|lượt về|bán kết|chung kết|tứ kết|vòng bảng|cầm chân|chia điểm|đoán|kết thúc|phút \d+|ghi bàn|trận)\b[^.!?;\n]*$", re.I
)
_SUM_BEFORE = re.compile(r"(?:[=+×*÷]\s*|\b(?:tính|phép tính|phép trừ|bằng)\s+|(?:\d|\))\s+(?:nhân|chia|cộng|trừ)\s+)\(?$", re.I)
_SUM_AFTER = re.compile(r"^\s*\)?\s*(?:[=×÷*]|\+\s*\d|(?:nhân|chia|cộng|trừ)\s+[\d(])")
_SUM = re.compile("[=²³√^≥≤<>|]")  # a text with one of these can hold variables
# What can be counted: "2-3 ngày" is a range.
_COUNTED = (
    "ngày|tuần|tháng|năm|lần|giờ|tiếng|phút|giây|người|tuổi|cái|chiếc|con|quả|bữa|viên|trang|câu|bài|điểm|phòng|tầng|cuốn|quyển|chai|ly|cốc|thìa|muỗng|độ|nghìn|ngàn|"
    "triệu|tỷ|tỉ|đồng|việt nam đồng|học sinh|đêm|buổi|bước|khách|chỗ|ghế|màu|loại|kiểu|size|món|suất|phần|hộp|gói|thùng|bao|túi|cây|bông|trái|củ|miếng|lát|nhánh|tép|bó|giọt|"
    "ca|vụ|đợt|chuyến|xe|căn|nhà|hộ|gia đình|em|bé|bạn|anh|chị|nhân viên|công nhân|sinh viên|thành viên|đại biểu|đội|nhóm|lớp|tổ|bàn|dòng|từ(?! (?:phút|đầu|khi|lúc|tay|chấm|hiệp))|chữ|ký tự|số|"
    "km|cây số|mét|cân|ký|kí|lạng|gam|lít|tấn|tạ|yến|sào|mẫu|công|héc ta|phần trăm|inch|bậc|cấp|giai đoạn|vòng|hiệp|trận|bàn thắng|đô|chục|tá|đôi|cặp|bộ|"
    "tín chỉ|môn|tiết|cổ phiếu|sản phẩm|đơn|kiện|bình|ống|vỉ|liều|mũi|nhịp|nơi|vị trí|dặm|hải lý|vạn|k|tr"
)
_COUNT_AFTER = re.compile(rf"^\s?(?:(?:{_COUNTED})\b|(?:{_UNIT})(?![\w²³]))", re.I)
_HOLIDAYS = ("14/2", "3/2", "8/3", "26/3", "10/3", "30/4", "1/5", "19/5", "1/6", "27/7", "19/8", "2/9", "5/9", "20/10", "20/11", "22/12", "24/12", "25/12", "31/12")


def _month(month: str) -> str:
    return "tư" if int(month) == 4 else str(int(month))


def _date(m: re.Match) -> str:
    """ "5/1/2026", "31.12.26", "2026-03-31" with "ngày" in front, unless it is there already."""
    day, month, year = int(m["day"]), int(m["month"]), m["year"]
    if not (0 < day < 32 and 0 < month < 13):
        return m[0]
    if len(year) == 2:
        year = f"20{year}" if int(year) < 50 else f"19{year}"
    lead = "" if re.search(r"(?<!\w)(?:ngày|hôm|mùng|mồng|rằm)\s*:?\s+$", m.string[: m.start()], re.I) else "ngày "
    return f"{lead}{day} tháng {_month(m['month'])} năm {year}"


def _month_year(m: re.Match) -> str:
    lead = "" if re.search(r"tháng\s+$", m.string[: m.start()], re.I) else "tháng "
    return f"{lead}{_month(m['month'])} năm {m['year']}"


def _fraction(a: int, b: int) -> str:
    return f"{a} phần {'tư' if b == 4 else 'nghìn' if a == 1 and b == 1000 else b}"


def _slash(m: re.Match) -> str:
    """ "8/3" a day, "2/3 dân số" a share, "45/12 Lê Lợi" a house, "8/10 điểm" a mark."""
    a, b = int(m["a"]), int(m["b"])
    before, after = m.string[max(0, m.start() - 40) : m.start()], m.string[m.end() : m.end() + 40]
    day = 0 < a < 32 and 0 < b < 13
    date, over = f"{'' if _DAY_NAMED.search(before) else 'ngày '}{a} tháng {_month(m['b'])}", f"{m['a']} trên {m['b']}"
    if _SUM_BEFORE.search(before) or _SUM_AFTER.search(after) or a == 1 and b in (4, 8, 16, 32) and re.search(r"(?:vòng|trận)\s+$", before, re.I):
        return _fraction(a, b)
    if _HOUSE_BEFORE.search(before):
        return over
    if day and _DAY_BEFORE.search(before):
        return date
    if _STREET_AFTER.search(after) and not (day and f"{a}/{b}" in _HOLIDAYS):
        return over
    if a <= b and (b >= 10 and _MARK_BEFORE.search(before) or b > 3 and re.search(r"(?:điểm|đánh giá|chấm|rating|review)\s+$", before, re.I)):
        return over
    if 0 < a < b < 1001 and (_SHARE_AFTER.search(after) or _SHARE_BEFORE.search(before) and not (day and _DAY_AFTER.search(after))):
        return _fraction(a, b) if b < 11 or a == 1 or b in (100, 1000) else over  # "7/42 bạn"
    if day and (_DAY_MAYBE.search(before) or _DAY_AFTER.search(after) or a > 12 or f"{a}/{b}" in _HOLIDAYS):
        return date
    if 0 < a < b and (b < 11 and (re.search(rf"^\s+[{_LOWER}]", after) or b < 6) or a == 1 and b in (100, 1000)):
        return _fraction(a, b)
    return date if day and a >= b else over


def _dash(m: re.Match) -> str:
    """ "3-0" a score, "30-4" a day, "10-12 tuổi" a range, "5 - 3 = 2" a subtraction."""
    a, b = m["a"], m["b"]
    before, after = m.string[max(0, m.start() - 120) : m.start()], m.string[m.end() : m.end() + 24]
    until, counted = f"{a} đến {b}", _COUNT_AFTER.search(after)
    if re.search(r"^\w", after) and not counted:
        return m[0]  # "12-3B"
    if _SUM_BEFORE.search(before) or _SUM_AFTER.search(after) and (" " in m[0] or "=" in after):
        return f"{a} trừ {b}"
    if not (a.isdigit() and b.isdigit()):
        return until
    if len(a) > 3 and len(b) > len(a) + 1 and not b.endswith("000"):
        return f"{_spell(a)}, {_spell(b)}"  # the number of a contract
    x, y = int(a), int(b)
    if y == 0 and x < 100:
        return f"{x} {y}"
    if counted:
        return until if x < y or " " not in m[0] else f"{a}, {b}"  # "tầng 12 - 3 phòng"
    day = 0 < x < 32 and 0 < y < 13
    date = f"{'' if _DAY_NAMED.search(before) else 'ngày '}{x} tháng {_month(b)}"
    if day and _DAY_BEFORE.search(before):
        return date
    names = re.search(rf"[{_UPPER}][{_LOWER}]+\s$", before) and re.search(rf"^\s[{_UPPER}][{_LOWER}]", after)
    if x == y or x < 200 and y < 200 and (names or _SPORT_BEFORE.search(before)):
        return f"{x} {y}"
    if day and (_DAY_MAYBE.search(before) and x >= y or _DAY_AFTER.search(after) or x > 12 or f"{x}/{y}" in ("8/3", "2/9", "1/5", "1/6", "10/3")):
        return date
    return until if x < y or x > 999 else f"{x} {y}"


def _colon(m: re.Match) -> str:
    """ "14:30", "tỉ lệ 1:30", "thắng 4:2", "48 : 6 = 8", "clip dài 12:45" """
    a, b = m["a"], m["b"]
    before, after = m.string[max(0, m.start() - 40) : m.start()], m.string[m.end() : m.end() + 12]
    if re.search(r"^\s*=", after) or _SUM_BEFORE.search(before) or re.search(r"\d\)?\s+[-−]\s+$", before) and re.search(r"=|\btính\b", m.string, re.I) or re.search(r"\b(?:phép chia|kết quả của)\s+$", before, re.I):
        return f"{a} chia {b}"
    if len(b) != 2 or not a.isdigit() or int(b) > 59 or re.search(r"\b(?:tỉ lệ|tỷ lệ|pha|trộn|theo)(?:\s+(?:là|theo|khoảng))?\s+$", before, re.I):
        return f"{a} {b}" if re.search(r"\b(?:tỉ số|tỷ số|thắng|thua|hoà|hòa|dẫn|chung cuộc)\b[^.!?;,]*$", before, re.I) else f"{a} trên {b}"
    if int(a) > 24 or re.search(r"\b(?:dài|thời lượng|clip|video|bài hát|chạy hết|trong vòng|đoạn phim|pace|thành tích|kỷ lục)(?:\s+(?:là|khoảng|chỉ))?\s+$", before, re.I):
        return f"{int(a)} phút {int(b)} giây"
    return f"{int(a)} giờ" + (f" {int(b)} phút" if int(b) > 0 else "")


def _clock(m: re.Match) -> str:
    """ "7h30", "7g30", "7h00" """
    return f"{int(m[1])} giờ" + (f" {int(m[2])} phút" if int(m[2]) > 0 else "")


def _half_day(m: re.Match) -> str:
    """ "8AM", "10:30 PM" """
    hour, minute = int(m["hour"]), int(m["minute"] or "0")
    if m["half"].lower() == "a":
        part = "sáng" if hour < 12 else "đêm"
    else:
        part = "trưa" if hour == 12 else "chiều" if hour < 6 else "tối"
    return f"{hour} giờ " + (f"{minute} phút " if minute > 0 else "") + part


def _roman(m: re.Match) -> str:
    values = [{"I": 1, "V": 5, "X": 10}[c] for c in m["roman"]]
    return str(sum([-v if v < after else v for v, after in zip(values, [*values[1:], 0])]))


def _address(m: re.Match) -> str:
    s = re.sub(r"^(?:https?://)?(?:www\.)?", "", m[0])
    tail = "." if s.endswith(".") else ""
    s = s.rstrip("./")
    for sign, word in (("@", "a còng"), (".", "chấm"), ("/", "xuyệt"), ("-", "gạch ngang"), ("_", "gạch dưới"), ("?", "hỏi"), ("=", "bằng"), ("&", "và"), (":", "hai chấm")):
        s = s.replace(sign, f" {word} ")
    s = re.sub(r"(?<![\w-])[bcdfghjklmnpqrstvwxzBCDFGHJKLMNPQRSTVWXZ]+(?![\w-])", lambda d: _formula(d[0]), s)
    return re.sub(rf"(?<=[{_LOWER}])(?=\d)", " ", s) + tail


def _file(m: re.Match) -> str:
    """ "index.html": the ending in capitals is spelled out."""
    return f"{m[1]} chấm {m[2].upper()}"


def _titles(m: re.Match) -> str:
    return " ".join([_TITLES[t] for t in _TITLE.findall(m[0])]) + " "


def _document(m: re.Match) -> str:
    """ "100/2019/NĐ-CP" -> "100, năm 2019, nghị định chính phủ" """
    codes = re.split("[-/]", m["code"].replace("&", ""))
    if not m["year"] and not any([re.sub(r"\d+$", "", c) in _DOCUMENT_CODES or re.sub(r"\d+$", "", c) == "QH" for c in codes]):
        return m[0]
    words = []
    for code in codes:
        name, number = re.fullmatch(r"(\D+)(\d*)", code).groups()
        words.append(f"{_ABBREVIATIONS[name]} khoá {number}" if name in ("QH", "UBTVQH") and number != ""
                     else _DOCUMENT_CODES.get(code) or _ABBREVIATIONS.get(code, code))
    year = f", năm {m['year']}" if m["year"] else ""
    last = f", năm {m['last']}" if m["last"] else ""
    return f"{m['number']}{year}, {' '.join(words)}{last}"


def _comma(m: re.Match) -> str:
    """A comma before three digits is the decimal mark, unless it can only separate thousands."""
    whole, part = m["whole"], m["part"]
    if whole != "0" and (len(whole) == 3 or part.endswith("00")):
        return whole + part  # "384,400 km", as in English
    return f"{whole} phẩy {_spell(part) if part[0] == '0' else part}"


def _weekdays(m: re.Match) -> str:
    """ "thứ 2, 4, 6" and "thứ 2-4-6": day 4 is "tư", not "bốn"."""
    return re.sub(r"\b4\b", "tư", re.sub(r"\s*-\s*", ", ", m[0]))


def _plate(m: re.Match) -> str:
    """ "51F-123.45", "29-H1 234.56": the digits one by one, the point is not said."""
    series = " ".join([_LETTERS.get(c) or _DIGITS[int(c)] for c in m["series"]])
    return f"{_integer(m['town'])} {series}, {_spell(m['first'])}" + (f" {_spell(m['last'])}" if m["last"] else "")


def _phone(m: re.Match) -> str:
    """Digit by digit, with a short pause between the groups as written."""
    groups = re.findall(r"\d+", m[0])
    if not 8 < len("".join(groups)) < 13:
        return m[0]
    return ("cộng " if "+" in m[0] else "") + ", ".join([_spell(g) for g in groups])


def _model(digits: str) -> str:
    """The number of a model or an order: "4000" as a number, "2101" digit by digit."""
    return _integer(digits) if len(digits) < 5 and digits.endswith("00") and digits[0] != "0" else _spell(digits)


def _service(m: re.Match) -> str:
    """ "1900 1234", "1800.588.845", "1900 0000 88" """
    groups = re.findall(r"\d+", m[2])
    return ", ".join([_spell(g) for g in (m[1], *groups)]) if 3 < len("".join(groups)) < 9 else m[0]


def _digits(m: re.Match) -> str:
    return m[1] + ", ".join([_spell(g) for g in re.findall(r"\d+", m[2])])


def _code(m: re.Match) -> str:
    """ "GIAM50K" is read as a word and a number, "ABC123" letter by letter."""
    word, digits = m[1].lower(), m[2]
    if re.fullmatch(_READABLE, word):
        return f"{word} {digits}{' nghìn' if m[3] else ''}"
    return f"{m[1]} {_integer(digits) if len(digits) < 3 else _spell(digits)}{' ca' if m[3] else ''}"


def _symbols(m: re.Match) -> str:
    """ "H2O", "B12", "12A1", "M16A4", "CaCO3": letters by their names, numbers of up to two digits as a number."""
    out = []
    for part in re.findall(r"\d+|[A-Za-zĐ]", m[0]):
        if part.isdigit():
            out.append(_integer(part) if len(part) < 3 or len(m[0]) < 5 else _spell(part))
        else:
            out.append(_LETTERS[part.upper()])
    return " ".join(out) + (" cộng" if m[0].endswith("+") else " trừ" if m[0].endswith("-") else "")


# In these a single letter is a variable: "giá trị của m", "khi x > 0", "hàm f".
_VARIABLE = re.compile(
    r"\b(?:số|trị|biến|trục|độ|phức|suất|hàm|thực|nguyên|bậc|cạnh|góc|kính|tập|tham số|hệ số|chỉ số) [a-z]\b|\b(?:trị|số|nghiệm|hàm|tích|tổng|hiệu|dài|phương|bội|ước|căn) của [a-z]\b|"
    r"\b[a-z]\s*[=<>≥≤]|\bcủa (?:[a-z] (?:là|bằng|và [a-z])|[fghiklnpqrsuvwxyz])\b|\bkhi [fghiklnpqrsuvwxyz]\b"
)


def _pronouns(text: str) -> str:
    """ "E nt a r" -> "em nt anh rồi", if the text has other chat words."""
    text = re.sub(rf"((?i:LH|liên hệ|gặp|gọi|hỏi|nhờ|cho|với|của|chào|alo|qua|nhà)\s+)([aec])(?=\s+[{_UPPER}][{_LOWER}])", lambda m: m[1] + _PRONOUNS[m[2]], text)
    sure = bool(_CHAT_WORD.search(text) or _CHAT_ME.search(text))
    if not (sure or _CHAT_LETTER.search(text)) or _VARIABLE.search(text):
        return text
    if sure or re.search(rf"(?<![\w.,/-])[eatmjz] [{_LOWER}]", text):
        text = re.sub(rf"(?<=[{_LOWER}] )r(?=\s*(?:[,.!?…)]|$)|\s+[{_LOWER}])", "rồi", text)
        text = re.sub(rf"(?<=[{_LOWER}] )k(?=\s+[{_LOWER}])", "không", text)
        text = re.sub(rf"(?<=[{_LOWER}] )s(?=\s*(?:[,.!?…)]|$)|\s+[{_LOWER}])", "sao", text)
        text = re.sub(rf"(?<=[{_LOWER}\d] )[zv](?=\s*(?:[,.!?…)]|$)|\s+[{_LOWER}])", "vậy", text)
        text = re.sub(rf"(?<=[{_LOWER}] )i(?=\s*(?:[^\w\s]|$))", "đi", text)
        text = re.sub(r"(?<=\bcủa )[eatm](?![\w/-]|\s*[,=+])", lambda m: _PRONOUNS[m[0]], text)
    return _PRONOUN.sub(lambda m: _PRONOUNS[m[1].lower()], text)


def _capitals(m: re.Match) -> str:
    """FREESHIP is a word, TTATGT is not, and XVIII is a number."""
    vowels = sum([c in "AEIOUY" for c in m[0]])
    return m[0].lower() if m[0] not in _ABBREVIATIONS and vowels >= 0.3 * len(m[0]) and not re.fullmatch("[IVX]+", m[0]) else m[0]


def _minutes(m: re.Match) -> str:
    # A quote opened earlier means that this apostrophe closes it.
    return m[0] if re.search(r"(?:^|\s)['’‘]", m.string[: m.start()]) else f"{m[1]} phút"


def _thousand(m: re.Match) -> str:
    number, before = m[1] or m[2], m.string[max(0, m.start() - 24) : m.start()].lower()
    if number in ("2", "4", "8") and re.search(r"màn hình|video|ti ?vi|phim|xem|quay|phân giải|chuẩn|camera|độ nét", before):
        return f"{number} ca"  # a 4K screen, not 4,000 đồng
    return f"{number.replace('.', ',')} nghìn"


_LETTERS = {
    "A": "a", "B": "bê", "C": "xê", "D": "đê", "Đ": "đê", "E": "e", "F": "ép", "G": "gờ", "H": "hát", "I": "i", "J": "giây", "K": "ca", "L": "lờ", "M": "mờ",
    "N": "nờ", "O": "ô", "P": "pê", "Q": "qui", "R": "rờ", "S": "ét", "T": "tê", "U": "u", "V": "vê", "W": "vê kép", "X": "ích", "Y": "y", "Z": "dét",
    "Ă": "á", "Â": "ớ", "Ê": "ê", "Ô": "ô", "Ơ": "ơ", "Ư": "ư",
}
# sea-g2p has no reading for these letters when they stand alone: "khu Đ", "chữ ă", "Ấ!"
_ALONE = {
    "đ": "đê", "ă": "á", "â": "ớ", "ắ": "á", "ằ": "à", "ẳ": "ả", "ẵ": "ã", "ặ": "ạ", "ấ": "ớ", "ầ": "ờ", "ẩ": "ở", "ẫ": "ỡ", "ậ": "ợ",
}
_SIDES = {"D": "dài", "R": "rộng", "C": "cao", "S": "sâu", "N": "ngang"}
_WINDS = {"ĐN": "đông nam", "TN": "tây nam", "ĐB": "đông bắc", "TB": "tây bắc", "Đ": "đông", "T": "tây", "N": "nam", "B": "bắc"}
_AIRPORTS = {
    "SGN": "sài gòn", "HAN": "hà nội", "DAD": "đà nẵng", "PQC": "phú quốc", "CXR": "nha trang", "HPH": "hải phòng", "HUI": "huế", "VII": "vinh", "VCA": "cần thơ", "DLI": "đà lạt",
    "UIH": "quy nhơn", "BMV": "buôn ma thuột", "THD": "thanh hoá", "VCS": "côn đảo", "VDO": "vân đồn", "VDH": "đồng hới", "PXU": "pleiku",
}
# Words that begin a sentence but never a name: "theo chỉ định của BS. Sau đó", "vitamin C. Nên".
_STARTS = (
    "Sau|Trước|Khi|Nếu|Và|Nhưng|Đây|Đó|Các|Bạn|Tôi|Em|Chị|Không|Xin|Vui|Cảm|Nên|Hãy|Những|Một|Theo|Với|Để|Do|Vì|Trong|Tại|Nhà|Người|Bé|Mẹ|Con|Cô|Thầy|Giá|Có|Hôm|Ngày|Mọi|"
    "Chúng|Hiện|Đã|Sẽ|Tuy|Ngoài|Bên|Từ|Đến|Thời|Cần|Phải|Thuốc|Mỗi|Mình|Nó|Họ|Ông|Bà|Quý (?:khách|vị|thầy|phụ|ông|bà)|Lưu ý|Chi (?:tiết|phí)|Tổng|Kết|Ai|Nhiều|Như|Còn|Riêng|Đặc|Tuyệt|Lúc|Đừng|Uống|Ăn|Vậy|Thế|Rồi|Cả|Dạ|Vâng"
)
# English words that advertisements write in capitals; sea-g2p would spell them.
_LOUD = (
    "SALE|FLASH|HOT|NEW|FREE|SHIP|DEAL|SHOP|SIZE|STYLE|BLACK|WHITE|LIVE|TOP|BIG|MINI|MAX|PRO|PLUS|ULTRA|OFF|CLICK|CHECK|LINK|TREND|FULL|BOX|BEST|GIFT|CARD|CASH|BANK|TEAM|YEAR|NOTE|TOUR|"
    "CAFE|MILK|TEA|FAST|FOOD|MEGA|CLUB|SHOW|NIGHT|GAME|PLAY|WIN|START|STOP|OPEN|THANK|THANKS|YOU|LOVE|BABY|KIDS|GOLD|HOME|CITY|PARK|SKY|STAR|LAND|SOFT|DATA|WEB|APP|CODE|BETA|DEMO|TEST|DRAFT|"
    "STEP|TIPS|HACK|NEWS|GIRL|BOY|FAN|IDOL|ROOT|VISA|GRAB|SONY|SAMSUNG|PATH|SMART|WORLD|NEXT|SET|PACK|SPORT|STREET|LIGHT|DARK|MODE|MENU|SIGN|LOGIN|START|END|HELP|INFO|BRAND|FASHION|BEAUTY|"
    "SKIN|CARE|MASK|CREAM|LOOK|COOL|NICE|GOOD|FRESH|CLEAN|HAIR|NAIL|BODY|FACE|FORM|SLIM|JEAN|JEANS|SHIRT|DRESS|SHOES|BAG|TEE|POLO|HOODIE|JACKET|SHORT|TOY|LEGO|BOOK|PEN|FILM|MOVIE|ZOOM|"
    "SLIDE|FILE|SCAN|PRINT|COPY|POST|STORY|REEL|SHARE|LIKE|FOLLOW|COMMENT|CHAT|CALL|INBOX|DIRECT|STOCK|SOLD|OUT|READY|AUTH|REAL|FAKE|SECOND|HAND|LIKENEW|PASS|TRADE|COIN|TOKEN|HOLD|LONG|SELL|BUY|IMAX"
)
_FAMILY = "Nguyễn|Trần|Lê|Phạm|Huỳnh|Phan|Vũ|Võ|Đặng|Bùi|Đỗ|Ngô|Đinh|Trịnh|Trương|Lưu|Hoàng|Hồ|Dương|Lý"
_SIZE = r"(?:XS|S|M|L|X{1,3}L|[2-5]XL)"
_READABLE = r"(?:[bcdghklmnpqrstvx]|ch|gh|gi|kh|nh|ng|ph|qu|th|tr|s[ahklptw])?[aeiouy]{1,3}(?:ch|ng|nh|[cmnptlxe]|le|ve)?"
_TITLE = re.compile(rf"\b(?:{'|'.join(_TITLES)})\b")
_PRONOUN = re.compile(r"(?<![\w.,/-])(?<!\d )(?<!một )(?<!hai )(?<!bốn )(?<!sáu )(?<!bảy )(?<!tám )(?<!chín )(?<!mười )(?<!chỉ )(?<!Chỉ )(?<!tôi )(?<!Tôi )(?<!cũng )(?!e (?:rằng|ngại|dè|sợ|lệ|thẹn|ấp)\b)([tmbeac])(?![\w/-]|\.\s?[A-Z]|\s?[=+])" + "".join([f"(?<!{w} .)" for w in _NAMED.split("|")]), re.I)
_ROMAN = r"(?=[IVX]+\b)(?P<roman>X{0,3}(?:IX|IV|V?I{0,3}))(?<=[IVX])\b"
_ROMAN_LEADS = (
    "thế kỷ|thế kỉ|kỷ|chương|khóa|khoá|đại hội|phần|mục|điều|khoản|kỳ|kì|lần|thứ|quý|tập|cấp|hạng|loại|giai đoạn|vùng|quân khu|quân đoàn|đời|bảng|nhóm|độ|thế chiến|"
    "chiến tranh thế giới|bậc|hồi|quyển|đợt|vòng|khu vực|học kỳ|học kì|tổ"
)
_ELEMENTS = "He|Li|Be|Ne|Na|Mg|Al|Si|Cl|Ar|Ca|Ti|Cr|Mn|Fe|Co|Ni|Cu|Zn|Br|Ag|Cd|Sn|Ba|Pt|Au|Hg|Pb|H|B|C|N|O|F|P|S|K|I|U|W|V"
_FORMULA = rf"(?:(?:{_ELEMENTS})\d{{0,2}}|[(\[](?:(?:{_ELEMENTS})\d{{0,2}})+[)\]]\d{{0,2}})"
# A typed smiley: ":D", "=))", "<3", "^^", "T_T"; after a letter only the clearest ones.
_FACE = (r"(?:(?<![\w/:])(?:>?[:;=]['’`^-]?(?:[)(\]\[}{|*>$@\\]+|[DdPpOo3vVcCxX]+|/(?!/))|[xX]D+|<3+|</3|\^[_.]?\^+|[Tt][._][Tt]|[-=>][._][-=<]|[oOuU]_[oOuU]|@@+)(?![\w)])"
         rf"|(?<=[{_LOWER}])[:;]['’-]?[)(]+(?!\w)|(?<=[{_LOWER}])=[)(]{{2,}}(?!\w))")


_MEASURES = "ki lô mét|ki lô gam|ki lô|km|mét|cm|mm|m|kg|ký|cân|gam|gr|g|tấn|tạ|yến|lạng|lít|ml|l|ha|inch|độ|°C"
_PORTIONS = "chén|bát|cốc|ly|muỗng|thìa|lít|kg|ký|cân|giờ|tiếng|ngày|tháng|năm|mét|m|km|củ|quả|trái|gói|hộp"
_DOSES = "viên|gói|ống|giọt|muỗng|thìa|miếng|ml|mg|g|lần|nhát|xịt|lần/ngày|viên/ngày"
_WIDE_UNIT = "km2|km²|m2|m²|m3|m³|cm2|cm²|cm3|cm³|km|kg|ha|cm|mm|kWh|kwh|ml|mg"
_CAPITAL_UNIT = "|".join([k for k in _UNITS if re.fullmatch("[A-Z]+2?", k)])


def _formula(text: str) -> str:
    """ "H2SO4", "Ca(OH)2", "Fe3+" """
    names = [_integer(p) if p.isdigit() else _LETTERS[p.upper()] for p in re.findall(r"\d+|[A-Za-z]", text)]
    return " ".join(names) + (" cộng" if text.endswith("+") else " trừ" if text.endswith("-") else "")


# Airlines: those of Vietnam (their letters with a number of three digits are a flight even without another sign), and others that fly there.
_AIRLINES = "VN|VJ|QH|BL|VU"
_AIRLINES_ABROAD = "SQ|TR|TG|FD|AK|MH|OD|CX|HX|UO|CI|BR|JX|KE|OZ|LJ|TW|BX|JL|NH|CA|CZ|MU|HO|EK|EY|QR|TK|AF|LH|SU|QF|JQ|AI|GA|PG|SL|VZ|QV|PR"
_FLIGHT_CODE = rf"(?:{_AIRLINES}|{_AIRLINES_ABROAD})[ -]?\d{{1,4}}"
# "chuyến VN", "chuyến bay mang số hiệu VN", "chuyến bay VN215 và VN"
_FLIGHT_NAMED = re.compile(rf"(?<!\w)(?:chuyến|chuyến bay|flight|số hiệu)(?:\s+(?:mang|có|số hiệu|số|là))*\s*:?\s+(?:{_FLIGHT_CODE}(?:\s?[,/]\s?|\s+(?:và|hoặc|hay)\s+))*$", re.I)
_FLIGHT_ANY = re.compile(r"(?<!\w)(?:chuyến bay|flight)\s+$", re.I)
_FLIGHT_SIGN = re.compile(
    r"(?<!\w)(?:chuyến|bay|cất cánh|hạ cánh|khởi hành|số hiệu|vé|hãng|airlines|airways|vietjet|vietjetair|bamboo|vietravel|pacific|boarding|flight|(?:VN|VJ|QH)-?\d{3,4})(?!\w)", re.I
)
_FLIGHT_VERB = re.compile(r"\s+(?:cất cánh|hạ cánh|khởi hành|bay|đáp)(?!\w)", re.I)
# What may follow "VN 215" with a space; before anything else it can be a sum: "tại VN 215 người".
_FLIGHT_AFTER = re.compile(
    r"\s*(?:$|[.,;:!?)/\"”]|(?:từ|đi|đến|tới|về|bay|cất|hạ|khởi|bị|đã|đang|sẽ|vừa|lúc|của|và|hoặc|hay|hoãn|huỷ|hủy|trễ|chậm|delay|mỗi|này|hôm|sáng|trưa|chiều|tối|thì|là|có|nhé|nha|ạ|nhưng|còn|để|cho|trên|ở|tại|đổi|mở|ngày|to|from)(?!\w))",
    re.I,
)

# But directly after "chuyến VN 215" only these: people and money, and for one or two digits a time ("chuyến VN 3 ngày 2 đêm").
_FLIGHT_COUNTED = re.compile(r"\s*(?:người|khách|hành khách|chỗ|ghế|suất|lượt|lần|nghìn|ngàn|triệu|tỷ|tỉ|đồng|k|km|kg)(?!\w)", re.I)
_FLIGHT_TIME = re.compile(r"\s*(?:giờ|h|g|tiếng|phút|ngày|đêm|tuần|tháng|năm)(?!\w)", re.I)


def _flight_number(number: str) -> str:
    return _spell(number) if len(number) > 3 or number[0] == "0" else _integer(number)


def _flight(m: re.Match) -> str:
    """ "VN-215", "VN215", "chuyến bay VN 215": the letters by their names, the number as after the hyphen. Not "VN30", "VN 2025", "VN-2000"."""
    code, sep, number = m[1].upper(), m[2], m[3]
    before = re.split(r"[.!?…]\s", m.string[max(0, m.start() - 90) : m.start()])[-1]
    after = m.string[m.end() : m.end() + 90]
    home, abroad = code in _AIRLINES.split("|"), code in _AIRLINES_ABROAD.split("|")
    if (home or abroad) and _FLIGHT_NAMED.search(before) or _FLIGHT_ANY.search(before):
        flight = sep != " " or not _FLIGHT_COUNTED.match(after) and not (len(number) < 3 and _FLIGHT_TIME.match(after))
    elif m[1].islower() or len(number) < 3 or number == "100" or re.search(r"\d\s$", before) or re.fullmatch(r"(?:19|20)\d\d", number) or before.endswith("/"):
        flight = False
    elif abroad:  # "TK 1234" is an account as well
        flight = bool(_FLIGHT_VERB.match(after))
    elif home and sep == " ":
        rest = re.split(r"[.!?…]\s", after)[0]
        flight = not before.strip() and not after.strip(" .") or bool(_FLIGHT_AFTER.match(after)) and bool(_FLIGHT_SIGN.search(f"{before} {rest}"))
    else:
        flight = home and (sep == "-" or code in ("VN", "VJ", "QH") or bool(_FLIGHT_SIGN.search(f"{before} {after}")))
    if not flight:
        return m[0]
    letters = " ".join(["en" if c == "N" else _LETTERS[c] for c in code])
    return f"{letters} {_flight_number(number)}" + (f", {_flight_number(m[4])}" if m[4] else "")


def _plain(amount: str) -> str:
    """ "1,299" after a dollar sign is English: the comma separates thousands."""
    return amount.replace(",", "") if re.fullmatch(r"\d{1,3}(?:,\d{3})+(?:\.\d+)?", amount) else amount


def _days(m: re.Match) -> str:
    """ "3-5/3", "10-15/10/2025" """
    lead = "" if re.search(r"ngày\s+$", m.string[: m.start()], re.I) else "ngày "
    return f"{lead}{int(m[1])} đến {int(m[2])} tháng {_month(m[3])}" + (f" năm {m[4]}" if m[4] else "")


def _years(m: re.Match) -> str:
    """ "1956-76", "2023-24"; but "2025-10" is a month."""
    if 0 < int(m[2]) < 13 and int(m[1]) % 100 + 1 != int(m[2]):
        return f"tháng {_month(m[2])} năm {m[1]}"
    return f"{m[1]} đến {m[2]}"


def _measure(m: re.Match) -> str:
    """ "1m65", "2km5", "1kg2"; "5m2" is an area, unless the word before it is "dài", "cao" and so on."""
    before = m.string[max(0, m.start() - 24) : m.start()]
    long = len(m[1]) == 1 and re.search(r"\b(?:dài|cao|sâu|khổ|ngang|dày|cách)\s+(?:\w+\s+)?$", before, re.I) or m[1] == "1" and re.search(r"\brộng\s+$", before, re.I)
    if m[2].lower() == "m" and m[3] in ("2", "3") and not long:
        return m[0]
    return f"{m[1]} {_UNITS[m[2]]} {m[3]}"


def _arrow(m: re.Match) -> str:
    """ "2H2 + O2 → 2H2O", "12→16 tuần", "Cài đặt → Mạng" """
    before, after = m.string[: m.start()], m.string[m.end() :]
    if "+" in m.string and re.search(rf"{_FORMULA}$", before) and re.search(rf"^\d{{0,2}}{_FORMULA}", after):
        return " tạo thành "
    if re.search(r"(?<!\w)[a-zA-Z]$", before) and re.search(r"^[-+]?(?:\d|∞|[a-z](?!\w))", after):
        return " tiến tới "
    return " đến " if re.search(r"\d\s?\w{0,2}$", before) and re.search(r"^\d", after) else ", "


_CHAT_EACH = {"h": "giờ", "th": "tháng", "ng": "người"}
_SPEEDS = {"km/h": "ki lô mét trên giờ", "m/s": "mét trên giây"}


def _list(m: re.Match) -> str:
    """ "ngày/tháng/năm sinh", "giờ/phút/giây" """
    return ", ".join([g for g in m.groups() if g])


def _degrees(m: re.Match) -> str:
    """ "21°01'30″B", "105°Đ"; a temperature is left to the units."""
    if not m["minute"] and not m["side"]:
        return m[0]
    out = f"{m['degree']} độ"
    if m["minute"] and (int(m["minute"]) > 0 or m["second"]):
        out = f"{out} {int(m['minute'])} phút"
    if m["second"]:
        out = f"{out} {re.sub('^0(?=[0-9])', '', m['second'])} giây"
    north = "nam" if re.search("[°º'’′\"″”]\\s?B\\b", m.string) else "bắc"  # N is "Nam" next to B for "Bắc", else north
    return out + " " + {"B": "bắc", "Đ": "đông", "T": "tây", "E": "đông", "W": "tây", "S": "nam", "N": north}.get(m["side"] or "", "")


def _below(small: str) -> str:
    return "".join([str("₀₁₂₃₄₅₆₇₈₉".index(c)) for c in small])


def _above(small: str) -> str:
    return "".join(["n" if c == "ⁿ" else str("⁰¹²³⁴⁵⁶⁷⁸⁹".index(c)) for c in small])


def _both(m: re.Match) -> str:
    """ "x² = 4 <=> x = 2", "Hà Nội ⇄ Sa Pa" """
    return " tương đương " if re.search("[=<>≥≤]", m.string.replace(m[0], " ")) else ", "


def _masked(m: re.Match) -> str:
    """ "0938.44x.xxx", "10238xxx89": digit by digit, with an "ích" for every hidden one."""
    return ", ".join([_spell(g) if g.isdigit() else " ".join(["ích"] * len(g)) for g in re.findall(r"\d+|[xX*]+", m[0])])


def _season(m: re.Match) -> str:
    """ "mùa giải 2026/27", "năm học 2026/2027" """
    return f"{m[1]}, {m[2]}" if (int(m[1]) + 1) % 100 == int(m[2]) % 100 else m[0]


def _sizes(m: re.Match) -> str:
    """ "size S-XXL", "size S/M/L" """
    sizes = re.sub(r"\s?[-–]\s?", " đến ", re.sub(r"\s?[/,]\s?", ", ", m[2]))
    return m[1] + re.sub("[A-Z]+", lambda d: f"<en>{' '.join([*d[0].lower()])}</en>", sizes)


def _serial(m: re.Match) -> str:
    """ "7HX2K93": letters and digits by turns are spelled one by one, but a formula is not a serial number."""
    return m[0] if re.fullmatch(rf"\d{{0,2}}(?:{_FORMULA})+", m[0]) else " ".join([_DIGITS[int(c)] if c.isdigit() else _LETTERS[c] for c in m[0]])


def _initial(m: re.Match) -> str:
    """The point in "vitamin C. Sau đó" ends a sentence, but not in "J. K. Rowling" and "George W. Bush"."""
    before, after = m.string[: m.start()], m.string[m.end() :]
    name = re.search(r"(?:^|\s)(?:(?!Khu |Block |Vitamin |Zone |Gate )[A-Z][a-z]+|[A-Z]\.)\s+$|^\s*$", before)
    foreign = re.search(r"\b(?:và|của|với|bởi|theo|là|do|cho|ông|bà|tác giả|nhà văn|giáo sư|tiến sĩ)\s+$", before) and re.search(r"^\s+[A-Z][a-z]+(?![à-ỹđ])", after)
    if not re.search(rf"^\s+(?:{_STARTS})\b", after) and (name or foreign or re.search(r"^\s+[A-Z]\.", after)):
        return m[0]
    return f"{_LETTERS[m[1]]}."


def _repeated(m: re.Match) -> str:
    """ "02 (hai) tháng": a number that is written twice is said once."""
    words = m[2].strip().lower()
    return f"{int(m[1])} " if words in (_integer(str(int(m[1]))), "tư" if int(m[1]) == 4 else "") else m[0]


def _abbreviation(m: re.Match) -> str:
    return _ABBREVIATIONS.get(m[1]) or _TITLES.get(m[1]) or _ABBREVIATIONS[m[1].upper()]


_NAMES = "|".join(sorted([*_ABBREVIATIONS, *[t for t in _TITLES if t not in ("CN", "DS", "NS", "ĐD")]], key=len, reverse=True))
_TITLE_NAMES = "|".join(sorted(_TITLES, key=len, reverse=True))
_ENGLISH_PAIRS = ("up to", "how to", "check in", "check out", "log in", "log out", "sign up", "made in")
_CHAT_WORDS = "|".join([*_CHAT, *[w.capitalize() for w in _CHAT]])
_MONEY_WORD = "nghìn|ngàn|triệu|tỷ|tỉ|đồng|việt nam đồng"
_NUMBER_AHEAD = rf"(?={_AMOUNT}(?!\w))"
_CLOCK = r"(?:[01]?\d|2[0-4])"

# The first column of the rules only saves time: what a text must have so that the rule is worth trying. It holds groups of
# characters, separated by spaces, and the text must have one of every group: "0 kK" is a digit and a k. Five characters stand
# for something else: "0" for any digit, and the others for two capitals close together, a known short form in any case, a
# point inside a word, a Roman numeral. An empty column: always. Nine of ten rules are skipped in most sentences.
_D, _C, _T, _P, _R = "0", "\ue000", "\ue001", "\ue002", "\ue003"
_CAPITALS = re.compile("[A-ZĐƯƠ][a-zđ]?[A-ZĐƯƠ]")
_POINT = re.compile(r"[^\W_]\.[^\W_]|://|www")
_ROMANS = {t + o for t in ("", "X", "XX", "XXX") for o in ("", "I", "II", "III", "IV", "V", "VI", "VII", "VIII", "IX")} - {""}
_SHORT_FORMS = {w.lower() for w in (*_ABBREVIATIONS, *_TITLES, *_CHAT, *_SPOKEN, *_WIDE_UNIT.split("|"))} | set(
    "k kh kg p r z j v h s kv lg prm promax ip pcie vne hk ko k0 hok ng ta bn bt bit bik nc vn ah cty tk tx ks pt th bt cp ph size sz cỡ up how check log sign made vivut vivút vv mr mrs ms dr prof st jr sr vs "
    "usd vnd vnđ eur gbp jpy hcmc tphcm hcm bh pn cn".split()
)

# Each row: what the text must have, a pattern, its flags, what is said instead. The order matters.
# fmt: off
_RULES: list[tuple[str, str, int, object]] = [
    # A price in capitals, "GIÁ CHỈ 299.000Đ": the same as with a small letter, before the "Đ" is taken for the letter of a code.
    ("0 Đ", r"(?<![\w.,])(\d{1,3}(?:[.,]\d{3})+|\d{1,3}000)(\s?)Đ(?!\w|-[A-ZĐ])", 0, r"\1\2đ"),
    ("⁰", r"(?<=\d)\s?⁰(?!\s*=)", 0, "°"),  # "25⁰C"
    # Small digits below and above the line: "H₂SO₄", "Al³⁺", "10⁻³".
    ("₀₁₂₃₄₅₆₇₈₉", r"\blog\s?([₀₁₂₃₄₅₆₇₈₉]+)\s?", re.I, lambda m: f"lốc cơ số {_below(m[1])} của "),
    ("₀₁₂₃₄₅₆₇₈₉", r"[₀₁₂₃₄₅₆₇₈₉]+", 0, lambda m: _below(m[0])),
    ("⁺⁻", rf"(?<!\w)((?:{_FORMULA})+)([²³⁴]?)([⁺⁻])", 0, lambda m: f"{_formula(m[1])} {_above(m[2])} " + ("cộng" if m[3] == "⁺" else "trừ")),
    ("⁰¹²³⁴⁵⁶⁷⁸⁹ⁿ", r"(?<=[\w)])(?:(⁻)([⁰¹²³⁴⁵⁶⁷⁸⁹]+)|()([⁰¹²³⁴⁵⁶⁷⁸⁹]{2,}|[⁰¹⁴⁵⁶⁷⁸⁹ⁿ]))", 0, lambda m: " mũ " + ("trừ " if m[1] else "") + _above(m[2] or m[4])),
    # Arrows, typed smileys, the numbers of sources ("[1]"), hashtags.
    ("<↔⇄⇆⇔", r"\s*(?:<=+>|<-+>|⇔|↔|⇄|⇆)\s*", 0, _both),
    (">→⇒➔➜➡", r"\s*(?:-+>|=+>|→|⇒|➔|➜|➡)\s*", 0, _arrow),
    ("-:;<=@DT^_", rf"\s*{_FACE}(?:\s*{_FACE})*\s*", 0, lambda m: ", " if re.search(r"\w$", m.string[: m.start()]) and re.search(r"^\w", m.string[m.end() :]) else " "),
    ("★⭐🌟 0", r"(\d(?:[.,]\d)?)\s?(?:⭐\ufe0f?|★|🌟)+", 0, r"\1 sao "),
    ("[ 0", r"(?<=[\w.,;:!?)”\"%])\s?\[\d{1,3}(?:\s?[,–-]\s?\d{1,3})*\](?!\()", 0, ""),
    ("#", r"(#\w+)\s+(?=#\w)", 0, r"\1, "),
    ("#", r"(?<![\w&])#(?=[^\W\d_])", 0, ""),
    ("#", r"((?<!\w)#)(\d{4,})\b", 0, lambda m: "số " + _spell(m[2])),
    ("#", r"(?<!\w)#(?=\d)", 0, "số "),
    ("*Xx 0", r"(?<![\w.])(?=[\d.]*[xX*][xX*.])\d[\d.]*[xX*.]{2,}\d*(?!\w)", 0, _masked),
    ("|", r"(?<=[^\s|])\s*\|\s*(?=[^\s|])", 0, lambda m: m[0] if re.search(r"\|\s*[=<>≤≥+*/]|[=<>≤≥+*/(]\s*-?\|", m.string) else ", "),  # not "|x| = 3"
    # Web and e-mail addresses, names of files.
    ("Jj " + _P, r"\b([A-Za-z]\w*)\.(js|JS)\b(?=\s*(?:/|,|\)|$|và|hoặc|hay|để|cho|\d))", 0, r"\1 <en>j s</en>"),  # Node.js, not index.js in a path
    (_P + " Ee Vv", r"\bV\.League\b", re.I, "vê <en>league</en>"),
    ("- Ee Vv", r"\bV-League\b", re.I, "vê <en>league</en>"),
    (_P, r"(?:https?://|www\.)[^\s,;!?()\"”]+(?:\?[\w=&%.+-]+)?|(?<![\w.+-])[\w.+-]+@[\w-]+(?:\.[\w-]+)+"
     r"|\b[a-z0-9-]+(?:\.[a-z0-9-]+)*\.(?:com|vn|net|org|io|edu|gov|info|ai|app|dev|tv|xyz|shop|online|store|site)\b(?:/[^\s,;!?()\"”]*)?(?:\?[\w=&%.+-]+)?"
     r"|\b[a-z0-9-]+(?:\.[a-z0-9-]+)*\.[a-z]{2,6}/[a-z0-9][^\s,;!?()\"”]*", re.I, _address),
    (_P, r"\b([\w-]+)\.(html?|css|js|ts|json|py|txt|pdf|docx?|xlsx?|pptx?|csv|zip|rar|exe|apk|jpe?g|png|gif|mp[34]|mov|wav|md|php|xml|sh|sql|log|ini|dll|iso|svg|psd)\b(?!\.\w)",
     0, _file),
    (".", r"(?:^|(?<=\s))\.(docx?|pdf|xlsx?|pptx?|jpe?g|png|mp[34]|zip|rar|exe|txt|csv|html?|css|js|py|json|apk|psd|gif|wav|mov)\b", 0, lambda m: f"chấm {m[1].upper()}"),
    ("E T N", r"(?:\bASP)?\.NET\b", 0, lambda m: "ASP chấm nét" if m[0][0] == "A" else " chấm nét"),
    ("@ 0 Kk", r"(\d)[kK]@(?=\d)", 0, r"\1 ca, "),
    ("@ Pp 0", r"(?<=\d[pP])@(?=\d)", 0, ", "),
    ("@", rf"@(?=[\w.]*\w)", 0, "a còng "),
    ("'’′ Cc", r"\b((?:cao)\s+(?:khoảng\s+)?)(\d)['’′]\s?(\d{1,2})(?:[\"”″]|'')?", re.I, r"\1\2 phít \3 inch"),
    # Places on the earth.
    ("'CF’′ 0", r"(?<=\d)\s?[oO](?=[CF]\b)|(?<=\d)o(?=\d{1,2}\s?['’′])", 0, "°"),  # "37oC"
    ("°º -~–—−", rf"([°º](?:\s?\d{{1,2}}\s?['’′])?(?:\s?\d{{1,2}}(?:[.,]\d+)?\s?(?:''|’’|[\"″”]))?\s?(?:[BNĐTEWS]\b)?){_DASH}(?=\d+(?:[.,]\d+)?\s?[°º])", 0, r"\1 đến "),
    ("°º", r"(?P<degree>\d+(?:[.,]\d+)?)\s?[°º](?:\s?(?P<minute>\d{1,2})\s?['’′](?:\s?(?P<second>\d{1,2}(?:[.,]\d+)?)\s?(?:''|’’|[\"″”]))?)?(?:\s?(?P<side>[BNĐTEWS])(?![\w]))?", 0, _degrees),
    # A pair of quotation marks says nothing; a single one after a number means inches.
    ("\"»”", r"(?<![\w'’′])[\"“„«]([^\"“”„«»]*)[\"”»]", 0, r"\1"),
    ("'’′ Úú", r"\b(phút\s+(?:thứ\s+)?\d{1,3}(?:\s?\+\s?\d{1,2})?)\s?['’′]", re.I, r"\1"),
    ("'’′", r"(\d{1,3})['’′]\s?(\d{1,2})(?:''|’’|[\"”″])", 0, r"\1 phút \2 giây"),
    ("\"”″ 0", r"(?<=\d)\s?[\"”″](?!\w)", 0, " inch"),
    # Short forms with dots and slashes.
    (_P + " Vv", rf"\bv\.\s?v\b\.*(?=\s+[{_UPPER}])", re.I, "vân vân."),
    ("" + _P + "" + _T + " Vv", r"\bv\.\s?v\b\.*|(?<=[\s,])vv\b\.*(?=\s*(?:[,;)]|$))", re.I, "vân vân"),
    ("/ Vv", r"\bv/v\b", re.I, "về việc"),
    ("/ Kk", r"\bk/g\b\.*:?", re.I, "kính gửi"),
    ("/ Vv", r"\bđ/v\b", re.I, "đối với"),
    ("/", r"\bt/g\b", re.I, "thời gian"),
    ("/ Ee", r"\ba/c/e\b", re.I, "anh chị em"),
    ("/ Aa", r"\ba/c\b", re.I, "anh chị"),
    ("/ Ôô Bb", r"\b[Ôô]/[Bb]\b", 0, "ông bà"),
    ("/ Ll Đđ", r"\bđ/l\b", re.I, "định lý"),
    ("/ m", r"\bc/m\b(?!\s*\d)", 0, "chứng minh"),
    ("/ Đđ", rf"\b[Đđ]/[Cc](?=\s+[{_UPPER}])", 0, "đồng chí"),
    (":", r"\b(?:ĐC|Đ/[Cc]|đ/c)(?=\s*:)|\bđc(?=\s*:\s*\d)", 0, "địa chỉ"),
    ("N 0 o", r"\bNo\.?\s?(?=\d)", 0, "<en>number</en> "),
    ("M " + _T + " s", rf"\bMs\.?(?=\s+[{_UPPER}][{_LOWER}])", 0, "<en>miss</en>"),
    ("f t", r"\bft\.?(?=\s+[A-ZĐ])", 0, "<en>feat</en>"),
    (_T + " DJMSfs", r"\b(Mr|Mrs|Ms|Dr|Prof|St|Jr|Sr|vs)\.(?=\s?\w)", 0, r"\1 "),
    (_P + " Ee", r"\be\.g\.,?", re.I, "ví dụ"),
    (_P + " Ee", r"\bi\.e\.,?", re.I, "tức là"),
    (_P, rf"(?<![\w.])((?:[{_UPPER}]\.)+[{_UPPER}])\b\.?", 0, lambda m: m[1].replace(".", " ")),
    ("r 0", r"\btr\.\s?(?=\d)", 0, "trang "),
    (_T + " T Kk", r"\bT[Kk]\.?\s?(?=(?:[IVX]+|\d{1,2})(?!\w|[.,]\d|[\s.-]\d))", 0, "thế kỷ "),
    ("%/", r"%[oO0]\b|(?<=\d)\s?0/00\b", 0, "‰"),
    ("0", r"(\d)(?=(?:kilômét|ki lô|mét|tháng|năm|ngày|người|đồng|triệu|nghìn|ngàn|tỷ|phút|giờ|giây|tuổi|cái|con|lần|sao|điểm)\b)", 0, r"\1 "),
    ("0", r"(?<![\w.,])(\d{1,2})\s?in\s?(\d)(?!\w)", re.I, r"\1 trong \2"),  # "vắc xin 6in1"
    ("(", r"(?<![\w.,/-])(\d{1,3})\s?\(([a-zà-ỹđ ]+)\)\s*(?=[a-zà-ỹđ])", re.I, _repeated),
    # Titles before a name.
    ("K B C", r"\b(?:BS|Bs)\.?\s?CK\s?(II|I|2|1)\b", 0, r"BSCK\1"),
    ("K C 12I", r"\bCK\s(II|I|1|2)\b", 0, r"CK\1"),
    ("K S", rf"\bKS\.?(?=\s+(?:{_FAMILY})(?:\s+[{_UPPER}][{_LOWER}]*){{2}})|\bKS(?=\s+(?:xây dựng|cầu đường|phần mềm|cơ khí|điện|hoá|hóa|nông nghiệp|CNTT|trưởng|chính|giám sát|thiết kế|công trình)\b)", 0, "kỹ sư"),
    ("í T", r"\b(?:HT|TT|ĐĐ)\.\s*(?=Thích\s)", 0, lambda m: {"H": "hoà thượng ", "T": "thượng toạ ", "Đ": "đại đức "}[m[0][0]]),
    ("L m", rf"\bLm\.\s*(?=[{_UPPER}])", 0, "linh mục "),
    (_T, rf"(?<![\w.])(?:{_TITLE_NAMES})(?:\s?[.,/-]\s?(?:{_TITLE_NAMES})(?!\w))*\.\s*(?=[{_UPPER}](?:[{_LOWER}]|[.\s]|$))(?!(?:{_STARTS})\b)|(?<![\w.])(?:{_TITLE_NAMES})(?:\s?[.,/-]\s?(?:{_TITLE_NAMES})(?!\w))+", 0, _titles),
    # Places and addresses.
    (_T + " MPTp", r"\b(?:TP|Tp|tp)[.\s]*(?:HCM|Hcm|hcm)\b|\b(?:HCMC|tphcm)\b", 0, "thành phố Hồ Chí Minh"),
    (_T + " PTp", rf"\b(?:TP|Tp|tp)(?:\.\s*|\s)(?=[{_UPPER}])", 0, "thành phố "),
    ("Xx " + _T + " T", rf"\b(?:TX|Tx)(?:\.\s*|\s)(?=[{_UPPER}][{_LOWER}])", 0, "thị xã "),
    (_C + " T", rf"\bTT\.\s*(?=[{_UPPER}])|\bTT\s+(?=(?:[{_UPPER}][{_LOWER}]*\s?){{1,3}},\s*(?:huyện|H\.))", 0, "thị trấn "),
    ("8 M C", r"\bCMT\s?8\b", 0, "cách mạng tháng tám"),
    ("P 0", r"(^|[,;:(-]\s*|\b(?:tại|ở|về|đến|tới|gặp|qua|lên|là)\s+)P\.\s?(?=\d{3,4}\b)", 0, r"\1phòng "),
    ("Q " + _C, r"\bQ\.\s?(?=[A-ZĐ]{2,3}\b)", 0, "quận "),
    ("HPQTXpqĐ", rf"((?:^|[,;:(-])\s*|\d\s|\d [A-Z] |\b(?i:ở|tại|trên|thuộc|về|đến|từ|đi|qua|sang|gần|tới|khu|ngụ|trú|quê|sống|bán|thuê|công an|số \w+)\s+)([QPHXĐTqp])\.\s*"
     rf"(?=\d|(?:[{_UPPER}]\w*\s){{0,2}}[{_UPPER}]?\w*[àáảãạăằắẳẵặâầấẩẫậèéẻẽẹêềếểễệìíỉĩịòóỏõọôồốổỗộơờớởỡợùúủũụưừứửữựỳýỷỹỵđ])", 0,  # not the initial in "P. Smith"
     lambda m: m[0] if m[2] in "HXT" and m.string[m.end()].isdigit() else f"{m[1]}{_PLACES[m[2].upper()]} "),
    ("HPQX ,", rf"(,\s*)([QPHX])\.\s*(?=[{_UPPER}][{_LOWER}])", 0, lambda m: f"{m[1]}{_PLACES[m[2]]} "),
    ("0", r"\b(?![IVX]+\.\d\b)([A-Z]{1,3})\.(?=\d+\b)", 0, r"\1 "),
    ("K 0 Pp", r"((?:^|[,;(-]|\d)\s*)(?:KP|Kp)\.?\s?(?=\d)", 0, r"\1khu phố "),
    ("S N 29", r"\bSN\.?\s?(?=(?:19|20)\d\d\b)", 0, "sinh năm "),
    ("S 0", r"(?:^|(?<=[,;(] ))SN\.?\s?(?=\d)|\bSN\.?\s?(?=\d+\s*(?:,|ngõ|đường|phố|ngách))", 0, "số nhà "),
    ("L H 0", r"\bHL\.?\s?(?=\d)", 0, "hương lộ "),
    ("Q L", r"\bQL\.?\s?(?=\d)", 0, "quốc lộ "),
    ("L T 0", r"\bTL(?=\s*:?\s*\d+(?:[.,]\d+)?\s?(?:g|kg|gr|tấn|tạ)\b)", 0, "trọng lượng"),
    ("L T 0", r"\bTL\.?\s?(?=\d)", 0, "tỉnh lộ "),
    ("Đ T 0", r"\bĐT\.?\s?(?=\d{3}[A-Z]?\b(?![\s.]?\d))", 0, "đường tỉnh "),
    ("+ Kk", r"\b[Kk][Mm]\s?(\d+)\s?\+\s?(\d+)\b", 0, r"ki lô mét \1 cộng \2"),
    ("I S B", r"\bISBN(?:-1[03])?\s*:?\s*([\d-]{9,16}[\dX])\b", 0, lambda m: "ISBN " + ", ".join([_spell(g) if g.isdigit() else _spell(g[:-1]) + " ích" for g in m[1].split("-")])),
    ("ΦØφ⌀", r"[ΦØφ⌀]\s?(?=\d)", 0, "phi "),
    ("T - :", r"(\d{4}-\d\d-\d\d)T(\d\d:\d\d)(?::\d\d(?:\.\d+)?)?(?:Z|[+-]\d\d:?\d\d)?(?!\w)", 0, r"\1 \2"),
    # Papers of the state and of companies.
    ("-/", rf"(?<![\w/.,-])(?P<number>\d{{1,5}})(?:/(?P<year>(?:19|20)\d\d))?\s?[/-]\s?(?P<code>(?:[{_UPPER}][A-Za-zĐƯđư]*\d{{0,2}})(?:[-/&][{_UPPER}][A-Za-zĐƯđư]*\d{{0,2}})*)"
     r"(?:[-/](?P<last>20\d\d))?(?!\w)", 0, _document),
    ("/ ÔôĂăẬậỆệỈỉỊị", r"\b((?:NĐ|TT|NQ|QĐ|CV|CT|(?i:nghị định|thông tư|nghị quyết|quyết định|luật|chỉ thị|công văn|pháp lệnh))\s+(?:số\s+)?\d{1,5})/((?:19|20)\d\d)(?![\d/-])", 0, r"\1 năm \2"),
    # Quarters and halves of a year, nights of a tour.
    ("Q 1234", r"\bQ\s?([1-4])\s?[/.-]\s?(\d{4})\b", 0, r"quý \1 năm \2"),
    ("/ H", r"\bH([12])/(?=\d{4}\b)", 0, lambda m: "nửa đầu năm " if m[1] == "1" else "nửa cuối năm "),
    ("Q 1234", r"\b((?i:báo cáo|doanh thu|doanh số|kết quả|kinh doanh|lợi nhuận|cuối|đầu|hết|mục tiêu|kế hoạch|kpi|trong|BCTC|KQKD|LNST|LN|DT)\s+)Q([1-4])\b", 0, r"\1quý \2"),
    ("Q 1234", r"\bQ([1-4])(?=\s+(?:này|năm|tới|sau|trước|vừa|đạt|tăng|giảm|lãi|lỗ|doanh|\d{4})\b)", 0, r"quý \1"),
    ("Q 0", r"(?<![\w-])Q\.?\s?(\d{1,2})(?![\w/-]|\.\d)", 0, r"quận \1"),
    ("Đ N 0", r"\b(\d{1,2})N\s?(\d{1,2})Đ\b", 0, r"\1 ngày \2 đêm"),
    ("ă k", r"ă(?=k\b)", 0, "ắ"),
    ("0 AlÂâ", r"(?<=\d)\s?(?:ÂL|AL|âl|al)\b", 0, " âm lịch"),
    ("Dd 0", r"(?<=\d)\s?(?:DL|dl)\b(?!\s*\d)", 0, " dương lịch"),
    ("0", r"\b((?i:ship|phí|giá|chỉ|từ|với|mua|gói|cước|vé|lãi|deal|còn|trả|voucher|cọc)\s+)0\s?[đĐ](?!\w)|(?<![\w.,])0\s?Đ(?!\w)", 0, lambda m: (m[1] or "") + "0 đồng"),
    ("0 đ", r"(?<![\w.,])(\d|10|\d[.,]\d{1,2})\s?đ(?!\w)", 0, r"\1 điểm"),
    ("0 Đđ", r"\b((?:đạt|được|thang|tổng|chấm|trừ|cộng|dưới|trên)\s+)(\d\d(?:[.,]\d{1,2})?)\s?đ(?!\w)", re.I, r"\1\2 điểm"),
    ("0 v", r"(\d)\s?v(?=\s*(?:[x×]\s?\d|/\s?(?:lần|ngày))|\s+(?:sáng|trưa|chiều|tối|sau ăn|trước ăn|mỗi)\b)", 0, r"\1 viên"),
    ("0 t h", r"\b((?i:sau|trong|được|hơn|khoảng|mỗi|kỳ hạn|bảo hành|góp|thai|bé|cọc|thuê|vay)\s+)(\d{1,2})\s?th(?!\w)", 0, r"\1\2 tháng"),
    ("Vv 0", r"\b((?:lần|uống|sáng|trưa|chiều|tối|ngày|x)\s*)(\d{1,2}(?:/\d)?)\s?v\b", re.I, r"\1\2 viên"),
    ("/ Ppổ", r"\s?/\s?(?:cp|CP|cổ phiếu)\b", 0, " một cổ phiếu"),
    ("AEOQV 0", r"\b(TCVN|QCVN|ISO|IEC|ASTM)([\s/A-Z]*?)\s?(\d+)(?:-(\d+))?(?::(\d{4}))?(?!\w)", 0, lambda m: ", ".join([f"{m[1]}{m[2]} {m[3]}", *[g for g in (m[4], m[5]) if g]])),
    # Abbreviations whose meaning depends on their neighbours.
    ("&D V H", r"\b(?:VHTT\s?&\s?DL|VH\s?,\s?TT\s?&\s?DL|VHTTDL|VH-?TT\s?[&-]\s?DL)\b", 0, "văn hoá thể thao và du lịch"),
    ("&- V H", r"\bVH\s?[-&]\s?TT\b", 0, "văn hoá thể thao"),
    ("& P", r"\bNN\s?&\s?PTNT\b", 0, "nông nghiệp và phát triển nông thôn"),
    ("D &- Đ", r"\bGD\s?[&-]\s?ĐT\b", 0, "giáo dục đào tạo"),
    ("&- M N", r"\bTN\s?[&-]\s?MT\b", 0, "tài nguyên môi trường"),
    ("K &- C", r"\bKH\s?[&-]\s?CN\b", 0, "khoa học công nghệ"),
    ("K Đ &-", r"\bKH\s?[&-]\s?ĐT\b", 0, "kế hoạch đầu tư"),
    ("&- " + _C + " T", r"\bTT\s?[&-]\s?TT\b", 0, "thông tin truyền thông"),
    ("X B L", r"\bLĐ-?TB\s?[&-]?\s?XH\b", 0, "lao động thương binh xã hội"),
    ("P " + _T, r"\bPT\s?-\s?TH\b|\b((?i:đài|báo|kênh|sóng)\s+(?:và\s+)?)PTTH\b", 0, lambda m: (m[1] or "") + "phát thanh truyền hình"),
    ("&- M N", r"\bS?NN\s?[&-]\s?MT\b", 0, lambda m: ("sở " if m[0][0] == "S" else "") + "nông nghiệp và môi trường"),
    ("Đ C H", r"\bCNH\s?[-,]\s?HĐH\b", 0, "công nghiệp hoá, hiện đại hoá"),
    ("&- S H", r"\bTH\s?[&-]\s?THCS\b", 0, "tiểu học và trung học cơ sở"),
    ("P &- S", r"\bTHCS\s?[&-]\s?THPT\b", 0, "trung học cơ sở và trung học phổ thông"),
    ("X - K", r"\bKT\s?-\s?XH\b", 0, "kinh tế xã hội"),
    ("- B V", r"\bCB\s?-\s?CNV\b", 0, "cán bộ công nhân viên"),
    ("- V S", r"\bHS\s?-\s?SV\b", 0, "học sinh sinh viên"),
    ("X - A", r"\bANTT\s?-\s?ATXH\b", 0, "an ninh trật tự an toàn xã hội"),
    ("T C", r"\b(VKSND|TAND)\s?(TC|CC)\b", 0, lambda m: _ABBREVIATIONS[m[1]] + (" tối cao" if m[2] == "TC" else " cấp cao")),
    ("V H N", r"\bTNHH\s+(?:MTV|1TV)\b", 0, "trách nhiệm hữu hạn một thành viên"),
    ("D G", r"\b((?i:bộ|sở|phòng|ngành|cục|nxb|nhà xuất bản|nền)\s+)GD\b(?!\s?[&-])", 0, r"\1giáo dục"),
    ("V ÒòỘộỞở N", r"\b((?i:sở|bộ|phòng)\s+)NV\b", 0, r"\1nội vụ"),
    (_C + " ÒòỘộỞở C", r"\b((?i:sở|bộ|phòng)\s+)TC\b", 0, r"\1tài chính"),
    (_C + " ỘộỞở C", r"\b((?i:sở|bộ)\s+)CT\b", 0, r"\1công thương"),
    ("K C", r"\b((?i:sàn|công ty|cty|thị trường|cổ phiếu|mã|chơi|đầu tư)\s+)CK\b", 0, r"\1chứng khoán"),
    ("P S", r"\b((?:ĐH|CĐ|(?i:đại học|cao đẳng|trường|ngành))\s+)SP\b", 0, r"\1sư phạm"),
    ("Đ H", r"\b((?i:xuất|lấy|viết|in|gửi|mất)\s+)HĐ\b(?!\s+(?:lao động|thuê|mua bán))", 0, r"\1hoá đơn"),
    ("Đ H AGẻềỏử", r"\bHĐ(?=\s+(?:điện tử|GTGT|VAT|đỏ|tiền|bán lẻ)\b)", 0, "hoá đơn"),
    ("H Ờờ T", r"\b((?i:trường)\s+)TH\b(?!\s*(?:THCS|-|&))", 0, r"\1tiểu học"),
    ("H Ee T", r"\bTH(?=\s+(?i:true)\b)", 0, "<en>t h</en>"),
    ("W O", r"\bWHO\b", 0, "<en>w h o</en>"),
    ("N " + _C, r"\b((?i:thi|bằng|điểm|lễ|xét|đã|mới|đồ án|luận văn|khoá luận|khóa luận)\s+)TN\b|\bTN(?=\s+(?:THPT|THCS|ĐH|đại học|cấp|loại)\b)", 0, lambda m: (m[1] or "") + "tốt nghiệp"),
    ("K *Xx× T", r"\bKT(?=\s*:?\s*\d+(?:[.,]\d+)?\s?(?:cm|mm|m)?\s?[x×*X]\s?\d)", 0, "kích thước"),
    ("*x× CDNRS", r"\b([DRCSN])\s?[x×*]\s?([DRCSN])(?:\s?[x×*]\s?([DRCSN]))?\b", 0, lambda m: ", ".join([_SIDES[g] for g in m.groups() if g])),
    (_C + " BbÔôỚớỬử", r"\b((?i:hướng|ban công|BC|cửa chính|gió)\s+)(ĐN|TN|ĐB|TB|Đ|T|N|B)(?:\s?[-,]\s?(ĐN|TN|ĐB|TB))?\b", 0, lambda m: m[1] + _WINDS[m[2]] + (f", {_WINDS[m[3]]}" if m[3] else "")),
    ("-/–→ ADGIOPQRUV", rf"\b({'|'.join(_AIRPORTS)})\s?[-–/→]\s?({'|'.join(_AIRPORTS)})\b", 0, lambda m: f"{_AIRPORTS[m[1]]}, {_AIRPORTS[m[2]]}"),
    ("K " + _C, r"\b((?i:bài|làm|có|điểm|đề|giờ|lịch|lần)\s+)KT\b|\bKT(?=\s+(?:\d|một tiết|giữa|cuối|học|miệng|bài|chất|lại))", 0, lambda m: (m[1] or "") + "kiểm tra"),
    ("GK " + _C, r"\b((?i:thi|điểm|kiểm tra|bài|đề|ôn|học)\s+)(GK|CK)\b", 0, lambda m: m[1] + ("giữa kỳ" if m[2] == "GK" else "cuối kỳ")),
    ("K H", r"\bHK\s?(?=I|1|2|3|này|hè)", 0, "học kỳ "),
    ("V N 0", r"\bNV\s?(?=\d\b)", 0, "nguyện vọng "),
    ("( B T", r"\(BT\s*:?\s*(?=[<>≤≥]?\s?\d)", 0, "(bình thường "),
    ("B " + _T, r"\bBT\s?(?=\d)|\b((?i:làm|nộp|chữa|giải)\s+)BT\b", 0, lambda m: (m[1] or "") + "bài tập "),
    ("B T", r"\bBT(?=\s+(?:về nhà|trang|số|nhóm|tự luyện|SGK|cuối|chương)\b)", 0, "bài tập"),
    ("M N", r"\b((?i:trường|lớp|khối|cô giáo|ngành|bậc|cấp|GV)\s+)MN\b", 0, r"\1mầm non"),
    ("T VA", r"\b((?i:môn|sách|SGK|vở|bài|điểm|cô|thầy)\s+)(TV|TA)\b", 0, lambda m: m[1] + ("tiếng việt" if m[2] == "TV" else "tiếng anh")),
    ("H B", r"\b((?i:xin|săn|nhận|giành|cấp|suất|quỹ|được)\s+)HB\b|\bHB(?=\s+(?:toàn phần|bán phần|du học|\d+\s?%))", 0, lambda m: (m[1] or "") + "học bổng"),
    ("H B", r"\b((?i:xét|điểm)\s+)HB\b", 0, r"\1học bạ"),
    ("T K", r"\b((?i:điểm)\s+)TK\b", 0, r"\1tổng kết"),
    ("T D", r"\b((?i:tập|môn|giờ|tiết|học)\s+)TD\b", 0, r"\1thể dục"),
    ("T B C", r"\bTBC\b", 0, "trung bình chung"),
    ("S A", r"\bSA(?=\s+(?:thai|bụng|tim|tuyến|ổ bụng|vú|màu|đầu dò|[45]D|doppler)\b)|\b((?i:đi|làm|kết quả|phòng|phiếu)\s+)SA\b", 0, lambda m: (m[1] or "") + "siêu âm"),
    ("G Đ", r"\bGĐ(?=\s*(?:\d|[IVX]+\b|đầu|cuối|sớm|muộn))", 0, "giai đoạn "),
    ("K S", r"\b((?i:uống|dùng|tiêm|thuốc|kê|đơn|liều)\s+)KS\b", 0, r"\1kháng sinh"),
    ("T H A", r"\bTHA(?=\s+(?:độ|vô căn|thai kỳ|nguyên phát|thứ phát|kèm|\d))", 0, "tăng huyết áp"),
    ("T MBD", r"\b((?i:tiêm|truyền)\s+)(TM|TB|TDD)\b", 0, lambda m: m[1] + {"TM": "tĩnh mạch", "TB": "bắp", "TDD": "dưới da"}[m[2]]),
    ("T D", r"\bTDD\b", 0, "tiêm dưới da"),
    ("+- R h", r"\bRh\s?([+-])(?!\w)", 0, lambda m: "Rh " + ("dương" if m[1] == "+" else "âm")),
    ("+- ABO", r"\b(AB|[ABO])([+-])(?=[\s,.;)/]|$)", 0, lambda m: f"{_formula(m[1])} {'cộng' if m[2] == '+' else 'trừ'}" if re.search(r"\bmáu\b", m.string, re.I) else m[0]),
    ("0 B S", r"\bBS(?=\s*:?\s*\d{2}\s?-?[A-ZĐ])", 0, "biển số"),
    ("T S", r"\bTS(?=\s+(?:ngắn hạn|dài hạn|cố định|lưu động|đảm bảo|bảo đảm|ròng|thế chấp|chung|riêng)\b)", 0, "tài sản"),
    ("K H", r"(%\s+)KH(?=\s*(?:[,.;)]|$|năm|quý|tháng|cả năm|đề ra|giao|được giao))|\b((?i:hoàn thành|vượt|theo|lập|giao|so với)\s+)KH\b(?!\s?[&-])", 0, lambda m: (m[1] or m[2]) + "kế hoạch"),
    ("L " + _T, r"\b((?i:nộp|làm|bài|điểm|xong|chấm|deadline|hỏi)\s+)BTL\b|\bBTL(?=\s+(?:môn|nhóm|cuối|giữa|nộp|này)\b)", 0, lambda m: (m[1] or "") + "bài tập lớn"),
    ("P " + _C, r"\b((?i:nợ|đóng|nộp|miễn|giảm|thu|tăng|hoàn|tiền)\s+)HP\b|\bHP(?=\s+(?:kỳ|học kỳ|HK|năm học|tháng)\b)", 0, lambda m: (m[1] or "") + "học phí"),
    ("P H", r"\b((?i:ở|về|tại|từ|đi|ra|thành phố)\s+)HP\b", 0, r"\1hải phòng"),
    ("C T 0", r"(\d)\s?TC\b", 0, r"\1 tín chỉ"),
    ("H C", r"\b((?i:giờ|ngày|ca)\s+)HC\b", 0, r"\1hành chính"),
    ("P " + _C, r"\b((?i:đi|buổi|lịch|mời|vòng|qua|đậu|rớt|trượt|hẹn|kết quả)\s+)PV\b|\bPV(?=\s+(?:xong|online|lúc|vòng|trực tiếp|tại|ngay|ngày)\b)", 0, lambda m: (m[1] or "") + "phỏng vấn"),
    (_T + " Ss", r"\b((?:nộp|gửi|làm|duyệt|bộ|hoàn thiện|chuẩn bị|bổ sung|cầm|mang)\s+)hs\b|\bhs(?=\s+(?:photo|gồm|xin|vay|giấy|công chứng|đầy đủ|scan|gốc|online)\b)", re.I, lambda m: (m[1] or "") + "hồ sơ"),
    ("P B", r"\b((?i:các|trưởng|từng|toàn|mỗi|phụ trách)\s+)BP\b", 0, r"\1bộ phận"),
    ("A " + _C, rf"\bCA(?=\s+(?:phường|quận|huyện|xã|tỉnh|TP|thành phố|thị xã|thị trấn|địa phương|viên|[{_UPPER}][{_LOWER}]))|\b((?i:phía|bên|báo|cơ quan|trụ sở|đồn)\s+)CA\b", 0, lambda m: (m[1] or "") + "công an"),
    ("G Đ ẢảẸẹỖỗỘộỜờ", r"\b((?i:hộ|cả|mỗi|bố mẹ|người trong)\s+)GĐ\b", 0, r"\1gia đình"),
    (_T + " Kk", rf"\bk[vV]\b(?=\s+[{_UPPER}][{_LOWER}])|\bK[vV]\b(?=\s+(?:[{_UPPER}][{_LOWER}]|trung tâm|nội thành|ngoại thành|phía|miền))", 0, "khu vực"),
    ("K V 123", r"\bKV\s?([123])(-?NT)?\b", 0, lambda m: f"khu vực {m[1]}" + (" nông thôn" if m[2] else "")),
    ("X B", rf"\bBX(?=\s+[{_UPPER}][{_LOWER}])", 0, "bến xe"),
    ("B C", rf"\bBC(?=\s+[{_UPPER}][{_LOWER}])", 0, lambda m: "bưu cục" if re.search(r"bưu|kiện|đơn|giao hàng|shipper|post|GHN|GHTK", m.string, re.I) else m[0]),
    ("W C", r"\bWC\b", 0, "nhà vệ sinh"),
    ("Đ H ,", r"\bĐH(?=\s*,\s*(?:NL|MG|TL|WC|nóng lạnh|máy giặt|tủ lạnh|giường|quạt))", 0, "điều hoà"),
    ("L N ÁÌÒÓáìòóỀềỦủ", r"\b((?i:bình|máy|điều hoà,|điều hòa,|có|đủ)\s+)NL\b", 0, r"\1nóng lạnh"),
    ("G M ,ÒÓòóỀềỦủ", r"\b((?i:có|đủ|điều hoà,|điều hòa,|NL,|nóng lạnh,|TL,|tủ lạnh,)\s+)MG\b(?!\s?\d)", 0, r"\1máy giặt"),
    ("G " + _C, r"\b((?i:phí|hoa hồng|miễn)\s+)MG\b|\b((?i:cho|qua|không|ko|bên|làm|nghề)\s+)MG\b(?!\s?\d)|\bMG(?=\s+(?:miễn|nhà|đất|bđs|BĐS)\b)", 0, lambda m: (m[1] or m[2] or "") + "môi giới"),
    ("G M", r"(?<!\d)(?<!\d )\bMG\b", 0, "M G"),  # no milligram
    ("L " + _C, r"\b((?:MG|máy giặt|NL|nóng lạnh),\s+)TL\b|\bTL(?=\s*,\s*(?:MG|NL|ĐH|máy giặt|giường|tủ|bếp|nóng lạnh|điều h))", 0, lambda m: (m[1] or "") + "tủ lạnh"),
    ("L N", r"(\d)\s?NL\b", 0, r"\1 người lớn"),
    ("E", r"(\d)\s?TE\b|\bTE(?=\s+(?:dưới|trên|từ|cao|miễn|\d))", 0, lambda m: (f"{m[1]} " if m[1] else "") + "trẻ em"),
    ("Eẻ L N", r"\bNL(?=\s*[/,&+-]\s*(?:trẻ em|TE))", 0, "người lớn"),
    ("(L " + _C, r"\b((?i:còn|có|giá|được)\s+)TL\b(?!\s?\d)|((?:tỷ|tỉ|triệu|tr|\dk|đồng|rưỡi)\s+)TL\b|\(TL\)|\bTL(?=\s+(?:mạnh|cho|trực tiếp|thêm|nhẹ|chính chủ)\b)", 0, lambda m: (m[1] or m[2] or "") + "thương lượng"),
    ("0 M T", r"(\d)\s?MT\b", 0, r"\1 mặt tiền"),
    ("0 T", r"\b((?i:nhà|cao|xây|gồm)\s+)(\d{1,2})T\b", 0, r"\1\2 tầng"),
    # Seats in a plane or a cinema: "ghế 27H" is no hour and "27K" no price, "ghế 50K" is one.
    ("Gg 0 ABCDEFGHJK", r"\b((?i:ghế)(?:\s+số)?(?:\s+(?:của\s+\w+\s+)?là)?\s*:?\s+)(?!\d?[05]K)(\d{1,2}[A-HJK](?:(?:\s?,\s?|\s+(?:và|hoặc|hay)\s+)\d{1,2}[A-HJK])*)(?!\w)", 0,
     lambda m: m[1] + re.sub(r"(\d+)([A-HJK])", lambda d: f"{_integer(d[1])} {_LETTERS[d[2]]}", m[2])),
    # The registration of an aircraft, on its tail: "VN-A899".
    ("0 V N", r"(?<![\w.-])VN-([A-Z])(\d{2,4})(?![\w%]|[.,/-]\d)", 0, lambda m: f"vê en {_LETTERS[m[1]]} {_flight_number(m[2])}"),
    ("0", r"(?<![\w.-])([A-Z]{2}|vn|vj|qh)([ -]?)(\d{1,4})(?:\s?/\s?(?!19\d\d|20\d\d)(\d{3,4}))?(?![\w%]|[.,/-]\d)", 0, _flight),
    ("0 V", r"(?<![\w.,/-])0V[ -]?(?=\d{4}(?!\w|[.,/-]\d))", 0, "không vê "),  # flights of VASCO, no volts
    ("0", r"\b((?i:chuyến|chuyến bay|số hiệu|flight)\s+)(?!VN|VJ|QH|BL|VU)([A-Z]{2})\s?(\d{2,4})\b(?![.,]\d)", 0, lambda m: m[1] + _formula(m[2]) + " " + _spell(m[3])),
    (_T, r"\bhh(?=\s+\d|\s*:)|\b((?:có|hưởng|trả|chia|nhận|lương|\+)\s+)hh\b", 0, lambda m: (m[1] or "") + "hoa hồng"),
    ("% H", r"\bHH(?=\s+\d+\s?%)", 0, "hoa hồng"),
    ("B H", r"\b((?i:phí|mua|đóng|gói|tiền|công ty|cty|đại lý|hợp đồng|hđ)\s+)BH\b", 0, r"\1bảo hiểm"),
    ("P " + _T, r"\b((?i:độ|chỉ số|nồng độ)\s+)PH\b|\bPH(?=\s*[=<>:]?\s*\d)", 0, lambda m: (m[1] or "") + "pê hát"),
    (_T + " k ÓóĂăƯưẦầỀề", r"\b((?i:có|cần|năm|nhiều|chưa)\s+)kn\b", 0, r"\1kinh nghiệm"),
    (_T + " l", r"\blg(?=\s+(?:net|gross|tháng|cứng|cơ bản|thưởng|\d))", 0, "lương"),
    ("B Ểể " + _C, r"\b((?i:điểm)\s+)TB\b", 0, r"\1trung bình"),
    (": B T", r"\bTB(?=\s*:)", 0, "thông báo"),
    (_C + " C T", r"\bCT(?=\s+(?:UBND|HĐND|HĐQT|nước|tỉnh|xã|phường|huyện)\b)", 0, "chủ tịch"),
    (_C + " C T", r"\bCT(?=\s+(?:TNHH|CP|cổ phần)\b)", 0, "công ty"),
    ("M T ÀàẤấẶặ", r"\b((?i:mặt|nhà|đất)\s+)MT\b", 0, r"\1mặt tiền"),
    ("K T", rf"\bKTT(?=\s+[{_UPPER}][{_LOWER}])", 0, "khu tập thể"),
    (_C + " C", rf"\bCC(?=\s+[{_UPPER}][{_LOWER}])|\b((?i:căn hộ|nhà)\s+)CC\b", 0, lambda m: (m[1] or "") + "chung cư"),
    ("V H", rf"\bHV(?=\s+[{_UPPER}][{_LOWER}])", 0, "học viện"),
    ("L S", r"\bLS(?=\s+(?:\d|vay|tiết kiệm|huy động|cho vay|ngân hàng))", 0, "lãi suất"),
    ("D S", r"\bDS(?=\s+(?:lớp|thí sinh|học sinh|khách|nhân viên|trúng|những|các))", 0, "danh sách"),
    ("A H T", r"\b((?i:bệnh|điều trị|mắc|bn|bị)\s+)THA\b", 0, r"\1tăng huyết áp"),
    ("V B T", r"\bBTV(?=\s+(?:Tỉnh|Thành|Huyện|Đảng|Quận|Đoàn))", 0, "ban thường vụ"),
    ("P " + _T, r"\b(\d+)\s?(?:CP|cp)\b|\bCP(?=\s+(?:của|tăng|giảm|FPT|[A-Z]{3}\b))", 0, lambda m: (f"{m[1]} " if m[1] else "") + "cổ phiếu"),
    ("K M", r"(?<!\d)(?<!\d\s)\bKM\b(?!\s*\d+(?![\d.,]*\s?%))", 0, "khuyến mãi"),
    ("Kk 0", r"(?<![\w/])[Kk][mM](?:\s(?=\d)|(?=\d\d|[014-9]))", 0, "ki lô mét "),
    (_T + " k", r"\b[Cc]k(?=\s+(?:r|rồi|cho|qua|trước|nhé|nha|vào|liền|ngay|đủ|tiền|cọc|phí|ship|hết|lại|thiếu|dư|nhầm|xong|\d))", 0, "chuyển khoản"),
    (_T + " k", r"\b((?i:đã|để|bấm|sẽ|chưa|nhận|vừa|cần|em|chị|anh|mình)\s+)ck\b", 0, r"\1chuyển khoản"),
    (_T + " b ẾếỚớ", r"\b((?i:đến|tới)\s+)bh\b", 0, r"\1bao giờ"),
    ("D S", rf"\bSD(?=\s+(?:TK|tài khoản)\b|\s*:\s*[-+]?\d|\s+[-+]?{_AMOUNT}\s?(?:VND|VNĐ|đ|đồng|USD)\b)", 0, "số dư"),
    ("-", rf"(?<![\w)-])-(?={_AMOUNT}\s?(?:VND|VNĐ|vnd|vnđ|đ|đồng|USD)\b)", 0, "trừ "),
    (": D N", r"\bND(?=\s*:)", 0, "nội dung"),
    ("D T " + _C, r"\bDT(?=\s*:?\s*\d[\d.,]*\s?(?:[x×*]\s?\d[\d.,]*\s?)?(?:m|ha|km|cm)|\s+(?:đất|sàn|sử dụng|xây dựng|nhà|sân|căn hộ)\b)", 0, "diện tích"),
    ("D T", r"\bDT(?=\s*:?\s*(?:đạt|tăng|giảm|quý|thuần|năm|tháng|\d[\d.,]*\s?(?:tỷ|tỉ|triệu|tr|nghìn))\b)", 0, "doanh thu"),
    ("M T " + _C, r"\bMT(?=\s*:?\s*\d+(?:[.,]\d+)?\s?m\b|\s+(?:đường|phố|rộng|hẻm|kinh doanh|quốc lộ|QL|tỉnh lộ|chợ)\b)", 0, "mặt tiền"),
    ("% K C", r"\bCK(?=\s+\d+\s?%\s*(?:khi|trước|sau|tiền|cọc|qua))", 0, "chuyển khoản"),
    ("% K C", r"\bCK(?=\s+\d+\s?%)", 0, "chiết khấu"),
    ("A /" + _C, r"\bHA(?=[^.;!?\n]{0,30}\d{2,3}/\d{2,3}\b|\s+(?:cao|thấp|tăng|tụt|ổn định|tối đa|tối thiểu|tâm)\b)|\b((?i:đo|tụt|thuốc|chỉ số|theo dõi)\s+)HA\b", 0, lambda m: (m[1] or "") + "huyết áp"),
    ("/ p l", r"(\d)\s?l/p\b", 0, r"\1 lần một phút"),
    ("P N", r"(\d)\s?PN\b", 0, r"\1 phòng ngủ"),
    ("W C", r"(\d)\s?WC\b", 0, r"\1 nhà vệ sinh"),
    ("ZzỠỡ LMSX " + _T, rf"\b((?i:size|sz|cỡ)\s*:?\s+)({_SIZE}(?:\s?[-–/,]\s?{_SIZE})+)\b", 0, _sizes),
    ("ZzỠỡ " + _T, r"\b((?i:size|sz|cỡ)\s+)((?i:XS|S|M|L|X{1,3}L))\b(?!\s*=)", 0, lambda m: f"{m[1]}<en>{' '.join([*m[2].lower()])}</en>"),
    ("X L 2345", r"\b([2-5])XL\b", 0, r"\1 <en>x l</en>"),
    ("34 Pp", r"\bMP(?=[34]\b)", re.I, "<en>m p</en> "),
    ("2 BCGOP", r"\b([BCDOPG])2([BCOPG])\b", 0, lambda m: f"<en>{m[1].lower()} two {m[2].lower()}</en>"),
    (_C + " T ekqsơằếềốớủ", r"\bTT(?=\s+(?:tiền|hoá đơn|hóa đơn|trước|sau|đủ|khi|qua|bằng|online|nốt|hết)\b)", 0, "thanh toán"),
    ("T 0 EeẠạỦủ", r"\b((?i:theo|tại|của)\s+)TT(?=\s+(?:số\s+)?\d)", 0, r"\1thông tư"),
    ("Đ T (+0:", r"\bĐT(?=\s*:|\s*[\d(+])", 0, "điện thoại"),
    ("Đ T " + _C, rf"\bĐT(?=\s+(?:[{_UPPER}]|nam\b|nữ\b|quốc gia|bóng|futsal|trẻ))", 0, "đội tuyển"),
    ("/", r"(?<![\w/-])([A-ZĐ]{2,6})/(?=[A-ZĐ][A-Za-zĐđ0-9]+(?![\w/-]))", 0, r"\1, "),
    (_T, rf"(?<![/\w&-])({_NAMES})(?!\s?&|[/\w-])", 0, _abbreviation),
    ("0 NSV", r"(\d)(TCN|SCN|NV|HS|SV|CTV|VĐV|HCV|HCB|HCĐ)(?![\w/&-])", 0, lambda m: f"{m[1]} {_ABBREVIATIONS[m[2]]}"),
    (_T, rf"(?<![/\w&.-])({_SMALL})(?!\s?&|[/\w-]|\.\w)", 0, _abbreviation),
    ("V DĐ N", r"\b(\d{1,4})\s?VN[ĐD]\b", 0, r"\1 việt nam đồng"),
    ("V Đ N", r"\bVNĐ\b", 0, "việt nam đồng"),
    ("0", r"\b([A-Z]{3,6})(\d{1,16})(K?)\b", 0, _code),
    (_C + " AEFIJORUWXYZ", rf"\b(?:{_LOUD})\b", 0, lambda m: m[0].lower()),
    (_C, r"\b[A-Z]{5,}\b", 0, _capitals),
    (_T, r"\b(?i:(up|how|check|log|sign|made)[ -](to|in|out|up))\b", 0, lambda m: f"<en>{m[0].replace('-', ' ')}</en>" if m[0].lower().replace("-", " ") in _ENGLISH_PAIRS else m[0]),
    # Chat.
    (_T + " Kk", r"\b(?:ko|k0|hok)\b", re.I, "không"),
    (_T + " p k", r"(?<![\w.,/-])(?:kg|k|không) p(?=\s+[a-zà-ỹđ])", 0, "không phải"),
    ("K " + _T, r"(?:^|(?<=[.!?…] ))K(?=\s+(?:biết|bt|có|được|đc|phải|thể|cần|muốn|thích|hiểu|rõ|nên|sao|ai|gì|đâu)\b)", 0, "không"),
    # A single letter can also be a variable: "giá trị của k", "số thực r", "trục z".
    (_T + " k", r"(?<![\w.,-])(?<!\d )(?<!của )(?<!số )(?<!trị )(?<!biến )(?<!theo )(?<!bằng )(?<!là )(?<!và )kh?(?=\s+(?:biết|bt|bit|có|được|đc|dc|phải|thể|còn|cần|muốn|thích|hiểu|rõ|nên|đi|về|ăn|làm|thấy|"
     r"nhớ|sao|ai|gì|j|nữa|đâu|bao giờ|bị|cho|mua|bán|đủ|đúng|hết|nói|nghe|dám|chắc|ngủ|vào|ra|tin|sợ|quen|vui|đẹp|ngon|"
     r"kịp|trả lời|liên quan|thèm|xem|chơi|học|dùng|sai|khác|lấy|nhận|gửi|gọi|uống|mặc|mang|tốn|bằng|được|vấn đề|vđ|việc|"
     r"ạ|à|nhỉ|shop|ad|em|anh|chị|bạn)\b)", 0, "không"),
    (_T + " ?Óó", r"(?<=\s)k(?=\s*\?)|(\b(?i:có)\s+(?:[a-zà-ỹđ]+\s+){1,4})k(?=\s*[,.])", 0, lambda m: f"{m[1] or ''}không"),
    (_T + " a", r"\bng\s?ta\b", 0, "người ta"),
    (_T + " b", r"\b((?i:giá|hết|tổng|là|còn|phí|ship|size|lương|tiền|mất|cao|nặng)(?:\s+\w+){0,2})\s+bn\b(?!\s+(?:ơi|nhé|nha))|\bbn(?=\s+(?:tiền|vậy|1|một)\b)", 0,
     lambda m: f"{m[1]} bao nhiêu" if m[1] else "bao nhiêu"),
    (_T + " b", r"\bbn\b", 0, "bạn"),
    (_T, r"\b((?i:mấy|bây|trước|trc|từ|đến|tới|lúc|nãy|lại|vs lại)\s)h\b|(?:^|(?<=[,.] ))[Hh](?=\s+(?:tớ|mình|em|anh|chị|bạn|mày|mới|thì|đi|làm|này|tính|sao|mà|phải|chưa|đang|vẫn|là|cũng)\b)", 0,
     lambda m: f"{m[1] or ''}giờ"),
    (_T + " v sớ", r"\bnc(?=\s+(?:vs|với)\b)", 0, "nói chuyện"),
    ("t n", r"\btn(?=\s+(?:vs|với|cho|tớ|em|anh|chị|mày|mình|qua|lại|riêng|đi|nha|nhé)\b)", 0, "nhắn tin"),
    ("zZ", r"(?:^|(?<=[,.!?] ))[zZ](?=\s+(?:hả|à|thì|nha|nhé|ok|đi|mà|sao|thôi|được)\b)", 0, "vậy"),
    ("t r", r"(?<=[a-zà-ỹđ] )tr(?=\s*(?:[,.!?…]|$)|\s+(?:ơi|ạ|má|đất)\b)", 0, "trời"),
    (_T + " Vv", r"\b((?:ở|về|tại|sang|qua|người|hàng|đội|tuyển)\s+)vn\b", re.I, r"\1việt nam"),
    (_T + " a", r"(?<=[a-zà-ỹđ] )ah(?=\s*(?:[?.!,]|$))", 0, "à"),
    (_T + " Bb", r"\b(không|ko|có|đã|chưa|ai|mới)\s+(?:bt|bit|bik)\b", re.I, r"\1 biết"),
    (_T + " Bb", r"(?<![\w-])([Bb]t)(?=\s+(?:j|gì|chưa|ai|đâu|sao|là|được|đc|rồi|r|không|ko|k|hông|mà|thế|vậy|nữa|nên)\b)", 0, "biết"),
    (_T + " Bb", r"(?<![\w-])[Bb]t(?![\w-])", 0, "bình thường"),
    (_T + " k đ", r"\b((?i:đủ|theo|có|mọi|nhiều|xét|trong|với)\s+)đk\b", 0, r"\1điều kiện"),
    (_T + " k đ", r"\bđk(?=\s*(?:[?,.!]|$))", 0, "đúng không"),
    (_T + " k đ", r"\bđk\b", 0, "đăng ký"),
    (_T + " r", r"\b((?i:cổng|sân|tới|đến|về|ở|tại|lớp|bạn cùng|nhà)\s+)trg\b(?!\s+(?:nhà|đó|này|lúc|khi|ngày|tháng|năm|tuần|lớp|phòng))", 0, r"\1trường"),
    (_T + " k", r"(?<=[a-zà-ỹđ] )kg(?=\s+(?:shop|ạ|em|anh|chị|ad|vậy|v|nhỉ|bạn|được|có|biết|phải|thể|còn|cần|muốn|thích|hiểu)\b|\s*\?)(?<!nhiêu kg)(?<!mấy kg)(?<!một kg)(?<!mỗi kg)(?<!vài kg)(?<!nửa kg)(?<!theo kg)(?<!chục kg)(?<!trăm kg)", 0, "không"),
    ("j " + _T, rf"(?<![\w.,/>-])(?<!cột )(?<!số )(?<!biến )j(?=\s+[{_LOWER}]|\s*(?:[,.!?…]|$))", 0, "gì"),
    (_T + " Rr", r"\b(xong|về|ăn|đi|biết|hiểu|được|đến|tới|hết|có|ngủ|làm|mua|nói|thấy|gửi|chuyển|nhận|chán|mệt|đủ|đúng|trễ|muộn|"
     r"lâu|qua|khuya|sáng|trưa|chiều|tối|kịp|bận|đói|no|quên|nhớ|ổn|lỡ|hỏng|hư|mất|nghỉ|chốt|cọc|thôi|bảo|nghe|xem|đóng|mở|toán|đặt|trả|khoản|ok) r(?=\s*(?:[,.!?]|$)|\s+[a-zà-ỹđ])", re.I, r"\1 rồi"),
    (_T + " r", r"(?<=[a-zà-ỹđ] )r(?=\s+(?:nhé|nha|à|hả|đó|mà|ạ|nè)\b)", 0, "rồi"),
    ("Zz " + _T, r"\b(sao|gì|đâu|nào|ai|mấy|nhiêu|đi|làm|đó|ghê|dữ|quá|hay|đẹp|thế) z(?=\s*(?:[,.!?]|$)|\s+[a-zà-ỹđ])", re.I, r"\1 vậy"),
    (_T + " Vv", r"\b(sao|gì|đâu|nào|ai|mấy|nhiêu|đi|làm|đó|ghê|dữ|quá|hay|đẹp|thế|xong|về|rồi) v(?=\s*(?:[,.!?…]|$)|\s+(?:trời|má|bạn|em|anh|chị|ta|nè|ạ|hả|nhỉ|cà|ta)\b)", re.I, r"\1 vậy"),
    (_T + " dđ 0", r"(?<=\d )(?:đc|dc)(?![\w/-])", 0, "được"),
    (_T + " k", r"\b[Cc]k(?=\s+(?:cho\s+)?(?:tớ|mình|em|anh|chị|bạn|tui|tao|mày|shop)\s+\d)", 0, "chuyển khoản"),
    (_T, rf"(?<![\w.,/-])(?<!\d )(?<!cú )(?<!quả )({_CHAT_WORDS})(?![\w/-]| ?lon\b)\.?(?=\W|$)", 0,
     lambda m: _CHAT[m[1].lower()] + ("." if m[0].endswith(".") and m[1] != "vs" else "")),
    (_T + " 0", r"(?<=\d )(ng|sp|hs|sv|nv|ae)(?![\w/-])", 0, lambda m: _CHAT[m[1]]),
    (_T, r"(?<![\w.,/-])(" + "|".join(_SPOKEN) + r")(?![\w/-])", re.I, lambda m: _SPOKEN[m[1].lower()] if m[1] != "UK" else m[0]),
    (_T + " Vv UuÚú", r"\bviv[uú]t\b", re.I, "vi vút"),  # the name of this voice; "vut" alone would be read "vứt"
    ("q", r"\bq(?=[àáảãạăắằẳẵặâấầẩẫậèéẻẽẹêếềểễệìíỉĩịòóỏõọôốồổỗộơớờởỡợỳýỷỹỵ])", 0, "qu"),  # "qá", "qên"
    (_T + " IPp", r"\b(?:ip|Ip|iP)\s?(?=(?:\d{1,2}|x|xs|xr|se|X|XS|XR|SE)\b(?!\.\d))|\bIP\s?(?=1[1-9]\s*(?:pro|plus|prm|pm|promax|mini|thường|Pro|Plus)\b)", 0, "<en>iphone</en> "),
    (_T + " Rr Pp", r"\b(?:prm|promax)\b", re.I, "<en>pro max</en>"),
    ("V Ee Dd", r"\bVNe\s?ID\b", re.I, "<en>v n e i d</en>"),
    ("Ss Oo", r"\biOS\b", re.I, "<en>i o s</en>"),
    ("Dd Ll", r"\biCloud\b", re.I, "<en>i cloud</en>"),
    ("I P Ee", r"\bPCI-?[eE]\b", 0, "pê xê i e"),
    ("Hh", r"\b(h[aeiouơô])\1+\b", re.I,  # hihi, hahaha; "he" alone would be English
     lambda m: " ".join([m[1].lower().replace("e", "ê")] * min(len(m[0]) // 2, 4))),
    ("m", r"(?<!\d )\b[Hh]m+\b", 0, "hừm"),
    ("UuƯư", r"\b(?:u+hm+|umm+|ưmm*)\b", re.I, "ừm"),
    (_T + " Yy", r"\bcty\b", re.I, "công ty"),
    ("I A", r"\bAI\b", 0, "<en>a i</en>"),
    ("I T", r"\bIT\b", 0, "<en>i t</en>"),
    ("H " + _T + " p", r"\bpH\b", 0, "pê hát"),
    ("O S p", r"\bSpO(?:2|₂)", 0, "ét pê ô hai"),
    ("O í C", r"\b[Kk]hí CO\b", 0, "khí xê ô"),
    (": , 0", r"(?<=\d),(?=(?:[01]\d|2[0-3]):[0-5]\d(?![\d:]))|(?<=[A-ZĐ]\d),(?=\d:[0-5]\d(?![\d:]))", 0, ", "),
    (", 0", r"(?<=[^\W\d_]),(?=\d)", 0, ", "),  # "CN,8h"
    # Weekdays.
    ("ứ 0", r"\b[Tt]hứ\s+[2-7](?:\s*(?:,|-|và|hoặc|hay)\s*[2-7]){1,5}\b(?!\s*(?:giờ|h\b|[-/:]\s*\d|%))(?<!\d-\d)|"
     r"\b[Tt]hứ\s+[2-7](?:\s*-\s*[2-7]){2,5}\b", 0, _weekdays),
    ("ứ -~–—−", r"\b([Tt]hứ\s+[2-7])" + _DASH + r"(?:[Tt]hứ\s+)?([2-7])\b(?!\s*[-/]\s*\d)", 0, r"\1 đến thứ \2"),
    ("ứ -~–—− C", r"\b([Tt]hứ\s+[2-7])" + _DASH + r"CN\b", 0, r"\1 đến chủ nhật"),
    ("29", r"(?<![\w/.,-])(\d{1,2})\s(?:[Tt]hg|[Tt]h)\.?\s?(1[0-2]|[1-9]),?\s+((?:19|20)\d\d)\b", 0, r"\1 tháng \2 năm \3"),  # "24 thg 12, 2026" on a phone
    ("0", r"(?<![\w/.,-])(\d{1,2})\s(?:[Tt]hg|[Tt]h)\.?\s?(1[0-2]|[1-9])\b", 0, r"\1 tháng \2"),
    ("T 0", r"\bTh\s([2-7])(?=\s*(?:,|$|ngày))", 0, r"thứ \1"),
    ("0", r"\b(?:[Tt]hg|Th)\.?\s?(1[0-2]|[1-9])\b", 0, r"tháng \1"),
    ("T 0", r"\b((?i:kỳ hạn|kì hạn|bảo hành|BH|gói|góp|trả góp|thời hạn|hợp đồng|HĐ|thuê|vay|thử việc|hạn)\s+(?:từ\s+)?)(\d{1,2})\s?T(?!\w)", 0, r"\1\2 tháng"),
    ("% T", r"(?<![\w.,/-])(\d{1,2})T(?=\s*:?\s*\d{1,2}(?:[.,]\d{1,2})?\s?%)", 0, r"\1 tháng"),
    ("T /189", r"(?<!ga )(?<!sảnh )(?<!toà )(?<!tòa )(?<!khu )(?<!cổng )(?<!block )(?<!sống )\bT(?=(?:1[0-3]|[1-9])/(?:19|20)\d\d\b|(?:1[0-3]|[189])\b(?![/.,]?\d|\w))", 0, "tháng "),
    ("-~–—−", r"\b[Tt]([2-7])" + _DASH + r"[Tt]([2-7])\b", 0, r"thứ \1 đến thứ \2"),
    ("-~–—−", r"\b[Tt]([2-7])" + _DASH + r"(?:CN|cn)\b", 0, r"thứ \1 đến chủ nhật"),
    ("T 0", r"\bT([2-7])(?=\s*(?:,|và|&|hoặc|hay)\s*(?:T[2-7]|CN)\b|\s*,?\s*\(?\d{1,2}/\d{1,2}\b)", 0, r"thứ \1"),
    ("T 0", r"\bT([2-7])(?=\s*[:,]?\s*\d{1,2}\s?(?:[hg]\b|[hg:]\d\d|giờ))", 0, r"thứ \1"),
    ("0 T", r"(\d{1,2}[hg:](?:[0-5]\d)?['p]?\s+(?:(?:sáng|trưa|chiều|tối)\s+)?|\d{1,2}[/-]\d{1,2}(?:[/-]\d{2,4})?\s+)T([2-7])\b(?![/.]\d)", 0, r"\1thứ \2"),
    ("0 C N", r"(\d{1,2}[/-]\d{1,2}(?:[/-]\d{2,4})?\s+)CN\b", 0, r"\1chủ nhật"),
    ("N C 0", r"\bCN(?=\s*[:,]?\s*\d{1,2}\s?(?:[hg]\b|[hg:]\d\d|giờ))", 0, "chủ nhật"),
    ("/ N C", r"\bCN(?=\s*,?\s*\(?\d{1,2}/\d{1,2}\b)", 0, "chủ nhật"),
    ("ứ T 0", r"(\bthứ \d\s*(?:,|và|&|hoặc|hay)\s*)T([2-7])\b", 0, r"\1thứ \2"),
    ("ứ N C", r"(\bthứ \d\s*(?:,|và|&|hoặc|hay)\s*)CN\b", 0, r"\1chủ nhật"),
    ("0", r"\b((?:sáng|trưa|chiều|tối|đêm|hẹn|vào|cả|nghỉ|ngày|từ|đến|hôm|mỗi|hằng|hàng)\s+)T([2-7])\b(?!\s*/)", re.I, r"\1thứ \2"),
    ("0", r"\b[Tt]([2-7])(?=\s+(?:tuần|này|tới|sau|hằng tuần|hàng tuần|vừa rồi|đi|nghỉ|họp|học|ngày|sáng|trưa|chiều|tối|đêm|lúc)\b)", 0, r"thứ \1"),
    (_T, r"\b((?:sáng|trưa|chiều|tối|đêm|hẹn|vào|cả|nghỉ|ngày|từ|đến|hôm|mỗi)\s+)CN\b", re.I, r"\1chủ nhật"),
    ("N " + _C, r"\bCN(?=\s+(?:tuần|này|tới|sau|hằng tuần|hàng tuần|vừa rồi|nghỉ|ngày))|((?:\dh\d{0,2}|\sgiờ)\s+(?:(?:sáng|trưa|chiều|tối)\s+)?)CN\b", 0, lambda m: (m[1] or "") + "chủ nhật"),
    ("N C", rf"\bCN(?=\s+[{_UPPER}][{_LOWER}])", 0, "chi nhánh"),
    # Roman numerals.
    (_R, rf"^{_ROMAN}(?=\.\s)", 0, _roman),
    (_R + " -~–—−", rf"\b((?i:{_ROMAN_LEADS})\s+){_ROMAN}{_DASH}(?=[IVX]+\b)", 0, lambda m: f"{m[1]}{_roman(m)} đến {m[1]}"),
    (_R, rf"\b((?i:{_ROMAN_LEADS})\s+){_ROMAN}(?!-\w|\.[A-Z])", 0, lambda m: m[1] + _roman(m)),
    (_R, rf"(?<=[^\W\d_]{{2}}\s)(?=[IVX]{{2,}}\b){_ROMAN}(?!-\w\w|-\d)", 0, _roman),
    ("- IVX", rf"(?<=\d)-(?=[IVX]{{2}}|V\b){_ROMAN}(?![\w-])", 0, lambda m: " " + _roman(m)),
    ("Ýý Qq 0", r"\b(quý\s+[1-4])\s?[/.-]\s?(\d{4})\b", re.I, r"\1 năm \2"),
    ("0", r"\b([a-z]{2,})(?!(?:19|20)\d\d\b)(\d{4,})\b", 0, lambda m: f"{m[1]} {_spell(m[2])}"),
    # Licence plates, phone numbers, codes: before anything takes their parts for a sum or a day.
    ("0", r"(?<![\w.,/-])(?P<town>[1-9]\d)\s?-?\s?(?P<series>[A-ZĐ]{1,2}\d?)\s?[-– ]?\s?(?P<first>\d{3})\.(?P<last>\d\d)(?!\w|[.,]\d)", 0, _plate),
    ("XxỂể 0", r"\b(?P<lead>(?i:biển(?:\s+số|\s+kiểm soát|\s+số xe)?|biển kiểm soát|xe)\s*:?\s+)(?P<town>[1-9]\d)\s?-?\s?(?P<series>[A-ZĐ]{1,2}\d?)\s?[- ]\s?(?P<first>\d{4,5})(?P<last>)(?!\w|[.,]\d)",
     0, lambda m: m["lead"] + _plate(m)),
    ("0", r"\b(?P<lead>(?i:bien (?:so|kiem soat)(?: xe)?)\s*:?\s+)(?P<town>[1-9]\d)\s?-?\s?(?P<series>[A-Z]{1,2}\d?)\s?[- ]\s?(?P<first>\d{4,5})(?P<last>)(?!\w|[.,]\d)", 0, lambda m: m["lead"] + _plate(m)),
    ("0", r"(?<![\w.,/-])(?P<town>[1-9]\d)\s?-?(?P<series>[A-ZĐ]\d)\s?[- ]\s?(?P<first>\d{4,5})(?P<last>)(?!\w|[.,]\d)", 0, _plate),
    ("-/–", r"(\d[\d. ]{7,}\d)\s?[/–-]\s?(?=0\d[\d. ]{7,})", 0, r"\1, "),
    ("0", r"(?<![\w.,/-])(?:\(\+?84\)|\+84|\(0\d{1,3}\)|\(84[-. ]?\d{2}\)|0\d{1,4}|84(?=[-. ]\d{3}))(?:[\s.-]?\d{2,4}){2,4}(?!\w|[.,-]\d)", 0, _phone),
    ("89 1", r"(?<![\w.,/-])(?<!năm )(1[89]00)((?:[\s.-]?\d{2,6}){1,3})(?!\w|[.,]\d)", 0, _service),
    ("0", r"\b((?:gọi|gọi số|hotline|tổng đài|tong dai|đường dây nóng|đầu số|số máy lẻ|máy lẻ|nhánh|nhấn phím|soạn tin gửi|gửi tới số|gửi đến số|gửi)(?:\s+(?:số|tới|đến))?:?\s+)(\d{3,6})\b(?![.,/]?\d|\s*(?:nghìn|ngàn|triệu|đồng|dong\b|việt nam đồng|đ\b|k\b|người|cái|kg|g\b|m\b))",
     re.I, _digits),
    ("1 ÔôẢảỌọỎỏỐốỨứỮữ", r"\b((?:gọi|số|cảnh sát|cấp cứu|cứu hỏa|cứu hoả|chữa cháy|công an):?\s+)(11[1-5])((?:\s*(?:/|,|và|hoặc|hay)\s*11[1-5])*)\b(?![.,/]?\d)", re.I,
     lambda m: m[1] + _spell(m[2]) + re.sub(r"11[1-5]", lambda d: _spell(d[0]), m[3]).replace("/", ", ")),
    ("0", r"\b((?:mã(?:\s+(?:số|xác nhận|xác minh|xác thực|bưu chính|đơn|hàng|vận đơn|giảm giá|khuyến mãi|sinh viên|học sinh|nhân viên|khách hàng|thuế|otp|pin|vạch|đặt chỗ|đặt phòng|"
     r"giao dịch|hồ sơ|vùng))*|otp|mật khẩu|pin|cccd|cmnd|căn cước công dân|chứng minh nhân dân|tài khoản|số thẻ|thẻ|đuôi|căn cước|hộ chiếu|imei|pass|số báo danh|sê ri|serial|"
     r"mã số thuế|đơn hàng|hoá đơn|hóa đơn|số tài khoản)(?:\s+của\s+(?:quý khách|[^\s\d]+))?(?:\s+(?:là|số)|\s*:)*\s+)(\d{4,}(?:[\s.-]\d{2,6})*)\b(?!\s*(?:đồng|việt nam đồng|đ\b|VND|nghìn|triệu|người|mah\b))",
     re.I, _digits),
    # The same without marks, as banks and shops write. Never "ma" or "the" alone: they are "mà", "má", "thế" as well.
    ("0", r"\b((?:ma (?:otp|pin|xac nhan|xac minh|xac thuc|don hang|van don|giao dich|khach hang|dat cho|dat phong|so thue)|otp|mat khau|so tai khoan|stk|so dien thoai|sdt|"
     r"the (?:tin dung|ghi no|atm) (?:so|duoi))(?: cua (?:quy khach|ban|anh|chi|em|minh|shop))?(?: (?:la|so)|\s*:)*\s+)(\d{4,}(?:[\s.-]\d{2,6})*)\b(?![.,]\d|\s*(?:dong|đồng|việt nam đồng|d|đ|vnd|k|nghin|ngan|trieu|nguoi|mah)\b)",
     re.I, _digits),
    ("Ãã 0 Àà", r"(\bmã\b[^,;!?\n]{0,40}?\slà:?\s+)(\d{4,8})\b(?!\s*(?:đồng|việt nam đồng|đ\b|VND|nghìn|triệu|người)|[.,]\d)", re.I, _digits),
    ("0 Ll", r"(?<![\w.,/-])()(\d{4,8})(?=\s+(?:la|là)\s+(?:ma|mã|otp|mat khau|mật khẩu|số)\b)", re.I, _digits),
    ("-", rf"\b((?:hợp đồng|HĐ|hồ sơ|đơn|đơn hàng|mã|hoá đơn|hóa đơn|vận đơn|phiếu|khoản vay|biên bản)(?:\s+(?:số|hợp đồng))?\s*:?\s+)(\d{{3,8}}(?:-\d{{2,8}})+)\b(?!\s*(?:{_MONEY_WORD}|k\b|đ\b|{_COUNTED})\b)", re.I, _digits),
    ("ÒòĂă 0", r"\b((?:phòng|căn hộ|căn)\s+(?:số\s+)?)(\d{3,4})\b(?!\s*(?:người|m2|m²|triệu|tỷ|nghìn|mét))", re.I, _digits),
    # Thousands and millions with a capital letter, before it is taken for the letter of a code.
    ("Kk 0", r"(?<![\w.,])(\d{1,3}(?:\.\d{3})+)\s?[kK](?!\w)", 0, r"\1.000"),
    ("Kk 0", r"(?<![\w.,])(?<![A-Za-jl-z]-)(\d{1,4}(?:[.,]\d{1,2})?)(?:k|(?<=\d\d)\s?K|(?<=\d\d) k)(?!\w|-(?!\d))|(?<=giá )(\d)K\b", 0, _thousand),
    ("M 0 eswảờợ", rf"({_AMOUNT})\s?M(?=\s+(?:view|sub|follow|lượt|like|người|user|download|tải))", 0, r"\1 triệu"),
    ("$", rf"(?:US)?\$\s?({_AMOUNT})(?:\s?(K|M|B|nghìn|ngàn|triệu|tỷ|tỉ|thousand|million|billion)\b)?", 0,
     lambda m: " ".join([_plain(m[1]), {"K": "nghìn", "M": "triệu", "B": "tỷ", "thousand": "nghìn", "million": "triệu", "billion": "tỷ"}.get(m[2] or "", m[2] or ""), "đô la"])),
    ("0 Aa", r"\b((?:dòng|dòng điện|cường độ|sạc|nguồn|ổ cắm|cầu chì|aptomat|cầu dao)(?:\s+[a-zà-ỹđ]+){0,2}\s+\d{1,3}(?:[.,]\d)?)\s?A\b", re.I, r"\1 am pe"),
    ("A V 0", r"(\dV\s?[/-]?\s?\d{1,3}(?:[.,]\d)?)\s?A\b", 0, r"\1 am pe"),
    ("V B", r"\bBV(?=\d)", 0, "bệnh viện "),
    ("0 Mm", r"(\d)\s?([Mm])(?=\s+(?:nước mắm|nước cốt|nước tương|mắm|đường|muối|dầu|bột|tương|giấm|dấm|hạt nêm|tiêu|tỏi|hành|ớt|sữa|mật ong|rượu|sa tế|bơ|vani|gừng|ngũ vị|xì dầu|cà ri))", 0,
     lambda m: f"{m[1]} muỗng {'canh' if m[2] == 'M' else 'cà phê'}"),
    # A letter or two and a number: "A4", "VN30", "H2O", "12A1". Formulas also hold small letters and brackets.
    ("0", r"(?<=[^\W\d_]{3})-(?=v?\d{1,2}\.\d{1,2}\b)|(?<=\.\d)-(?=\d+[BMK]\b)|(?<=\d\d)(?=[A-Z]{2,}\d)", 0, " "),  # "Qwen-2.5", "WH-1000XM5"
    ("-", r"\b([A-ZĐ]{1,3})-(\d{1,3})-(\d{1,3})\b", 0, r"\1 \2 \3"),
    ("-", r"(?<=[^\W\d_])-(\d{1,3})([A-Z]{1,3})(\d?)(?![\w.-])", 0, lambda m: f" {_integer(m[1])} {_formula(m[2] + m[3])}"),  # "Su-30MK2"
    ("-", r"(?<=[^\W\d_])(?<!nghìn)(?<!triệu)(?<!đồng)(?<!tỷ)-(?=\d{1,3}(?![\w.-]|\s?/))|(?<=[a-zA-Z]\d)-(?=\d{3,5}[A-Z]{0,2}\b)", 0, " "),
    ("O 2 H", r"(?<=[A-Za-z)]\d)\.(?=\d?H2O)", 0, " chấm "),
    ("O x", r"\b(NO|SO|CO)x\b", 0, lambda m: _formula(m[1] + "x")),
    ("2", r"\bh2o\b|\bco2\b", 0, lambda m: _formula(m[0])),
    (_P + " 8", r"\b802\.11([a-z]{0,2})\b", 0, lambda m: f"8 không 2 chấm 11 {_formula(m[1])}"),
    ("0", r"\b([A-Z])(\d{1,2})\.(0\d)(?:\.(\d\d))?\b", 0, lambda m: f"{_LETTERS[m[1]]} {_integer(m[2])} chấm {_spell(m[3])}" + (f" chấm {_spell(m[4])}" if m[4] else "")),  # a flat: "S2.05"
    ("0", r"\b(?=\w*\d[A-Z]+\d)(?=\w*[A-Z]\d+[A-Z])[A-Z0-9]{6,20}\b", 0, _serial),
    ("EPRSV 0", r"\b(LPDDR|DDR|GDDR|NVME|PT|SM|CV)(\d)(X?)\b", 0, lambda m: _formula(m[1] + m[2] + m[3])),
    ("0", r"\b([A-ZĐ]{1,2})(?!(?:19|20)\d\d\b)(\d{4,8})\b(?![.,]\d)", 0, lambda m: " ".join([_LETTERS[c] for c in m[1]]) + " " + _model(m[2])),
    ("-", r"\b([A-Z]{2,6})-(\d{4,10})\b(?![.,]\d)", 0, lambda m: f"{m[1]} {_model(m[2])}"),
    ("H 0", r"\b(\d{3})H\b", 0, lambda m: f"{_integer(m[1])} hát"),  # a processor, no hours
    ("A / V", r"\bVN/A\b", 0, "vê nờ a"),
    ("/", r"\b([A-Z])/([A-Z])\b", 0, r"\1 \2"),
    ("+", rf"(?:(?<=[+>→] )|^|(?<=:\s))(\d{{0,2}})({_ELEMENTS})(?=\s*(?:\+|→|->|$|[.,;]\s*$))", 0, lambda m: _formula(m[0]) if "+" in m.string else m[0]),
    ("agloạốộử", rf"(?:\b|(?<=\d))((?:g|gam|mol|kim loại|nguyên tố|ion|nguyên tử|bột)\s+)({_ELEMENTS})(?![\w+-])", 0, lambda m: m[1] + _formula(m[2])),
    ("=", rf"\b({_ELEMENTS})(?=\s*=\s*\d+(?:[.,]5)?\b(?!\s?[a-zA-Z]))", 0, lambda m: _formula(m[1]) if len(m[1]) == 2 else m[0]),  # "biết Fe = 56"
    ("d", rf"\bdd(?=\s+(?:[A-Z(]|\d|làm|chứa|sau|muối|axit|bazơ|kiềm|thu|nước|có|này|trên|brom|hỗn hợp))|\b((?:trong|vào|được|lít|ml|g|gam|cho)\s+)dd\b", 0, lambda m: (m[1] or "") + "dung dịch"),
    (":= =ồ", r"\bC[Mm](?=\s*=)|(?<=nồng độ mol )CM\b", 0, "C M"),
    ("p", r"\bpt(?=\s+(?:có|vô|bậc|này|đã|trên|sau|hoành|đường|tương|trở|chứa|:))|\b((?:giải|hệ|nghiệm của)\s+)pt\b", 0, lambda m: (m[1] or "") + "phương trình"),
    ("<=>²³√∥≤≥⊥", r"(?<![\w.,])(?<!\d )(?!(?:AM|PM|OK|PE|CV|IQ|EQ|KB|MB|GB|TB)\b)([A-Z]{2}(?=\s*[=⊥∥]|\s*//)|[A-Z]{2,4}(?=²|³))", 0, lambda m: _formula(m[1]) if m[1] not in _ABBREVIATIONS else m[0]),
    (_C, r"\b((?:tam giác|cạnh|đoạn|đoạn thẳng|đường thẳng|góc|tứ giác|hình vuông|hình thang|hình bình hành|hình chữ nhật|hình thoi|tia|trung điểm(?: của)?|đường cao|trung tuyến|đường chéo|phân giác|quãng đường)\s+)([A-Z]{2,4})\b", re.I, lambda m: m[1] + _formula(m[2]) if m[2].isupper() else m[0]),
    ("<=>^|²³√≤≥", r"\b(W(?=[đt]\b)|[A-Z](?=tđ|max|min|hd))(tđ|đ|t|max|min|hd)\b(?=\s*(?:[-+=<>≥≤)/,.]|$))", 0, lambda m: f"{m[1]} {'tương đương' if m[2] == 'tđ' else m[2]}" if _SUM.search(m.string) else m[0]),  # "Rtđ", "Wđ"
    ("Hc", r"\b(?:hcn|HCN(?=\s+(?:[A-Z]{4}|có|là)\b))", 0, "hình chữ nhật"),
    ("Bb", r"\b(?:hbh|HBH(?=\s+(?:[A-Z]{4}|có|là)\b))", 0, "hình bình hành"),
    ("'’′ (=", r"\b([fyuvgh])['’′](?=\s*[=(])", 0, r"\1 phẩy"),
    ("Vv 0", r"(?<![\w.-])[vV]\.?(?=\d+\.\d)", 0, "vê "),
    ("0", r"(?<=[A-Z]{2})(?=\d+\.\d)|(?<=\d\.\d)(?=[A-Z]\b)", 0, " "),
    ("-", r"\b([A-Z])-([BCDFGHJKLMNPQRSTVWXZ]{2,3})\b", 0, lambda m: _formula(m[1] + m[2])),
    ("0" + _C, rf"(?<![\w.-])(\d{{1,2}})?((?:{_FORMULA}){{2,}}|(?:{_ELEMENTS})\d{{1,2}})(\d?\+(?!\w))?(?!\w)", 0,
     lambda m: (_integer(m[1]) + " " if m[1] else "") + _formula(m[2] + (m[3] or "")) if re.search(r"\d|[a-z]", m[2]) or m[2] in ("KOH", "KCN", "HCN") else m[0]),
    ("+-", rf"(?<![\w.-])((?:{_ELEMENTS})\d?|OH|NO3|SO4|CO3|HCO3|PO4|NH4)([+-])(?=[\s,.;:)]|$)(?!\s?\d)", 0, lambda m: _formula(m[1] + m[2]) if m[2] == "+" or len(m[1]) > 1 else m[0]),
    ("Pp 0", r"(?<![\w.-])(\d{1,4})(p)(?=\d{2}\b|\b(?=\s*(?:full|hd|video|60)))", re.I, r"\1 pê "),
    ("G /", r"\b([357]G|[2-6]G)(?:\s?/\s?([2-6]G))+\b", 0, lambda m: ", ".join([f"{g[0]} gờ" for g in m[0].replace(" ", "").split("/")])),
    ("0", r"(?<![\w.-])(?<!\d,)(?:[A-ZĐ]{1,3}\d{1,3}(?:[A-ZĐ]{1,2}\d{0,2}){0,2}|[A-ZĐ]\d{4}|\d{1,5}(?!(?:" + _CAPITAL_UNIT + r"|AM|PM|H)(?!\w))[A-ZĐ]{1,2}\d{0,2})(?![\w-]|\.\d)", 0, _symbols),
    # Variables: "4ac", "2x - 6 = 0", "= -b/a", "5! = 120", "f(x)".
    ("(", r"\b([fghFGP])\(([a-zA-Z])\)", 0, r"\1 \2"),
    ("! )*+-/=×", r"(\d|\bn)!(?=\s*[=+×*/)-])", 0, r"\1 giai thừa"),
    ("<=>^|²³√≤≥", r"(?<![\w])(\d*)(?!ba\b|ca\b|ma\b|na\b|xa\b|max\b|[kcdmn]m(?![a-z]))(a[bcdxyz]{1,2}|[bcdkmnpqxz]{2,3}|x[yz]{1,2}|[bckmnpq][xyz]|mgh|gh|mv|at|vt|gt)(?=[²³^]|\s?[-+=×*/)]|\s*$|\s[<>≥≤])", 0,
     lambda m: " ".join([p for p in (m[1], *[_LETTERS[c.upper()] for c in m[2]]) if p]) if _SUM.search(m.string) else m[0]),
    ("-− (,<=>≤≥", r"([=(,<>≥≤])\s?[-−]\s?(?=\d*[a-zA-Z]\b|∞)", 0, r"\1 âm "),
    ("<=>^|²³√≤≥ -–−", r"(?<![\w-])(\d*[a-zA-Z][²³]?|\d[²³]|[)])\s?[-−–]\s?(?=\d+[a-z]{0,3}\b(?!-)|[a-z]\b|\(|√)", 0, lambda m: f"{m[1]} trừ " if _SUM.search(m.string) else m[0]),
    # Money.
    ("5 r", r"(?<![\d.,])(\d{1,3})[.,]5\s?tr\b", 0, r"\1 triệu rưỡi"),
    ("5 r", r"(\d)\s?tr5\b", 0, r"\1 triệu rưỡi"),
    ("r 0", r"(\d)\s?tr(\d{1,3})\b", 0, r"\1 triệu \2"),
    ("r 0 đ", r"(\d)\s?trđ\b", 0, r"\1 triệu đồng"),
    ("r 0", r"(\d)\s?tr\b", 0, r"\1 triệu"),
    ("0 yỉỷ", r"(\d)\s?(?:tỷ|tỉ|ty)(\d{1,3})\b", 0, r"\1 tỷ \2"),
    ("2 Kk", r"\b((?:sinh|gen|thế hệ|lứa)\b[^.!?]{0,20}?)\b2k(\d{1,2})\b", re.I, r"\1hai ca \2"),
    ("2 Kk", r"\b((?:sinh|sn|gen|thế hệ|lứa|đời|tuổi|các bạn|mấy đứa|em|bé|hội|dân|học sinh|sinh viên)\s+(?:năm\s+)?)2k(\d{1,2})\b", re.I, r"\1hai ca \2"),
    ("5 k", r"(?<![\w.,])(\d{1,3})k5\b", 0, r"\1 nghìn rưỡi"),
    ("k 0", r"(?<![\w.,])(\d{1,3})k(\d{1,3})\b", 0, r"\1 nghìn \2"),
    ("$Ud $0" + _T, rf"(\d|{_MONEY_WORD})\s?(?:\$|US\$|USD\b|usd\b)", 0, r"\1 đô la"),
    ("U D S", r"\bUSD\b", 0, "đô la"),
    ("E€", rf"€\s?({_AMOUNT})|(\d|{_MONEY_WORD})\s?(?:€|EUR\b)", 0, lambda m: f"{m[1] or m[2]} ơ rô"),
    ("G£", rf"£\s?({_AMOUNT})|(\d|{_MONEY_WORD})\s?(?:£|GBP\b)", 0, lambda m: f"{m[1] or m[2]} bảng"),
    ("₩", rf"₩\s?({_AMOUNT})", 0, lambda m: f"{_plain(m[1])} won"),
    ("₫đ 0", r"(?<!\w)[₫đ]\s?(\d{1,3}(?:[.,]\d{3})+|\d{4,})(?!\w|[.,]\d)", 0, r"\1 đồng"),  # the price in a shop: "₫259.000"
    ("J¥ 0¥" + _T, rf"¥\s?({_AMOUNT})|(\d|{_MONEY_WORD})\s?(?:¥|JPY\b)", 0, lambda m: f"{m[1] or m[2]} yên"),
    ("0 d", r"(\d{1,3}(?:[.,]\d{3})+)\s?d(?!\w)", 0, r"\1 đồng"),  # "50.000d", typed without marks
    # The decision of the project owner: "VND" is said in full, "đ" is not.
    ("0" + _T + " DVdvđ", rf"(\d|{_MONEY_WORD})\s?(?:VND|VNĐ|vnđ|vnd)(?!\w)", 0, r"\1 việt nam đồng"),
    ("0" + _T + " đ₫", rf"(\d|{_MONEY_WORD})\s?[đ₫](?!\w)", 0, r"\1 đồng"),
    ("ồ", r"\bđồng\s+(?=việt nam đồng\b)", 0, ""),  # "5 triệu đồng VND"
    ("ồ 0", r"\b(nghìn|ngàn|triệu|tỷ|tỉ)\s+đồng\s+đồng\b", 0, r"\1 đồng"),
    ("5 àìệỉỷ", r"\b(nghìn|ngàn|triệu|tỷ|tỉ)\s+5(?=\s*(?:[,.;:!?)]|$)|\s+[a-zà-ỹđ])(?!\s+(?:nghìn|ngàn|trăm|đồng|triệu))", 0, r"\1 rưỡi"),
    # Numbers whose comma or point does not mean what it seems to mean.
    ("/½", rf"(?<![\w/.,-])(\d{{1,2}})(?:\s+1/2|\s?½)\s*({_PORTIONS})\b", 0, r"\1 \2 rưỡi"),
    ("0", r"(?<![\w.,/-])(?<!phòng )(?<!lớp )(?<!căn )[1-9]\d{0,2}(?:\s\d{3})+(?![\w/-]|[.,]\d|\s\d)", 0, lambda m: _integer(m[0].replace(" ", ""))),
    (", 0", r"(?<![\w.,])(\d{1,3}(?:,\d{3})+)(?=,?\s+[a-zà-ỹđ]|\s?(?:đ|đồng|đô la)\b)(?!\s*(?:" + _MEASURES + r")\b)", 0, lambda m: _integer(m[0].replace(",", ""))),
    (", 0", rf"(?<![\w.,])(?P<whole>0|[1-9]\d{{0,2}}),(?P<part>\d{{3}})(?=\s?(?:{_MEASURES}|{_MONEY_WORD}|{_UNIT})(?!\w)|\s?%)", 0, _comma),
    (", 0", r"(?<![\w.,])(?P<whole>0),(?P<part>\d{3})(?![\d,.]\d|\d)", 0, _comma),
    # Sums. A sign between numbers is a sum when "=" or "tính" is near.
    ("/", r"\s*//\s*(?=[A-Z]{2}\b)", 0, " song song với "),
    ("√", r"√\s?(?=\d|\()", 0, "căn bậc hai của "),
    ("^ 0", r"(?<=[\w)])\^\(?(-?\d+)\)?", 0, lambda m: " bình phương" if m[1] == "2" and re.search(r"[a-zA-Z)]$", m.string[: m.start()]) else " mũ " + m[1].replace("-", "trừ ")),
    ("÷", rf"({_AMOUNT}|\))\s?÷\s?(?={_AMOUNT}|\()", 0, r"\1 chia "),
    # Days, months, years.
    ("0 YyÁÙáùỒồ", r"\b((?:ngày|tháng|mùng|mồng)\s+)0(?=[1-9]\b)", re.I, r"\1"),
    ("= -–− /", r"(\d+/\d+)\s+[-−–]\s+(?=\d+(?:/\d+)?(?!\w))", 0, lambda m: f"{m[1]} trừ "),  # "3/4 - 1/2 = 1/4"
    ("/ =", r"(?<![\w/.,])(\d{1,2})/(\d{1,2})(?=\s?(?:π|[a-zA-Z]{1,3}[²³]|[a-z]\b|\())", 0, lambda m: f"{_fraction(int(m[1]), int(m[2]))} "),  # "V = 4/3πr³"
    ("~∽", r"(?<=[A-Z]{3})\s?[~∽]\s?(?=[Δ∆]?[A-Z]{3})", 0, " đồng dạng với "),
    ("/", rf"\b({_YEAR})/(\d\d(?:\d\d)?)(?![\w/-])", 0, _season),
    ("? -–", r"(\d{3,4})\?\s?[-–]\s?(?=\d{3,4}\b)", 0, r"\1 đến "),
    ("-– ă á", r"(\bnăm \d{3,4})\s[-–]\s(?=\d{1,2} tháng \d)", 0, r"\1 đến "),
    ("-~–—− /", rf"(?<![\w/.,-])({_DAY}/{_MONTH}(?:/{_YEAR})?){_DASH}(?={_DAY}/{_MONTH}(?!\d))", 0, r"\1 đến "),
    ("-~–—−", rf"\b({_YEAR}){_DASH}(?=(?:{_YEAR}|{_MONTH}/{_YEAR}|nay|hiện nay)\b)", 0, r"\1 đến "),
    ("-~–—−", rf"(?<![\w/.,-])({_MONTH}[/.]{_RECENT}){_DASH}(?=(?:{_MONTH}[/.])?{_RECENT}(?!\w))", 0, r"\1 đến "),
    ("12", rf"(?<![\w/.,-])(?P<day>\d{{1,2}})\s?(?P<sign>[/.-])\s?(?P<month>\d{{1,2}})\s?(?P=sign)\s?(?P<year>{_YEAR})(?!\w|[/.,-]\d)", 0, _date),
    ("12", rf"(?<![\w/.,-])(?P<year>{_YEAR})(?P<sign>[/.-])(?P<month>{_MONTH})(?P=sign)(?P<day>{_DAY})(?!\w|[/.,-]\d)", 0, _date),
    ("/", rf"(?<![\w/.,-])(?<!hẻm )(?<!ngõ )(?<!ngách )(?<!số )(?<!kiệt )(?<!nhà )(?P<day>{_DAY})/(?P<month>{_MONTH})/(?P<year>\d\d)(?!\w|[/.,-]\d)", 0, _date),
    ("Yy 0 Àà", rf"(?<=ngày )(?P<day>{_DAY})(?P<sign>[.-])(?P<month>{_MONTH})(?P=sign)(?P<year>\d\d)(?!\w|[/.,-]\d)", re.I, _date),
    ("-~–—− /", rf"(?<![\w/.,-])({_DAY}){_DASH}({_DAY})/({_MONTH})(?:/({_YEAR}))?(?!\w|[/.,-]\d)", 0, _days),
    ("/ Yy", rf"\b((?:ngày)\s+(?:{_DAY}\s*(?:,|và|&|-)\s*)+)({_DAY})/({_MONTH})(?!\w|[/.,-]\d)", re.I, lambda m: f"{m[1]}{int(m[2])} tháng {_month(m[3])}"),
    ("-/", rf"(?<![\w/.,-])(?P<month>{_MONTH})\s?[/-]\s?(?P<year>{_RECENT})(?!\w|[/.,-]\d)", 0, _month_year),
    ("29", rf"(?<![\w/.,-])(?P<month>{_MONTH})\.(?P<year>(?:19|20)\d\d)(?!\w|[/.,-]\d)", 0, _month_year),
    ("/ Áá", rf"\b(tháng\s+{_MONTH})/(\d\d)(?!\w|[/.,-]\d)", re.I, r"\1 năm 20\2"),
    ("0 EYeyÔôỄễ", rf"\b((?:ngày|hôm|sale|deal|lễ)\s+)({_DAY})\.({_MONTH})(?!\w|[/.,-]\d)", re.I, lambda m: f"{m[1]}{int(m[2])} tháng {_month(m[3])}"),
    ("0", r"\b((?:hoa|quà|tiệc|mừng|chúc mừng|ưu đãi|khuyến mãi|nghỉ|đồng giá|sự kiện|chương trình|thiệp|set|combo|siêu)\s+)(14\.2|8\.3|30\.4|2\.9|20\.10|20\.11|24\.12|25\.12|"
     r"9\.9|10\.10|11\.11|12\.12)(?!\w|[.,]\d)", re.I, lambda m: f"{m[1]}{m[2].split('.')[0]} tháng {_month(m[2].split('.')[1])}"),
    ("0", rf"\b((?:sáng|trưa|chiều|tối|đêm|từ|đến|tới|trước|sau|hết|dịp)\s+)({_DAY})\.({_MONTH})(?=\s*(?:[,;!?)]|\.?$|\.\s|-|–|đến|tới))", re.I,
     lambda m: f"{m[1]}{int(m[2])} tháng {_month(m[3])}"),
    ("ĂăẬậỮữỶỷ 0 Ss", rf"\b((?:thập niên|thập kỷ|những năm|năm)\s+)(\d\d(?:\d0)?|\d0)s\b", re.I, r"\1\2"),
    ("s 289", r"\b((?:1[89]|20)\d0)s\b", 0, r"những năm \1"),

    ("-~–—−", rf"\b({_YEAR}){_DASH}(\d\d)\b(?![\w./%-]|\s?(?:{_UNIT})(?!\w)|\s+(?:{_COUNTED})\b)", 0, _years),
    ("Rr 0", r"\b((?:mai|lúc|tầm|khoảng|đến|tới|từ|trước|sau|hẹn|sáng|trưa|chiều|tối|nay)\s+)(\d{1,2})r(?!\w)", re.I, r"\1\2 rưỡi"),
    ("7 / 4", r"(?<![\d/])24h?/7(?![\d/])", 0, "hai mươi bốn trên bảy"),
    # Clock times. "8g" is an hour next to another time or a time of the day, else grams.
    ("0 Mm", r"(?<![\w.,:/-])(?P<hour>\d{1,2})(?:(?::|h|g)(?P<minute>[0-5]\d))?\s?(?P<half>[AaPp])\.?[Mm]\b\.?(?!\s?pe\b)", 0, _half_day),
    (": ú", r"\b([Pp]hút(?:\s+thứ)?\s+)(\d{1,3}):([0-5]\d)(?![\w:])", 0, lambda m: f"{m[1]}{int(m[2])} giây {int(m[3])}"),
    (":", r"(?<![\w.,:/-])(\d{1,2}):([0-5]\d):([0-5]\d)(?![\w:])", 0, lambda m: f"{int(m[1])} giờ {int(m[2])} phút {int(m[3])} giây"),
    ("0", r"(?<![\w.,:/-])(\d{1,2})[hg]\s?(\d{1,2})\s?[mp'’:]\s?(\d{1,2})(?:s|''|\")?(?!\w)", 0, lambda m: f"{int(m[1])} giờ {int(m[2])} phút {int(m[3])} giây"),
    ("ú ờ 0", r"(\d\s+giờ)\s+00?\s+phút(?!\s+\d+\s+giây)", 0, r"\1"),
    ("ú ờ 0", r"(\d\s+giờ\s+)0(?=\d\s+phút)", 0, r"\1"),
    ("-~–—−", rf"(?<![\w.,:/-])(\d{{1,2}}[hg:](?:[0-5]\d)?){_DASH}(?=\d{{1,2}}[hg:][0-5]\d(?!\w))", 0, r"\1 đến "),
    ("0 ,vếớ", rf"(?<![\w.,/-])({_CLOCK})g(?=\s*(?:đến|tới|và|,)\s+\d{{1,2}}(?:[gh][0-5]\d|h|\s?giờ)(?!\w))", 0, r"\1 giờ"),
    ("0 g", rf"\b((?i:đến|tới|từ|trước|sau|khoảng|tầm)\s+)({_CLOCK})g(?=\s*(?:[,.;!?)]|$|(?:nha|nhé|ạ|nghen|là|thì|mới|sẽ|em|anh|chị|cô|hôm|ngày|mỗi|hằng|hàng|thứ)\b))", 0, r"\1\2 giờ"),
    ("0", r"(?<![\w.,:/-])(\d{1,3})\s?h\s?([0-5]\d|\d)(?:\s?(?:'|’|′|phút|ph|p)(?!\w))?(?![\w:]|[.,/]\d)", 0, _clock),
    ("0 g", rf"(?<![\w.,:/-])({_CLOCK})g([0-5]\d)(?:\s?(?:'|’|′|phút|ph|p)(?!\w))?(?![\w:]|[.,/]\d)", 0, _clock),
    ("ÚúỒồ 0", r"\b((?:lúc|hồi)\s+)(\d{1,2})g(?!\w)", re.I, r"\1\2 giờ"),
    ("0 g", r"(?<![\w.,/-])(\d{1,2})g(?=\s+(?:sáng|trưa|chiều|tối|đêm|khuya|kém|rưỡi|đúng)\b)", 0, r"\1 giờ"),
    ("0 g", r"(\b\d{1,2}(?:g\d\d|h|\sgiờ(?:\s\d+)?(?:\sphút)?)\s*(?:-|–|đến|tới|và|,|hoặc)\s*)(\d{1,2})g(?!\w)", 0, r"\1\2 giờ"),
    ("Úú 0 Ll", r"\b(lúc\s+)(\d{1,2})\.([0-5]\d)(?!\w|[.,]\d)", re.I, lambda m: f"{m[1]}{int(m[2])} giờ" + (f" {int(m[3])} phút" if m[3] != "00" else "")),
    ("-~–—−", rf"(?<![\w.,/:-])(\d{{1,2}}){_DASH}(?=\d{{1,2}}(?:h|:\d\d|\s?giờ)(?!\w))", 0, r"\1 đến "),
    ("-~–—−", rf"(\d{{1,2}}(?:h|\sgiờ(?:\s\d{{1,2}}\sphút)?)){_DASH}(?=\d{{1,2}}(?:h|:\d\d|\s?giờ))", 0, r"\1 đến "),
    ("0", r"(?<![\w.,/-])(\d{1,3}(?:[.,]\d+)?)\s?[hH](?!\w)", 0, r"\1 giờ"),
    (": -~–—−", rf"(?<![\w.,:/-])(?P<a>\d{{1,3}}):(?P<b>[0-5]\d){_DASH}(?=\d{{1,2}}:[0-5]\d)", 0, lambda m: _colon(m) + " đến "),
    ("-~–—− ờ", rf"(giờ(?:\s\d{{1,2}}\sphút)?\s(?:sáng|trưa|chiều|tối|đêm)){_DASH}(?=\d{{1,2}}\s?(?:giờ|h|:))", 0, r"\1 đến "),
    (":", r"(?<![\w.,:/-])(?P<a>\d+(?:[.,]\d+)?)(?::|\s:\s)(?P<b>\d+(?:[.,]\d+)?)(?!\w|[:/]\d)", 0, _colon),
    ("'’′", r"(?<![\w'’.,/])(\d{1,3})['’′](?=[\s.,;!?)/]|$)", 0, _minutes),
    # Ages, doses and other quantities.
    ("0 m t", r"(\d{1,2})m(?=\s+tuổi\b)", 0, r"\1 tháng"),
    ("0 m", r"\b((?:[Bb]é|con|cháu|[Tt]rẻ)\s+(?:được\s+|mới\s+)?)(\d{1,2})m(?=\s*(?:[,;!?)]|\.?$|\.\s)|\s+(?:rồi|mà|thì|bị|ăn|uống|nặng|biết|chưa|nhà)\b)", 0, r"\1\2 tháng"),
    ("0 wW", r"\b((?:thai|bầu|mẹ bầu)\s+(?:được\s+|đến\s+|tầm\s+|đang\s+)?)(\d{1,2})w(?!\w)", re.I, r"\1\2 tuần"),
    ("x× 0", r"(độ(?:\s?[CF])?|°[CF]?)\s?[x×]\s?(?=\d+\s?(?:p|ph|phút|['’′]|h|giờ|tiếng)(?!\w))", 0, r"\1 trong "),
    ("x 0 ,", r"(\d,\d+)x(?!\w|\s?\d)", 0, r"\1 lần"),
    ("(", r"\b((?:bé|con|cháu|trẻ|em|gái|trai|nam|nữ|cụ|ông|bà)\b[^.,;!?()]{0,20}\()(\d{1,2})t(?=\))", re.I, r"\1\2 tuổi"),
    ("+ m", r"\b(\d{1,2})m\+(?!\w)", 0, r"\1 tháng trở lên"),
    ("Ff", r"(\d)\s?mcf\b", re.I, r"\1 muỗng cà phê"),
    ("0 ms", r"(\d)\s?(?:tbsp|mc)\b", 0, r"\1 muỗng canh"),
    ("s p 0", r"(\d)\s?tsp\b", 0, r"\1 muỗng cà phê"),
    ("x 0", r"(\d(?:[.,]\d)?)x(?=\s+\d+\s?(?:MP|mm)\b)", 0, r"\1 ích,"),
    ("A ,", r"(\d,\d+)\s?A\b", 0, r"\1 am pe"),
    ("U / Ll", r"(\d)\s?U(?=/(?:L|l|ml|mL)\b)", 0, r"\1 u"),
    ("/ Ldl", r"(\d)\s?ng/(m[lL]|d[lL])\b", 0, lambda m: f"{m[1]} na nô gam trên {_UNITS[m[2]]}"),
    ("= N", r"(\d)\s?N\b(?=[^\w]*$|\s*[.,;)])", 0, lambda m: f"{m[1]} niu tơn" if re.search(r"\b[FPTN]\w{0,3}\s*=", m.string) else m[0]),
    ("0", r"(?<![\w.,])([1-9]\d)t(?!\w)", 0, r"\1 tuổi"),
    ("0", r"\b((?:bé|con|cháu|trẻ|em|gái|trai|nam|nữ)\s+)(\d)t(?!\w)", re.I, r"\1\2 tuổi"),
    ("0", r"\b((?:xe|tải|tải trọng|trọng tải|trọng lượng|khối lượng|nặng|hàng|chở|chứa)\s+(?:trên\s+|dưới\s+|hơn\s+|từ\s+)?)(\d{1,3}(?:[.,]\d)?)\s?t(?!\w)", re.I, r"\1\2 tấn"),
    ("0 ÊÒêòỚớỦủỪừ", r"\b((?:dưới|trên|từ|đủ|tròn|lên)\s+)(\d{1,2})t(?!\w)", re.I, r"\1\2 tuổi"),
    ("/ 5", r"(?<![\d/])50/50(?![\d/])", 0, "năm mươi năm mươi"),
    ("Xx× 0", rf"\b({_DOSES})\s*[x×X]\s*(?=\d)", 0, r"\1, "),
    ("Xx 0", r"\b((?:gấp|tăng|nhanh|nhân|lãi|mạnh|rẻ|cao|hơn)\s+(?:gấp\s+|hơn\s+)?\d+(?:[.,]\d+)?)\s?[xX]\b(?!\s?\d)", re.I, r"\1 lần"),
    ("x 6789", r"\b([6-9])x\b(?!\s?\d)", 0, r"\1 ích"),
    ("*Xx× 0", rf"(\d\s?(?:{_UNIT})?|[)²³])\s?[xX×*]\s?(?=\d|\()", 0, r"\1 nhân "),
    ("x 0", r"(?<=[a-zà-ỹđ] )x(?!86\b|64\b|32\b)(\d{1,3})(?![\w-]|[.,]\d)", 0, lambda m: f"nhân {m[1]}" if "=" not in m.string else m[0]),
    ("x× 0", r"(?<=[a-zà-ỹđ)]) [x×] (?=\d)", 0, " nhân "),
    ("0 Kkm", r"\b(\d{1,2})\s?(km|kg|m|Km|Kg)\s?(\d{1,2})\b(?![.,]\d|\s?(?:cm|mm|g|m)\b)", 0, _measure),
    ("°º", r"(\d)\s?[°º]\s?(\d)(?!\d)", 0, r"\1 độ \2"),
    ("0", r"\b((?:sốt|nhiệt độ|nóng|lạnh|nước|lên|xuống|tới|đến|còn|khoảng)\s+-?\d{1,3}(?:[.,]\d)?)\s?C\b", re.I, r"\1 độ xê"),
    # From - to with a unit or an amount of money on both sides.
    ("-~–—− AVWz", rf"(?<![\w.,/-])({_AMOUNT}\s?(?:V|Hz|W|kW|A|Ah|mAh|v|w)){_DASH}(?={_AMOUNT}\s?(?:V|Hz|W|kW|A|Ah|mAh)\b)", 0, r"\1, "),
    ("-~–—−", rf"(?<![\w.,/-])({_AMOUNT}\s?(?:(?:{_MONEY_WORD}|{_UNIT})\s?(?:đồng|đô la)?)?){_DASH}(?={_AMOUNT}\s?(?:{_MONEY_WORD}|đô la|{_UNIT})(?![\w²³]))", 0, r"\1 đến "),
    ("/ 0", rf"(\d\s?(?:{_UNIT}))\s?/\s?(?=(?:100|1000|1\.000|10|50|30|1)\s?(?:g|ml|mL|km|kg|l|L|m2|m²|ha)(?!\w))", 0, r"\1 trên "),
    ("/", rf"({_AMOUNT}\s?(?:{_UNIT})|[A-Z])\s?/\s?(?={_AMOUNT}\s?(?:{_UNIT}|am pe)(?!\w))(?!\d+\s?h\b)", 0, r"\1, "),
    # What is left of a/b and a-b.
    ("/", r"(\d+/\d+)([A-Z])\b", 0, r"\1 \2"),
    ("/", r"(?<![\w/.,-])\d{1,4}[A-Z]?(?:/\d{1,4}[A-Z]?){2,3}(?![\w/])", 0, lambda m: m[0].replace("/", " trên ")),
    ("/ 568", r"(?<![\w/.,-])(\d{1,2})\s?/\s?(64|128|256|512)(?=\s?(?:[GT]B?|gb)?(?!\w))", 0, r"\1, \2"),  # memory and storage of a phone
    ("/ ABb", r"(?<![\w/.,-])(\d{1,3}(?:[.,]\d{1,2})?)\s?/\s?(\d{1,4})(?=\s?(?:[GMT]B|gb|mb|mAh)(?!\w))", 0, r"\1 trên \2"),
    ("/", r"(?<![\w/.,-])(\d{1,2}[.,]\d{1,2})\s?/\s?(\d{1,3})(?!\w|[/.,]\d)", 0, r"\1 trên \2"),
    ("/", rf"(?<![\w/.,-])(?P<a>\d{{1,2}})/(?P<b>\d{{1,3}})\s?(?=(?:{_MEASURES})\b)", 0, lambda m: _fraction(int(m["a"]), int(m["b"])) + " " if 0 < int(m["a"]) < int(m["b"]) else m[0]),
    ("/", r"(?<![\w/.,-])(?P<a>\d{1,4})\s?/\s?(?P<b>\d{1,4})(?!\w|/\d|[.,]\d)", 0, _slash),
    ("-", r"(?<![\w./-])([1-5])-([1-6])-([1-5])(?:-([1-3]))?(?![\w/-])", 0, lambda m: " ".join([g for g in m.groups() if g])),
    ("-", r"(?<![\w.,/-])(\d{1,2})-(\d{1,2})-(\d{1,2})(?!\w|[/.,-]\d)", 0, r"\1, \2, \3"),
    ("-~–—−", rf"(?<![\w.,/-])(?P<a>{_AMOUNT}){_DASH}(?P<b>{_AMOUNT})(?!-\d|/\d)", 0, _dash),
    # Words after "/": "35k/ly" is "một ly", "km/h" is in the units, "xanh/đỏ" two words.
    ("/ ÁÚáúĂăỀề", r"(?<!\d )(?<!\w \w)\b(ngày|giờ|sáng|tháng)\s?/\s?(tháng|phút|chiều|năm)(?:\s?/\s?(năm|giây|tối))?(?!\w)", re.I, _list),
    ("/", rf"({_MONEY_WORD}|rưỡi|đô la|\d)\s?/\s?(h|th|ng)(?!\w)", 0, lambda m: f"{m[1]} một {_CHAT_EACH[m[2]]}"),
    ("í / k", r"(?<=lít)\s?/\s?(?=\d+\s?km\b)", 0, " trên "),
    ("/", rf"({_MONEY_WORD}|rưỡi|đô la|ơ rô|bảng|%|\d|giờ|phút|{_COUNTED})\s?/\s?(?=(?:{_EACH})(?!\w))", 0, r"\1 một "),
    (_T + " eêỗộừ", rf"\b(một|mỗi|trên|theo|từng)\s({_WIDE_UNIT})(?![\w²³])", 0, lambda m: f"{m[1]} {_UNITS[m[2]]}"),
    ("/", rf"(?<=[{_LOWER}]{{2}})\s?/\s?(?=\d)", 0, ", "),
    ("0", rf"(?<![\w.,/:-])(?<!số )(?<!mã )(?<!phòng )(?<!bàn )(?<!tổ )(?<!lô )(?<!mục )(?<!bài )(?<!câu )(?<!điều )(?<!thứ )(?<!lớp )(?<!tầng )(?<!khu )0([1-9])(?=\s+(?:{_COUNTED}|bản|chiếc|laptop|máy|tập|hồ sơ|văn bản|liên|tờ|cây|khoản|trường hợp|trình dược viên|công ty|đơn vị|dự án|bị cáo|nạn nhân|đối tượng|ô tô|cán bộ|chiến sĩ|giáo viên)\b)", 0, r"\1"),
    ("0", rf"((?:^|[:,;+(]|\b(?:và|gồm|có|tặng|kèm|cấp|mua|nhận|tuyển))\s*)(?<!\d,)0([1-9])(?=\s+[{_LOWER}]{{2,}})", re.I, r"\1\2"),
    ("+", rf"(?<![\w.,/-])(\d{{1,4}})\+\s?(?=(?:{_COUNTED})\b)", 0, r"hơn \1 "),
    # Numbers with their units, then all other numbers.
    (">", r"(?<=[\w)])(?<!<en)(?<!</en)\s?>\s?(?=[\d(-])", 0, " lớn hơn "),
    ("<", r"(?<=[\w)])\s?<\s?(?=[\d(-])", 0, " nhỏ hơn "),
    ("14 ẠạỨứ", r"\b(thứ|hạng)\s+([14])\b(?!\s*[.,]\d)", re.I, _ordinal),
    ("-–−", rf"(?:(?<=[\s(])|^)(?P<minus>[-–−])(?P<number>{_AMOUNT})\s?(?P<unit>{_UNIT})(?P<per>(?:/(?:{_PER_UNIT}))*)(?![\w²³])", 0, _quantity),
    ("0", rf"(?<![\w.,/-])(?P<minus>)(?P<number>{_AMOUNT})\s?(?P<unit>{_UNIT})(?P<per>(?:/(?:{_PER_UNIT}))*)(?![\w²³])", 0, _quantity),
    ("/", rf"\s?/\s?({_WIDE_UNIT})(?![\w²³])", 0, lambda m: f" trên {_UNITS[m[1]]}"),
    ("(", rf"\b((?:cao|dài|rộng|sâu|dày|nặng|lượng|thể tích|dung tích|thời gian|đường|tốc|vận tốc|tốc độ|diện tích|kính|khoảng cách|công suất|cạnh)(?:\s[{_LOWER}]+)?\s?)\((m|g|l|s|h|km/h|m/s|{_WIDE_UNIT})\)", 0, lambda m: f"{m[1]}({_UNITS.get(m[2]) or _SPEEDS[m[2]]})"),  # "chiều cao (m)"
    ("/", rf"(?<=[{_LOWER}]{{2}})(?<!ngày)(?<!tháng)(?<!năm)(?<!giờ)(?<!phút)(?<!đêm)(?<!người)\s?/\s?(?=(?:ngày|đêm|tuần|tháng|năm|người|lần|khách|phòng|buổi|lượt)(?!\w|/))", 0, " một "),
    ("0", r"(?<![\w.,])(\d+[.,]\d+)([A-ZĐ])(?!\w)", 0, lambda m: f"{_amount(m[1].replace('.', ','))} {_LETTERS[m[2]]}"),  # "0,5M", "diesel 0.05S"
    ("²", r"(?<=[\w)])²", 0, " bình phương"),
    ("³", r"(?<=[\w)])³", 0, " mũ 3"),
    ("/", rf"(?<=[{_LOWER}>])\s?/\s?(?=[{_LOWER}{_UPPER}][{_LOWER}]|Ý\b)", 0, ", "),
    ("0", rf"(?<=[{_LOWER}]{{2}})(?=\d)", 0, " "),
    ("=", r"\s?=\s?", 0, " bằng "),
    ("≥", r"\s?≥\s?", 0, " lớn hơn hoặc bằng "),
    ("≤", r"\s?≤\s?", 0, " nhỏ hơn hoặc bằng "),
    ("≠", r"\s?≠\s?", 0, " khác "),
    ("≈", r"\s?≈\s?", 0, " xấp xỉ "),
    ("±", r"\s?±\s?", 0, " cộng trừ "),
    (">»›", rf"(?<=[{_LOWER}A-Z]{{2}})(?<!<en)(?<!</en)\s*[>›»]\s*(?=[^\W\d_]{{2}})(?!<)", 0, ", "),  # "Cài đặt > Mạng"
    ("-–−", rf"(?:(?<=[\s(])|^)(?P<minus>[-–−])(?P<number>{_AMOUNT})(?!\w)", 0, _number),
    ("0", rf"(?<![\w.,])(?P<minus>)(?P<number>{_AMOUNT})(?!\w)", 0, _number),
    (".", rf"(?<![\w.])([{_UPPER}])\.(?=\s+[{_UPPER}])", 0, lambda m: _initial(m) if m[1] in _LETTERS else m[0]),
    ("", r"(?<![\w/-])[ĐđĂăÂâẮắẰằẲẳẴẵẶặẤấẦầẨẩẪẫẬậ](?![\w/-])", 0, lambda m: _ALONE[m[0].lower()]),
    # Quotes are silent, but sea-g2p reads a closing ' as "phẩy". A pause inside a sentence is a comma, not a full stop.
    ("'‘’", r"(?<!\w)['’‘]|['’‘](?!\w)", 0, ""),
    (".…", rf"\s*(?:…|\.{{3,}})(?=\s+[{_LOWER}])", 0, ","),
]


_TEX = {
    "times": "×", "cdot": "×", "div": "÷", "pm": "±", "leq": "≤", "le": "≤", "geq": "≥", "ge": "≥", "neq": "≠", "ne": "≠", "approx": "≈", "infty": "∞", "circ": "°",
    "to": "→", "rightarrow": "→", "Rightarrow": "→", "pi": "π", "Delta": "Δ", "alpha": "α", "beta": "β", "angle": "∠", "parallel": "∥", "perp": "⊥", "in": "∈",
    "quad": " ", "left": "", "right": "", "text": "", "mathrm": "", "displaystyle": "",
}


def _tex(m: re.Match) -> str:
    """ "$\\frac{a}{b} \\times 2$" as it would be typed: "a/b × 2"."""
    s = m[1] or m[2] or m[3] or m[4]
    s = re.sub(r"\\[dt]?frac\s?\{([^{}]*)\}\s?\{([^{}]*)\}", r"\1/\2", s)
    s = re.sub(r"\\sqrt\s?\{([^{}]*)\}", r"√\1", s)
    s = re.sub(r"\\([a-zA-Z]+)", lambda d: _TEX.get(d[1], d[1]), s)
    return re.sub(r"[{}\\_]", "", re.sub(r"\^\s?\{([^{}]*)\}", r"^\1", s).replace("^°", "°"))


def without_markdown(text: str) -> str:
    """The text of an answer in Markdown, line by line: no code blocks, marks, tables and addresses of links."""
    text = re.sub(r"\$\$([^$]+)\$\$|\\\(([\s\S]+?)\\\)|\\\[([\s\S]+?)\\\]|(?<![\w$])\$(?=[^\s$])([^$\n]*[A-Za-z=^\\][^$\n]*)(?<=[^\s$])\$(?![\w$])", _tex, text)
    text = re.sub(r"^[ \t]*(```|~~~)[^\n]*\n[\s\S]*?(?:^[ \t]*\1[^\n]*$|(?![\s\S]))", "", text, flags=re.M)
    text = re.sub(r"^[ \t|:*_=-]*[-*_=|]{2,}[ \t|:*_=-]*$", "", text, flags=re.M)  # rules, also those of tables
    text = re.sub(r"^([^*\n]*(?<![\w.,])[1-7])\*(?=[\s,.;:)]|$)", r"\1 sao", text, flags=re.M)
    text = re.sub(r"!?\[([^\]\n]*)\](?:\([^)\n]*\)|\[[^\]\n]*\])", r"\1", text)
    text = re.sub(r"<(https?://[^\s>]+)>", r"\1", text)
    text = re.sub(r"</?(?!en>)[a-zA-Z][a-zA-Z0-9]*(?:\s[^<>\n]*)?/?>", " ", text)
    text = re.sub(r"^[ \t]*(?:>[ \t]*)*(?:#{1,6}[ \t]+|[-*+•‣◦–][ \t]+)?(?:\[[ xX]\][ \t]+)?", "", text, flags=re.M)
    text = re.sub(r"[ \t]*\|[ \t]*(?=\n|$)|^[ \t]*\|[ \t]*", "", text, flags=re.M)
    text = re.sub(r"[ \t]*\|[ \t]*", ", ", text)
    text = re.sub(r"(?<=\d) ?\* ?(?=\d)", " x ", text)
    return re.sub(r"\*\*+|~~|`+|(?<![\w*])\*(?=\S)|(?<=\S)\*(?![\w*])|(?<!\w)_+(?=\S)|(?<=\S)_+(?!\w)", "", text)


_VOWEL = re.compile(r"[AEIOUYÀ-ÃÈ-ÊÌÍÒ-ÕÙÚÝĂĨŨƠƯẠ-Ỹ]", re.I)
# English function words. The second group also looks like Vietnamese without its marks: "thế", "thật", "ít", "bút", "hơn".
_ENGLISH_WORDS = set(
    "of and is are was were with this you your have has from what how when where which why who will would should could they their our we for been if about there these those some because into "
    "only very much many please just don't can't it's i'm i'll".split()
)
_ENGLISH_MAYBE = set("the that it but than then my not at by get".split())
# A Vietnamese syllable without its marks.
_BARE_SYLLABLE = re.compile(
    "(?:ngh?|gh|gi|nh|kh|ph|th|tr|ch|qu|[bcdghklmnprstvx])?(?:a|ac|ach|ai|am|an|ang|anh|ao|ap|at|au|ay|e|ec|ech|em|en|eng|enh|eo|ep|et|eu|i|ia|ich|iec|iem|ien|ieng|iep|iet|ieu|im|in|inh|ip|it|iu|"
    "o|oa|oac|oach|oai|oan|oang|oanh|oat|oay|oc|oe|oen|oet|oi|om|on|ong|op|ot|u|ua|uan|uang|uat|uay|uc|ue|uech|uenh|ui|um|un|ung|uo|uoc|uoi|uom|uon|uong|uop|uot|uou|up|ut|uu|uy|uya|uych|uyen|uyet|"
    "uynh|uyt|y|yem|yen|yeu)"
)
_KEEP = "qzq"  # placeholder that sea-g2p passes through unchanged


def is_english_text(text: str) -> bool:
    """No Vietnamese letter, an English function word, and enough words that are no Vietnamese syllable: the numbers are read in English too.

    Many people and banks write Vietnamese without its marks: "The tin dung duoi 4417 vua thanh toan" is not English."""
    if re.search("[À-ỹ]", text):
        return False
    words = [w.lower().replace("’", "'") for w in re.findall("[A-Za-z][a-z'’]+", text)]
    foreign = sum([not _BARE_SYLLABLE.fullmatch(w) for w in words])
    return any([w in _ENGLISH_WORDS for w in words]) and 4 * foreign >= len(words) or any([w in _ENGLISH_MAYBE for w in words]) and 2 * foreign >= len(words)


def _is_shouting(text: str) -> bool:
    """ALL CAPS and rAnDoM cApS, which sea-g2p would partly spell out."""
    if re.search("[A-Z][0-9₀-₉]", text) and not re.search("[À-ỹ]", text):  # a formula such as "2KOH + CO2"
        return False
    # A bank message is full of abbreviations ("SD TK 1234: 5.000.000 VND"), that is not shouting.
    words = [w for w in re.findall(r"[^\W\d_]{2,}", text) if w not in _ABBREVIATIONS and _VOWEL.search(w)]
    odd = [w for w in words if w == w.upper() or re.search(rf"[{_LOWER}][{_UPPER}]", w)]
    said = [w for w in odd if len(w) > 4 or not w.isascii() or re.fullmatch(_READABLE, w.lower())]  # not only "KPI, OKR, BMI"
    return len(words) >= 3 and len(said) > 1 and len(odd) >= 0.75 * len(words)


# English abbreviations that would become a Vietnamese word in small letters.
_CAPITAL_WORDS = {"AI", "IT", "CEO", "CFO", "COO", "USB", "ATM", "EU", "UAE", "USA", "UK", "OTP", "IP", "ID", "UFO", "APP"}


def _quiet(m: re.Match) -> str:
    """A shouted word in small letters, unless it is an abbreviation, a Roman numeral or a code."""
    word, after = m[0], m.string[m.end() : m.end() + 8]
    if re.fullmatch(r"\d{1,2}[HG](?:[0-5]\d)?P?", word):
        return word.lower()
    if word == "AI" and re.search(r"^\s+(?:ĐI|CŨNG|CÓ|LÀ|SẼ|ĐÃ|MUỐN|BIẾT|ĐƯỢC|NẤY|MÀ|KHÔNG|CHƯA|CẦN|THÍCH|NGỜ|ĐANG|HAY|BẢO)\b", after):
        return "ai"
    if word in _ABBREVIATIONS or word in _TITLES or word in _CAPITAL_WORDS:
        return word
    if word in ("VI", "XI", "I", "V", "X") and not re.search(rf"\b(?:{_ROMAN_LEADS})\s+$", m.string[: m.start()], re.I):
        return word.lower()  # "HÀNH VI", "XI MĂNG"
    return word if re.fullmatch(r"[BCDFGHKLMNPQRSTVXZĐ]{2,}|[IVX]+|\dK|\d+(?!M[23]$)[A-WYZ]\d+|[A-ZĐ]{1,3}\d+", word) else word.lower()


def _signs(text: str) -> set[str]:
    """The characters of the text and the five that stand for more, see _RULES."""
    signs, words = set(text), re.findall(r"[^\W_]+", text)
    if not signs.isdisjoint("123456789"):
        signs.add(_D)
    if _CAPITALS.search(text):
        signs.add(_C)
    if not _SHORT_FORMS.isdisjoint([w.lower() for w in words]):
        signs.add(_T)
    if _POINT.search(text):
        signs.add(_P)
    if not _ROMANS.isdisjoint(words):
        signs.add(_R)
    return signs


@lru_cache(maxsize=None)
def _compiled(pattern: str, flags: int) -> re.Pattern:
    return re.compile(pattern, flags)


_NEEDS = [[frozenset(group) for group in need.split()] for need, _, _, _ in _RULES]


def _apply(text: str) -> str:
    signs = _signs(text)
    for groups, (_, pattern, flags, replacement) in zip(_NEEDS, _RULES):
        for group in groups:
            if signs.isdisjoint(group):
                break
        else:
            new = _compiled(pattern, flags).sub(replacement, text)
            if new != text:
                text, signs = new, _signs(new)
    return text


def expand(text: str) -> str:
    """Numbers, dates, units, abbreviations and chat words of one line in words."""
    text = " ".join(re.sub("[\u00ad\u200b-\u200f\u2060\ufeff]", "", text).replace("Ð", "Đ").replace("ð", "đ").split())
    text = re.sub(rf"\bdd(?=[{_LOWER}])", "đ", re.sub(rf"\bD[Dd](?=[{_LOWER}])", "Đ", text))  # an unfinished "đ"
    if "en>" in text:  # normalized before: what is between the tags is ready
        parts = re.split("(<en>[^<]*</en>)", text)
        if len(parts) > 1:
            return "".join([p if p.startswith("<en>") and p.endswith("</en>") else f"{' ' * p.startswith(' ')}{expand(p)}{' ' * p.endswith(' ')}" for p in parts]).strip()
        text = " ".join(re.sub("</?en>", " ", text).split())  # a tag without its other half
    if is_english_text(text):
        return text
    # Very long chains such as "1.1.1.1..." are read as a list.
    text = re.sub(r"(?:\d+[.,:/-]){12,}\d*", lambda m: re.sub(r"\D+", ", ", m[0]), text)
    if _is_shouting(text):
        text = re.sub(rf"\b({_TITLE_NAMES})\.\s*(?=[{_UPPER}])", lambda m: _TITLES[m[1]] + " ", text)
        text = re.sub(r"\bTP\.\s*(?!HCM)", "thành phố ", text)
        text = re.sub(r"[^\W_]+", _quiet, text)
    text = _apply(_pronouns(text))
    # sea-g2p makes one "năm" (five, year) out of two: "mỗi năm năm mươi", "không năm năm sáu".
    text = re.sub(r"\b(năm) (?=năm\b)", rf"\1 {_KEEP} ", text, flags=re.I)
    return " ".join(text.split())


def repair(expanded: str, normalized: str) -> str:
    """Fix sea-g2p's output: the letter P is "pê", not "phê", and month 4 is "tháng tư"."""
    # The longest first: "MPEG" is a part of "MPEGPS". (The order of a set changes with every start of Python.)
    for word in sorted(set(re.findall(rf"\b[{_UPPER}]*P[{_UPPER}]*\b", expanded)), key=len, reverse=True):
        names = [_LETTERS.get(c, "") if c != "P" else "phê" for c in word]
        if all([n != "" for n in names]):
            spelled = " ".join(names)
            normalized = re.sub(rf"\b{spelled}\b", spelled.replace("phê", "pê"), normalized)
    return re.sub(r"\btháng bốn\b", "tháng tư", normalized.replace(f"{_KEEP} ", ""))
