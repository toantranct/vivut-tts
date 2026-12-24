"""REPORT.md (Vietnamese) and index.html, the local listening page, from the evaluation results.

The page is one file: audio is embedded, votes stay in the browser, nothing is sent anywhere.
"""
from __future__ import annotations

import base64
import hashlib
import html
import io
import json
import re
from collections import Counter
from pathlib import Path

import numpy as np

from training.vi.benchmark_systems import BUSY
from training.vi.eval_metrics import FS, binomial, speech_db

LISTEN_SENTENCES = 16
TONES = ("ngang", "huyền", "sắc", "hỏi", "ngã", "nặng")
TONE_NAMES = dict(zip(("ngang", "huyen", "sac", "hoi", "nga", "nang"), TONES))
ROLES = {
    "onset": "phụ âm đầu", "glide": "âm đệm", "nucleus": "nguyên âm", "coda": "âm cuối",
    "tone": "thanh",
}
# How the sounds of the judge are written in Vietnamese; the others are written as they are.
SPELLING = {
    "sil": "không nghe thấy", "ɗ": "đ", "z": "d, gi", "ɹ": "r", "ɣ": "g", "x": "kh", "k": "c",
    "ŋ": "ng", "ɲ": "nh", "f": "ph", "s": "x, s", "t": "th", "t̪": "t", "ʧ": "ch, tr", "w": "u đệm",
    "iə": "ia", "iɛ": "iê", "uə": "uô, ua", "yə": "ươ, ưa", "aː": "a", "əː": "ơ", "a": "ă",
    "ə": "â", "ɛ": "e", "e": "ê", "o": "ô", "ɔ": "o", "y": "ư", "ĕ": "a (như trong anh, ách)",
    "-c": "c, ch", "-k": "c (như trong óc, ốc)", "-ŋ": "ng", "-ɲ": "nh", "-w": "u, o", "-j": "i, y",
}
CLASS_NAMES = {
    "sibilant": "Âm xát răng: x, s, d, gi, r",
    "fricative": "Âm xát khác: ph, v, kh, g, h",
    "stop": "Âm tắc đầu tiếng: b, đ, t, th, c, tr, ch",
    "nasal": "Âm mũi đầu tiếng: m, n, nh, ng",
    "glide": "Âm l, âm đệm, âm lướt cuối: o, u, i, y",
    "final_stop": "Âm cuối tắc: p, t, c, ch",
    "final_nasal": "Âm cuối mũi: m, n, ng, nh",
    "vowel": "Nguyên âm",
    "tone": "Thanh",
}
PAIR_NAMES = {
    "tone": "Sáu thanh (mai, mài, mái, mải, mãi, mại)",
    "stop": "Sắc và nặng trước âm tắc (mắt, mặt)",
    "coda": "Âm cuối (cát, các, cáp; lan, lang, lam)",
    "onset": "Phụ âm đầu (ta, tha, đa)",
}
ZEROBENCH = {
    "vietnamese": "Thuần Việt", "code_switch": "Chen tiếng Anh", "challenging": "Có số, viết tắt",
}
NORMALIZER_SETS = {
    "dev": "Dùng để chỉnh quy tắc", "heldout": "Câu mới, đợt 1", "heldout2": "Câu mới, đợt 2",
    "heldout3": "Câu mới, đợt 3", "zerobench": "ZeroBench, câu có số và viết tắt",
}
PROBLEMS = {
    "crash": "báo lỗi", "nan": "số hỏng (NaN)", "silent": "không có tiếng", "per": "đọc sai nhiều",
    "length": "quá dài hoặc quá ngắn", "silence": "ngắt quá lâu", "click": "tiếng lách tách",
    "clipping": "vỡ tiếng",
}
# From the model cards of these systems (December 2026), for reference only.
PUBLISHED = [
    ["tiny-voca-vi 0.2.4, giọng nam / nữ (Bắc)", "4,77 triệu",
     "48 từ: đúng thanh 70,8% / 89,6%; lỗi ký tự 0,25% / 0,27%",
     "PhoWhisper-medium; câu của tác giả", "Apache-2.0"],
    ["tiny-voca-vi 0.2.1, Quỳnh Anh / Trúc Ly / Mai Anh", "4,77 triệu",
     "48 từ: đúng thanh 79,2% / 91,7% / 75,0%; lỗi ký tự 0,09% (Quỳnh Anh)",
     "PhoWhisper-medium; câu của tác giả", "Apache-2.0"],
    ["sanoTTS vi-nano", "110 nghìn", "lỗi từ 17,61% (câu thường), 13,77% (câu có ký hiệu)",
     "Qwen3-ASR-1.7B; 200 câu Wikipedia", "GPL-3.0"],
    ["ZeroTTS", "202 triệu",
     "ZeroBench, lỗi từ: thuần Việt 0,16%, chen tiếng Anh 0,97%, có số và viết tắt 1,75%",
     "PhoWhisper-large; đưa vào chữ thô, tính theo từ", "MIT"],
    ["VoxCPM2", "2 tỷ", "bộ đa ngôn ngữ MiniMax, lỗi từ tiếng Việt 3,3%",
     "máy nghe và câu của tác giả", "Apache-2.0"],
]


# -- formatting ---------------------------------------------------------------------------
def num(x: float | None, digits: int = 1) -> str:
    return "–" if x is None else f"{x:.{digits}f}".replace(".", ",")


def rate(e: dict | None, scale: float = 100.0, digits: int = 1) -> str:
    """"3,1 [2,4–3,9]"."""
    if not e or e["value"] is None:
        return "–"
    v, lo, hi = (num(scale * e[k], digits) for k in ("value", "lo", "hi"))
    return f"{v} [{lo}–{hi}]"


def share(right: int, n: int) -> str:
    """"60/75 (80,0% [69,6–87,5])"."""
    return f"{right}/{n} ({rate(binomial(right, n)).replace(' ', '% ')})"


def delta(e: dict | None, scale: float = 100.0, digits: int = 1) -> str:
    """"+1,2 [+0,3; +2,1]", bold when the interval does not contain zero."""
    if not e or e["value"] is None:
        return "–"
    v, lo, hi = (f"{scale * e[k]:+.{digits}f}".replace(".", ",") for k in ("value", "lo", "hi"))
    text = f"{v} [{lo}; {hi}]"
    return f"**{text}**" if e["lo"] > 0 or e["hi"] < 0 else text


def table(head: list[str], rows: list[list]) -> str:
    lines = [head, ["---"] * len(head), *rows]
    return "\n".join("| " + " | ".join(str(c) for c in r) + " |" for r in lines) + "\n"


def cell(text: str, limit: int = 90) -> str:
    text = " ".join(str(text).split()).replace("|", "\\|")
    return text if len(text) <= limit else text[: limit - 1] + "…"


def asr_name(tag: str) -> str:
    return "PhoWhisper-medium" if "phowhisper" in tag.lower() else f"Whisper {tag}"


# -- REPORT.md ------------------------------------------------------------------------------
class Writer:
    def __init__(self, report: dict) -> None:
        self.r, self.meta, self.main = report, report["meta"], report["meta"]["main"]
        self.small = self.meta["small"]
        self.asr, self.hard = self.meta["asr"], str(self.meta["snrs"][-1])
        self.large = [n for n, s in report["systems"].items() if s["group"] == "large"]
        self.others = [n for n in report["systems"] if n not in self.large] + self.large
        self.parts: list[str] = []
        voices, gender = self.meta["voices"], {"female": "nữ", "male": "nam"}
        self.names = {"all": "**Tất cả**"} | {v["region"]: f"Miền {v['region']}" for v in voices}
        self.names |= {
            v["name"]: f"{v['teacher']} ({gender[v['gender']]}, {v['region']})" for v in voices
        }

    def add(self, *text: str) -> None:
        self.parts += text

    def label(self, name: str) -> str:
        if name == self.main:
            return "ViVút"
        return (self.r["systems"].get(name) or self.r["sets"][name])["label"]

    def groups(self, by_group: dict) -> list[str]:
        return [g for g in self.names if g in by_group]

    def errors(self, tag: str, name: str, cond: str) -> dict | None:
        """Syllable errors over all voices."""
        return self.r["clarity"][tag].get(name, {}).get(cond, {}).get("ser", {}).get("all")

    def places(self) -> list[tuple[str, str]]:
        return [("clean", "yên tĩnh"), (self.hard, f"ồn {self.hard} dB")]

    def in_quiet_and_noise(self) -> list[str]:
        return [f"{asr_name(t)}, {place}" for t in self.asr for _, place in self.places()]

    def in_noise(self, name: str) -> list[str]:
        """Table cells: syllable errors in the hard noise, then what the judge heard in quiet."""
        heard = self.r.get("judge", {}).get(name, {}).get("accuracy", {}).get("all", {})
        return [*(rate(self.errors(t, name, self.hard)) for t in self.asr),
                rate(heard.get("coda")), rate(heard.get("tone"))]

    def in_noise_head(self) -> list[str]:
        return [*(f"{asr_name(t)}, ồn {self.hard} dB ↓" for t in self.asr),
                "Âm cuối đúng ↑", "Thanh đúng ↑"]

    def write(self) -> str:
        for part in (self.header, self.clarity, self.public_set, self.sounds, self.judge,
                     self.pairs, self.ladder, self.closeness, self.text, self.stress, self.pauses,
                     self.speed, self.builds, self.systems, self.large_models, self.published,
                     self.limits):
            part()
        return "\n".join(self.parts) + "\n"

    def short_answers(self) -> list[str]:
        """Clearer or not? A difference is called certain only when every recognizer finds it."""
        r = self.r

        def sign(diffs: list[dict]) -> int:
            return all(d["lo"] > 0 for d in diffs) - all(d["hi"] < 0 for d in diffs)

        lines = []
        for cond, place in self.places():
            gap = [r["vs_teacher"][t][self.main][cond]["ser"] for t in self.asr]
            answer = {1: "ViVút kém rõ hơn giọng mẫu", -1: "ViVút rõ hơn giọng mẫu",
                      0: "chưa chắc ViVút rõ hơn hay kém giọng mẫu"}[sign(gap)]
            points = " và ".join(f"{100 * d['value']:+.1f} điểm % ({asr_name(t)})".replace(".", ",")
                                 for t, d in zip(self.asr, gap))
            lines.append(f"- Khi {place}, {answer}: tiếng bị nghe sai chênh {points}.")
            small = [n for n in self.others if n not in self.large]
            for names, who in ((small, "hệ thống khác"), (self.large, "mô hình lớn cần GPU")):
                found: dict[int, list[str]] = {1: [], -1: [], 0: []}
                for n in names:
                    if n in r["sets"] and n != "turbo_gpu":  # that is the teacher again
                        key = sign([r["vs_main"][t][n][cond] for t in self.asr])
                        found[key].append(self.label(n).split(" (")[0])
                words = {1: "rõ hơn", -1: "kém rõ hơn", 0: "chưa phân biệt được với"}
                parts = [f"{words[k]} {', '.join(names)}" for k, names in found.items() if names]
                if parts:
                    lines.append(f"- Khi {place}, so với {who}, ViVút {'; '.join(parts)}.")
        note = ("Dấu + nghĩa là ViVút bị nghe sai nhiều hơn. “Chưa chắc” và “chưa phân biệt "
                "được” nghĩa là chênh lệch còn nằm trong sai số đo của ít nhất một máy nghe.")
        return [*lines, "", note]

    def missing(self) -> list[str]:
        r, main = self.r, self.main
        parts = {
            "máy nghe không biết từ vựng (mục 2)": main in r.get("judge", {}),
            "từng khâu của mô hình (mục 4)": "dur" in r["sets"],
            "cao độ và âm sắc (mục 5)": main in r["faithful"],
            "độ giống người nói (mục 5)": main in r["speaker"],
            "lần đọc thứ hai của giọng mẫu": "turbo_gpu" in r["sets"],
            "tốc độ (mục 7)": f"vivut-{main}" in r["speed"],
        }
        return [name for name, there in parts.items() if not there]

    def header(self) -> None:
        r, m, main = self.r, self.meta, self.main
        self.add(
            "# Đánh giá ViVút\n",
            f"Ngày {m['date']}. Mô hình `{m['ckpt'] or main}`, bản được đánh giá: `{main}`. "
            f"Bộ kiểm tra: {m['sentences']} câu mô hình chưa từng học, {m['clips']} bản đọc với "
            f"{len(m['voices'])} giọng.\n",
            "**Cách đọc các bảng.** Số trong ngoặc vuông là khoảng tin cậy 95%: đo lại bằng những "
            "câu khác thì kết quả nhiều khả năng vẫn nằm trong khoảng đó. ↓ là càng thấp càng tốt, "
            "↑ là càng cao càng tốt. *Giọng mẫu* là VieNeu v3 Turbo, giọng mà ViVút học theo, nên "
            "nó là mức trần.\n",
            "**Đây là điểm do máy chấm, không phải kết quả nghe thử với người thật.** Hãy tự nghe "
            "và chấm mù trong `index.html`.\n",
        )
        if self.missing():
            self.add(f"**Lần này chưa đo được:** {'; '.join(self.missing())}.\n")
        if r["length_gap_ms"].get("full", 0) > 5:
            self.add("**Cảnh báo: các tệp ONNX không được xuất từ checkpoint này**, vì hai bên đọc "
                     "cùng câu ra độ dài khác nhau. Mục 4 không nói về bản đang dùng.\n")
        self.add("## Tóm tắt\n", *self.short_answers(), "")
        columns = {main: "ViVút", self.small: "Bản nhỏ int8",
                   "world": "Giọng mẫu qua WORLD", "teacher": "Giọng mẫu (trần)"}
        columns = {n: name for n, name in columns.items() if n in r["sets"]}
        rows = [
            [f"Tiếng bị {asr_name(tag)} nghe sai, {place} (%) ↓",
             *(rate(self.errors(tag, n, cond)) for n in columns)]
            for cond, place in self.places() for tag in self.asr
        ]

        def row(name: str, values: dict, show) -> None:
            if main in values:
                rows.append([name, *(show(values[n]) if n in values else "–" for n in columns)])

        judge = r.get("judge", {})
        one = {k.removeprefix("vivut-"): s["threads"]["1"] for k, s in r["speed"].items()
               if k.startswith("vivut-")}
        row("Âm cuối đúng (%) ↑", judge, lambda x: rate(x["accuracy"]["all"]["coda"]))
        row("Thanh điệu đúng (%) ↑", judge, lambda x: rate(x["accuracy"]["all"]["tone"]))
        row("Giống người nói (0 đến 1) ↑", r["speaker"], lambda x: rate(x["own"]["all"], 1, 2))
        row("Câu khó bị lỗi ↓", r["stability"],
            lambda x: f"{sum(bool(case['problems']) for case in x)}/{len(x)}")
        row("Thời gian tạo 1 giây tiếng, CPU 1 luồng (ms) ↓", one,
            lambda x: num(1000 * x["rtf"], 0))
        row("Chờ tiếng đầu tiên, CPU 1 luồng (ms) ↓", one, lambda x: num(x["ttfa_ms"], 0))
        row("Kích thước mô hình (MB) ↓", r["builds"], lambda x: num(x["bytes"] / 1e6, 1))
        self.add(table(["Tiêu chí", *columns.values()], rows))
        if "world" in columns:
            self.add("*Qua WORLD* là chính giọng mẫu được tách ra cao độ, âm sắc, tiếng hơi rồi "
                     "ghép lại, không qua mô hình nào. ViVút tạo tiếng theo cách đó, nên đây là "
                     "mốc so sánh sát thực tế hơn; một mô hình tốt vẫn có thể vượt mốc này.\n")
        self.each_voice()
        first = {k: v for k, v in r["normalizer"]["first"].items() if k.startswith("heldout")}
        if first:
            f = first[max(first)]
            self.add("Đọc đúng số, ngày tháng, viết tắt trên câu mới viết (lần chạy đầu tiên): "
                     f"**{share(f['ok'], f['n'])}**; bộ chuẩn hóa gốc sea-g2p được "
                     f"{share(f['raw_ok'], f['n'])}.\n")

    def each_voice(self) -> None:
        """Every voice next to its own teacher: some teachers are much clearer than others."""
        judge = {n: x["accuracy"] for n, x in self.r.get("judge", {}).items()}
        short = {self.main: "ViVút", "world": "qua WORLD", "teacher": "giọng mẫu"}
        short = {n: name for n, name in short.items() if n in judge}
        if self.main not in short or "teacher" not in short:
            return
        voices = [v["name"] for v in self.meta["voices"]]
        ceiling = {v: judge["teacher"][v]["syllable"]["value"] for v in voices}
        low, high = min(voices, key=ceiling.get), max(voices, key=ceiling.get)
        head = [f"{what}, {name}" for what in ("Cả tiếng đúng (%) ↑", "Thanh đúng (%) ↑")
                for name in short.values()]
        self.add(
            "### Từng giọng so với chính giọng mẫu của nó\n",
            "Mỗi giọng có mức trần riêng: máy không biết từ vựng nghe đúng cả tiếng "
            f"{num(100 * ceiling[high])}% ở giọng mẫu {self.names[high]}, nhưng "
            f"{num(100 * ceiling[low])}% ở {self.names[low]}. Vì vậy hãy so từng hàng với chính "
            "nó, đừng so các giọng với nhau.\n",
            table(["Giọng", *head],
                  [[self.names[v], *(rate(judge[n][v][k]) for k in ("syllable", "tone")
                                     for n in short)] for v in voices]),
        )

    def clarity(self) -> None:
        main = self.main
        how = ("nghe tiếng Việt chép lại bản đọc; bản chép được đổi ra âm vị để so với câu gốc, "
               "nên viết khác mà đọc giống không bị tính là lỗi.")
        both = (" Máy nào cũng có điểm yếu riêng, nên báo cáo ghi cả hai chứ không chọn máy cho "
                "điểm đẹp hơn.")
        self.add(
            "## 1. Đọc có rõ không\n",
            f"Hai máy {how}{both}\n" if len(self.asr) > 1 else f"Một máy {how}\n",
            "- **Lỗi âm vị ↓**: phần trăm phụ âm, nguyên âm và thanh bị nghe sai.\n"
            "- **Lỗi âm tiết ↓**: phần trăm tiếng bị nghe sai (sai bất cứ phần nào).\n"
            "- **Lỗi thanh ↓**: trong các tiếng đã nghe đúng âm, phần trăm bị sai thanh.\n",
        )
        for tag in self.asr:
            c, t = (self.r["clarity"][tag][n]["clean"] for n in (main, "teacher"))
            self.add(f"### Theo vùng và giọng, yên tĩnh, {asr_name(tag)} (%)\n", table(
                ["Nhóm", "Số bản đọc", "Lỗi âm vị", "giọng mẫu", "Lỗi âm tiết", "giọng mẫu",
                 "Lỗi thanh", "giọng mẫu"],
                [[self.names[g], c["per"][g]["n"]]
                 + [rate(x[m].get(g)) for m in ("per", "ser", "ter") for x in (c, t)]
                 for g in self.groups(c["per"])],
            ))
        self.add(
            "### Trong tiếng ồn, lỗi âm tiết (%)\n",
            "Khi yên tĩnh, máy nghe được gần hết và còn đoán được chữ đọc mờ nhờ biết tiếng Việt. "
            "Trộn thêm tiếng ồn, giống nhau cho mọi hệ thống, sẽ lộ ra giọng nào thật sự rõ hơn "
            "(nhiễu hồng; ồn 5 dB là nhỏ hơn tiếng nói 5 dB, ồn 0 dB là to bằng tiếng nói). Chênh "
            "lệch **in đậm** là chắc chắn về mặt thống kê.\n",
        )
        rows = []
        for tag in self.asr:
            for cond in ("clean", *(str(s) for s in self.meta["snrs"])):
                rows.append([
                    asr_name(tag), "yên tĩnh" if cond == "clean" else f"ồn {cond} dB",
                    rate(self.errors(tag, main, cond)), rate(self.errors(tag, "teacher", cond)),
                    delta(self.r["vs_teacher"][tag][main][cond]["ser"]),
                ])
        self.add(table(["Máy nghe", "Điều kiện", "ViVút", "Giọng mẫu", "Chênh lệch"], rows))

    def public_set(self) -> None:
        z = self.r["zerobench"]
        sets = [n for n in (self.main, "teacher", *self.others) if any(n in x for x in z.values())]
        if self.main not in sets:
            return
        head = [f"{part}, {asr_name(t)}" for t in self.asr for part in ZEROBENCH.values()]
        self.add(
            "### Bộ câu công khai ZeroBench-TTS, lỗi âm tiết (%)\n",
            "Bộ câu này do nhóm khác soạn (giấy phép CC BY-NC, chỉ dùng để đánh giá). Mọi hệ thống "
            "đều nhận chữ đã viết thành lời.\n",
            table(["Hệ thống", *head], [
                [self.label(n),
                 *(rate(z[t].get(n, {}).get(k)) for t in self.asr for k in ZEROBENCH)]
                for n in sets
            ]),
        )

    def sounds(self) -> None:
        self.add(
            "## 2. Từng âm và từng thanh\n",
            "### Lỗi theo nhóm âm (%) ↓\n",
            "Một nhóm âm bị hỏng sẽ chìm mất trong con số trung bình, nên cần xem riêng.\n",
        )
        noise = f"Ồn {self.hard} dB"
        for tag in self.asr:
            c = self.r["classes"][tag]
            self.add(table(
                [asr_name(tag), "Số âm", "Yên tĩnh", "giọng mẫu", noise, "giọng mẫu"],
                [[name, int(c[self.main]["clean"][k]["total"]),
                  *(rate(c[n][cond][k]) for cond in ("clean", self.hard)
                    for n in (self.main, "teacher"))] for k, name in CLASS_NAMES.items()],
            ))

    def judge(self) -> None:
        judge = self.r.get("judge", {})
        if self.main not in judge:
            return
        a, b = judge[self.main], judge.get("teacher")
        self.add(
            "### Máy nghe không biết từ vựng (% đúng) ↑\n",
            "Whisper biết tiếng Việt nên có thể đoán chữ. Máy này không biết từ nào: với phụ âm và "
            "nguyên âm, nó chỉ được nghe khoảng 0,2 giây mỗi bên; với thanh, nó chỉ nghe cao độ mà "
            "không biết đang đọc âm gì. Nó được huấn luyện riêng, mô hình chưa từng thấy nó, "
            "nhưng nó đã góp phần loại những câu mẫu bị đọc sai trước khi huấn luyện. Nó "
            "cũng có lúc nghe nhầm giọng mẫu: hãy so với cột giọng mẫu, đừng so với 100. Những âm mà "
            "giọng của vùng đó vốn đọc như nhau không bị tính là lỗi: ở miền Nam là hỏi và ngã, n và "
            "ng, t và c ở cuối tiếng; ở miền Bắc là r và d.\n",
        )
        guess = self.r.get("guesses")
        if guess:
            onset, coda, tone = (num(100 * guess[k]) for k in ("onset", "coda", "tone"))
            self.add(f"Phần nó đoán mò: khi âm bị tiếng ồn che hẳn, nó vẫn “đúng” {onset}% phụ âm "
                     f"đầu và {coda}% âm cuối; khi cao độ bị làm phẳng, nó vẫn “đúng” {tone}% "
                     "thanh (chọn bừa được khoảng 20%).\n")
        both = [x for x in (a, b) if x]

        def line(g: str, keys: tuple) -> list[str]:
            return [rate(x["accuracy"][g][c]) for c in keys for x in both]

        def head(names: list[str]) -> list[str]:
            return [h for n in names for h in (n, "giọng mẫu")[: len(both)]]

        cols = ("onset", "nucleus", "coda", "tone")
        groups = self.groups(a["accuracy"])
        self.add(table(
            ["Nhóm", "Số tiếng", *head([ROLES[c].capitalize() for c in cols] + ["Cả tiếng"])],
            [[self.names[g], int(a["accuracy"][g]["tone"]["total"]),
              *line(g, (*cols, "syllable"))] for g in groups],
        ))
        self.add(
            "**Máy nghe chắc chắn đến đâu** (xác suất trung bình nó gán cho âm đúng, %). Số này lộ "
            "ra khác biệt nhỏ sớm hơn tỉ lệ đúng sai. Ở giọng miền Nam nó thấp hơn, vì máy chia xác "
            "suất cho những âm đọc như nhau.\n",
            table(["Nhóm", *head(["Âm cuối", "Thanh"])],
                  [[self.names[g], *line(g, ("p_coda", "p_tone"))] for g in groups]),
        )
        self.add(
            "**Hỏi và ngã** (%). Riêng bảng này không gộp hai thanh. Giọng miền Nam đọc chúng gần như "
            "nhau, nên số thấp ở miền Nam là đúng giọng, không phải lỗi.\n",
            table(["Nhóm", *head(["Hỏi, ngã đúng"])],
                  [[self.names[g], *line(g, ("hoi_nga",))] for g in groups]),
        )
        for g in dict.fromkeys(v["region"] for v in self.meta["voices"]):
            m = np.array(a["tones"][g])
            share = 100 * m / np.maximum(m.sum(1, keepdims=True), 1)
            self.add(
                f"**Nhầm thanh, miền {g}** (hàng: thanh phải đọc; cột: thanh máy nghe thấy, % của "
                "hàng)\n",
                table(["", *TONES, "số tiếng"], [
                    [TONES[i], *(f"**{num(v, 0)}**" if i == j else num(v, 0)
                                 for j, v in enumerate(row)), int(m[i].sum())]
                    for i, row in enumerate(share)
                ]),
            )

        def name(sound: str) -> str:
            return (TONE_NAMES | SPELLING).get(sound, sound.lstrip("-"))

        self.add("**Những nhầm lẫn nhiều nhất**, không kể những âm mà giọng của vùng đó đọc như "
                 "nhau.\n", table(
            ["Phần", "Phải đọc", "Nghe thành", "Số lần", "Trên tổng số"],
            [[ROLES[role], name(want), name(got), n, total]
             for role, want, got, n, total in a["confusions"]["all"]],
        ))

    def pairs(self) -> None:
        p, main = self.r["pairs"], self.main
        own, public = p["own"].get(self.asr[0], {}), p["tv48"].get(self.asr[0], {})
        if main not in own:
            return
        columns = [(asr_name(t), p["own"][t]) for t in self.asr]
        if main in p["judge"]:
            columns.append(("Máy không biết từ vựng", p["judge"]))
        self.add(
            "## 3. Nghe từng cặp từ\n",
            "Các từ chỉ khác nhau một thanh hoặc một âm, đặt trong câu không gợi ý được nghĩa. "
            "Bảng ghi phần trăm từ mà chỗ khác nhau đó được nghe đúng ↑. Máy nghe hay sửa từ lạ "
            "thành từ quen, nên cả giọng mẫu cũng không đạt 100. Ở giọng miền Nam, hỏi và ngã, "
            "n và ng, t và c ở cuối được tính là một.\n",
            table(
                ["Bộ của chúng tôi (97 từ, mỗi từ 3 câu)", "Số câu",
                 *(h for name, _ in columns for h in (name, "giọng mẫu"))],
                [[label, own[main][kind]["all"]["n"],
                  *(rate(x.get(n, {}).get(kind, {}).get("all")) for _, x in columns
                    for n in (main, "teacher"))] for kind, label in PAIR_NAMES.items()],
            ),
        )
        rows = []
        # Published scores are per voice, so the voices that read all the words get a row each.
        regions = {v["region"] for v in self.meta["voices"]}
        names = self.names | {"female": "giọng nữ", "male": "giọng nam"}
        for n in (main, "teacher", *self.others):
            found = public.get(n, {})
            voices = [g for g in found if g not in ("all", *regions) and found[g]["n"] >= 48]
            for g in ["all", *(voices if len(voices) > 1 else [])] if found else []:
                rows.append([self.label(n) if g == "all" else f"– {names.get(g, g)}", found[g]["n"],
                             *(rate(p["tv48"][t][n][g]) for t in self.asr)])
        self.add(
            "**48 từ công khai của tiny-voca-vi** (“Từ tiếp theo là …”), chấm đúng theo cách của "
            "tác giả: từ cuối mà máy nghe được có mang đúng dấu thanh không. Cột PhoWhisper-medium "
            "so được với số tác giả công bố ở mục 8. Bộ này nhỏ nên khoảng tin cậy rộng.\n",
            table(["Hệ thống", "Số câu", *(asr_name(t) for t in self.asr)], rows),
        )

    def ladder(self) -> None:
        r = self.r
        steps = ["teacher", "world", "voc", "dur_f0", "dur", "full", self.main, "stream"]
        steps = [n for n in dict.fromkeys(steps) if n in r["sets"]]
        if len(steps) < 3:
            return
        name = {n: r["sets"][n]["label"] for n in steps}
        if self.main != "full":
            name[self.main] = f"Bản ONNX `{self.main}`, cả câu"
        self.add(
            "## 4. Độ rõ mất ở khâu nào\n",
            "Cùng những câu đó, mỗi hàng thay thêm một phần của giọng mẫu bằng phần do mô hình tự "
            "làm. Hàng nào lỗi tăng nhiều so với hàng trên là khâu cần cải thiện trước. Bảng ghi "
            "lỗi âm tiết khi có ồn (%), rồi phần trăm âm cuối và thanh mà máy không biết từ vựng "
            "nghe đúng khi yên tĩnh. Hàng *qua WORLD* chưa dùng mô hình nào.\n",
            table(["Khâu", *self.in_noise_head()], [[name[n], *self.in_noise(n)] for n in steps]),
        )
        # The mean of the recognizers decides, so that neither is picked by its result.
        value = [[self.errors(t, n, self.hard)["value"] for n in steps] for t in self.asr]
        loss = np.diff(np.mean(value, axis=0))
        worst = int(np.argmax(loss))
        if loss[worst] > 0:
            self.add(f"Bước mất nhiều nhất khi có ồn: **{name[steps[worst + 1]]}** (thêm "
                     f"{num(100 * loss[worst])} điểm % so với hàng trên).\n")

    def closeness(self) -> None:
        r, main = self.r, self.main
        if main not in r["faithful"]:
            self.add("## 5. Giống giọng mẫu đến đâu\n",
                     "Chưa đo được trong lần này (xem nhật ký của bước `listen`).\n")
            return
        self.add(
            "## 5. Giống giọng mẫu đến đâu\n",
            "Đọc cùng một câu hai lần không bao giờ giống hệt nhau. Cột *giọng mẫu đọc lần hai* "
            "cho biết chính giọng mẫu lệch bao nhiêu khi đọc lại: đó là mức tốt nhất có thể đòi "
            "hỏi.\n",
            "- **Lệch cao độ ↓** (nửa cung) và **đi theo cao độ ↑** (tương quan, 1 là trùng khớp): "
            "đường lên xuống giọng, phần tạo ra thanh điệu.\n"
            "- **Độ rộng cao độ**: 1 là rộng bằng giọng mẫu; dưới 1 là giọng bị phẳng, các thanh "
            "sát vào nhau.\n"
            "- **Lệch phổ ↓** (MCD, dB): khác biệt về âm sắc.\n"
            "- **Độ dài**: 1 là dài bằng giọng mẫu.\n"
            "- **Giống người nói ↑** (WeSpeaker, từ 0 đến 1): cột cuối là mức giữa hai người khác "
            "nhau.\n",
        )
        a, b, s = r["faithful"][main], r["faithful"].get("turbo_gpu", {}), r["speaker"]
        names = {"f0_rmse": "Lệch cao độ (nửa cung) ↓", "f0_corr": "Đi theo cao độ ↑",
                 "f0_spread": "Độ rộng cao độ", "mcd": "Lệch phổ (dB) ↓", "length": "Độ dài"}
        rows = [[label, *(rate(x.get(m, {}).get("all"), 1, 2) for x in (a, b)), "–"]
                for m, label in names.items()]
        if main in s:
            again = s.get("turbo_gpu", {}).get("own", {}).get("all")
            rows.append(["Giống người nói ↑", rate(s[main]["own"]["all"], 1, 2),
                         rate(again, 1, 2), rate(s["teacher"]["other"]["all"], 1, 2)])
        self.add(table(["Tiêu chí", "ViVút", "Giọng mẫu đọc lần hai", "Người khác"], rows))
        self.add(table(
            ["Nhóm", *names.values(), "Giống người nói ↑"],
            [[self.names[g], *(rate(a[m][g], 1, 2) for m in names),
              rate(s[main]["own"][g], 1, 2) if main in s else "–"] for g in self.groups(a["mcd"])],
        ))
        mos = {n: rate(x["all"], 1, 2) for n, x in r["utmos"].items()}
        if main in mos:
            text = (f"UTMOS, điểm tự nhiên do máy đoán (1 đến 5) ↑: ViVút {mos[main]}, giọng "
                    f"mẫu {mos['teacher']}. Máy này không học tiếng Việt, nên đừng dựa vào nó.")
            wrong = self.errors(self.asr[0], "chotu_en", "clean")
            if "chotu_en" in mos and wrong:
                share = num(100 * wrong["value"], 0)
                text += (" Ví dụ: bản Chotu tiếng Anh đọc câu tiếng Việt vẫn được "
                         f"{mos['chotu_en']}, dù {asr_name(self.asr[0])} nghe sai {share}% số "
                         "tiếng.")
            self.add(text + "\n")

    def text(self) -> None:
        n = self.r["normalizer"]
        self.add(
            "## 6. Độ ổn định\n", "### Đọc số, ngày tháng, viết tắt\n",
            "Chỉ chấm phần chữ, chưa tính giọng. Các câu do AI soạn theo kiểu văn bản người ta hay "
            "dán vào trình đọc, đáp án được viết trước khi chạy. Quy tắc được sửa theo những câu "
            "đã thấy sai, nên cột *Hiện tại* luôn đẹp và không phải điểm công bằng. Điểm công bằng "
            "là **lần chạy đầu tiên** trên câu mới viết. Với ZeroBench, đáp án do tác giả bộ câu "
            "viết, chúng tôi chỉ thêm những cách đọc khác cũng đúng (ví dụ GDP đọc từng chữ "
            "cái).\n",
        )
        rows = []
        for name, (raw, ok, total) in n["now"].items():
            f = n["first"].get(name)
            day = f", {f['date']}" if f and f["date"] else ""
            rows.append([
                NORMALIZER_SETS.get(name, name), total,
                share(f["raw_ok"], f["n"]) if f else f"{raw}/{total}",
                f"**{share(f['ok'], f['n'])}**{day}" if f else "–", f"{ok}/{total}",
            ])
        self.add(table(["Bộ câu", "Số câu", "sea-g2p gốc", "Lần chạy đầu", "Hiện tại"], rows))
        blind = [k for k in n["now"] if k.startswith("heldout")]
        last = max(blind, default=None)
        if last and "before" in n["first"][last]:
            f = n["first"][last]
            self.add("Sau đợt trước, quy tắc được sửa theo từng loại lỗi. Rồi một tác giả AI khác, "
                     f"chưa từng thấy quy tắc hay các đợt trước, soạn {f['n']} câu mới. Trên các "
                     f"câu đó, bản trước khi sửa đúng {share(f['before'], f['n'])}, bản sau khi "
                     f"sửa đúng {share(f['ok'], f['n'])}.\n")
        if last and n["now"][last][1] > n["first"][last]["ok"]:
            own = [v for k, v in n["now"].items() if k != "zerobench"]
            right, total = (sum(v[i] for v in own) for i in (1, 2))
            self.add("Sau lần chạy đó, quy tắc lại được sửa thêm. Bản hiện tại đúng "
                     f"{right}/{total} câu đã biết, nhưng chưa có điểm công bằng mới.\n")
        c = n["corpus"]
        if c["n"]:
            example = f", ví dụ “{cell(c['examples'][0])}”" if c["examples"] else ""
            total = f"{c['n']:,}".replace(",", ".")
            self.add(f"So với lúc tạo dữ liệu huấn luyện, quy tắc hiện tại đọc khác {c['changed']} "
                     f"trong {total} câu{example}.\n")
        wrong = [[w["id"], cell(w["text"]), cell(w["read"]), cell(w["expected"]),
                  w["remark"] or "–"] for w in n["wrong"]]
        if wrong:
            self.add("Đọc khác đáp án:\n", table(
                ["Mã", "Câu", "Đang đọc", "Đáp án (một cách đọc đúng)", "Nhận xét"], wrong))

    def stress(self) -> None:
        r, main, limits = self.r, self.main, self.meta["limits"]
        if main not in r["stability"]:
            return
        ours = r["stability"][main]
        teacher = {x["id"]: x for x in r["stability"].get("teacher", [])}
        lo, hi = limits["length"]
        self.add(
            "### Câu khó\n",
            "Một câu bị tính là lỗi khi: chương trình báo lỗi, lỗi âm vị trên "
            f"{num(100 * limits['per'], 0)}% ({asr_name(self.asr[0])}), dài hơn {num(hi, 0)} lần "
            f"hoặc ngắn hơn {num(lo)} lần so với tốc độ đọc của giọng mẫu, có khoảng lặng trên "
            f"{num(limits['silence_s'])} giây giữa câu, có tiếng lách tách hoặc vỡ tiếng. Máy nghe "
            "hay nhầm câu một tiếng và câu líu lưỡi, nên cột giọng mẫu cho biết câu nào khó với "
            "chính máy chấm.\n",
        )

        def failed(xs: list[dict]) -> int:
            return sum(bool(x["problems"]) for x in xs)

        def pers(xs) -> list[float]:
            return [100 * x["per"] for x in xs if "per" in x]

        rows = []
        for category in dict.fromkeys(x["category"] for x in ours):
            mine = [x for x in ours if x["category"] == category]
            ref = [teacher[x["id"]] for x in mine if x["id"] in teacher]
            kinds = Counter(p for x in mine for p in x["problems"])
            rows.append([category, len(mine), failed(mine), failed(ref) if ref else "–",
                         ", ".join(f"{PROBLEMS[k]} {v}" for k, v in kinds.most_common()) or "–",
                         *(num(np.mean(pers(x)), 0) if pers(x) else "–" for x in (mine, ref))])
        self.add(table(["Loại câu", "Số câu", "Bị lỗi ↓", "giọng mẫu", "Lỗi gì",
                        "Lỗi âm vị TB (%) ↓", "giọng mẫu"], rows))

        def three(xs) -> str:
            p = pers(xs)
            return " / ".join(num(q, 0) for q in np.percentile(p, [50, 95, 100])) if p else "–"

        def level(name: str) -> str:
            db = r["test_audio"][name]["level_db"]
            return f"{num(np.std(db))} ({num(np.percentile(db, 95) - np.percentile(db, 5))})"

        both = (main, "teacher")
        repeat = [x["repeat"] for x in ours if x.get("repeat") is not None]
        self.add(table(["Phép đo", "ViVút", "Giọng mẫu"], [
            ["Lỗi âm vị câu khó: trung vị / 95% số câu dưới / tệ nhất (%) ↓", three(ours),
             three(teacher.values())],
            ["Đọc lại cùng câu cho kết quả y hệt ↑",
             f"{sum(x == 0 for x in repeat)}/{len(repeat)}", "–"],
            ["Câu kiểm tra thường có lỗi tín hiệu ↓", *(
                f"{r['test_audio'][n]['bad']}/{r['test_audio'][n]['n']}" for n in both)],
            ["Âm lượng giữa các câu: độ lệch chuẩn (khoảng 5–95%), dB ↓", *map(level, both)],
        ]))
        if "stream" in r["length_gap_ms"]:
            change = "; ".join(f"{asr_name(t)} {delta(r['vs_main'][t]['stream'][self.hard])}"
                               for t in self.asr)
            bad = r["test_audio"]["stream"]
            self.add("Phát từng đoạn nhỏ (để có tiếng ngay) so với đọc cả câu một lần: độ dài lệch "
                     f"trung bình {num(r['length_gap_ms']['stream'], 0)} ms; câu có lỗi tín hiệu "
                     f"{bad['bad']}/{bad['n']}; lỗi âm tiết khi có ồn thay đổi (điểm %): "
                     f"{change}.\n")
        worst = sorted((x for x in ours if x["problems"]), key=lambda x: -x.get("per", 9))[:12]
        if worst:
            self.add("Những câu lỗi nặng nhất:\n", table(["Mã", "Câu", "Máy nghe được", "Lỗi"], [
                [x["id"], cell(x["text"], 70), cell(x.get("error") or x.get("heard", ""), 70),
                 ", ".join(PROBLEMS[p] for p in x["problems"])] for x in worst
            ]))

    def pauses(self) -> None:
        r, main = self.r, self.main
        a, b, gap = r["commas"][main], r["commas"]["teacher"], r["commas_vs_teacher"]
        every = [r["pauses"][n] for n in (main, "teacher")]
        self.add(
            "### Ngắt hơi ở dấu phẩy\n",
            "Phần trăm dấu phẩy có khoảng lặng thật (từ 0,15 giây) ↑, và tổng số chỗ ngắt trong "
            "một câu, kể cả những chỗ không có dấu phẩy. Mỗi giọng mẫu có thói quen riêng, nên hãy "
            "so từng giọng.\n",
            table(["Nhóm", "Số dấu phẩy", "Phẩy có ngắt (%) ↑", "giọng mẫu", "Chỗ ngắt mỗi câu",
                   "giọng mẫu"],
                  [[self.names[g], int(a[g]["total"]), rate(a[g]), rate(b.get(g)),
                    *(rate(x.get(g), 1, 2) for x in every)] for g in self.groups(a)]),
        )
        if gap["value"] is not None and gap["lo"] > 0:
            self.add(f"ViVút ngắt ở dấu phẩy đều hơn giọng mẫu ({delta(gap)} điểm %). Nhiều khả "
                     "năng là vì khi học, những dấu phẩy mà giọng mẫu đọc lướt qua đã được bỏ khỏi "
                     "câu, nên mô hình học rằng có dấu phẩy là phải ngắt.\n")
        elif gap["value"] is not None and gap["hi"] < 0:
            self.add(f"ViVút bỏ qua dấu phẩy nhiều hơn giọng mẫu ({delta(gap)} điểm %): cần xem "
                     "lại phần dự đoán độ dài.\n")

    def speed(self) -> None:
        ours = {k.removeprefix("vivut-"): v for k, v in self.r["speed"].items()
                if k.startswith("vivut-")}
        if not ours:
            self.add("## 7. Tốc độ trên CPU của máy này\n",
                     "Chưa đo: cần chạy `training.vi.benchmark_systems --speed` khi máy rảnh.\n")
            return
        rows = [
            [f"`{name}`" + (" (bản chính)" if name == self.main else ""),
             num(s["model_bytes"] / 1e6, 2), n, f"{num(t['rtf'], 3)} / {num(t['rtf_p95'], 3)}",
             f"{num(t['ttfa_ms'], 0)} / {num(t['ttfa_p95_ms'], 0)}", num(t["load_s"]),
             num(t["peak_mb"], 0)]
            for name, s in ours.items() for n, t in s["threads"].items()
        ]
        self.add(
            "## 7. Tốc độ trên CPU của máy này\n",
            "- **RTF ↓**: thời gian tính chia cho thời lượng tiếng, khi đọc cả câu. 0,02 là nhanh "
            "gấp 50 lần nói.\n"
            "- **Chờ tiếng đầu ↓**: từ lúc đưa chữ vào đến khi có tiếng, khi phát từng đoạn.\n"
            "- Mỗi ô ghi trung vị / mức mà 95% số lần đo không vượt quá.\n",
            table(["Bản ONNX", "Tệp (MB)", "Số luồng", "RTF", "Chờ tiếng đầu (ms)", "Nạp (giây)",
                   "Bộ nhớ đỉnh (MB)"], rows),
        )
        self.busy_note(ours)

    def builds(self) -> None:
        r, main = self.r, self.main
        if len(r["builds"]) < 2:
            return
        self.add(
            "### Bản nhỏ hơn mất bao nhiêu\n",
            "Lỗi âm tiết khi có ồn (%), rồi phần trăm âm cuối và thanh mà máy không biết từ vựng "
            "nghe đúng khi yên tĩnh. *Mất* là lỗi tăng thêm so với bản chính, trên cùng câu (điểm "
            "%); in đậm là chắc chắn về mặt thống kê.\n",
            table(
                ["Bản ONNX", "Tệp (MB)", *self.in_noise_head(),
                 *(f"Mất, {asr_name(t)} ↓" for t in self.asr), "Độ dài lệch (ms)"],
                [[f"`{n}`" + (" (bản chính)" if n == main else ""), num(b["bytes"] / 1e6, 2),
                  *self.in_noise(n),
                  *("–" if n == main else delta(r["vs_main"][t][n][self.hard]) for t in self.asr),
                  "–" if n == main else num(b["length_ms"], 0)] for n, b in r["builds"].items()],
            ),
        )

    def busy_note(self, speeds: dict) -> None:
        busy = max(t["cpu_busy"] for s in speeds.values() for t in s["threads"].values())
        if busy > BUSY:
            self.add(f"**Lưu ý:** lúc đo, CPU đang bận tới {num(100 * busy, 0)}% vì việc khác, nên "
                     "các số này chậm hơn thực tế và chỉ để tham khảo. Cần đo lại khi máy rảnh.\n")

    def compare(self, names: list[str]) -> None:
        """Errors of these systems next to ours, and the differences on the same sentences."""
        r, main, both = self.r, self.main, ("clean", self.hard)
        judge = r.get("judge", {})
        empty = "–¹" if main in judge else "–"
        self.add(
            "**Độ rõ: lỗi âm tiết (%) ↓**\n",
            table(
                ["Hệ thống", "Số bản đọc", *self.in_quiet_and_noise(),
                 "Cả tiếng đúng, máy không biết từ vựng (%) ↑", "Dấu phẩy có ngắt (%) ↑"],
                [[f"**{self.label(n)}**" if n == main else self.label(n), r["sets"][n]["n"],
                  *(rate(self.errors(t, n, c)) for t in self.asr for c in both),
                  rate(judge[n]["accuracy"]["all"]["syllable"]) if n in judge else empty,
                  rate(r["commas"][n]["all"])] for n in (main, *names)],
            ),
        )
        if main in judge and not set(names) <= set(judge):
            self.add("¹ Máy không biết từ vựng được huấn luyện bằng đúng bốn giọng mẫu của "
                     "ViVút, nên nó sẽ thiên vị ViVút. Vì vậy nó không chấm các hệ thống "
                     "khác giọng, kể cả hệ thống nhái lại bốn giọng đó.\n")
        self.add(
            *(f"- {self.label(n)}: {r['systems'][n]['note']}." for n in names
              if r["systems"][n]["note"]),
            "",
            "**Lỗi của hệ thống khác trừ lỗi của ViVút, trên cùng câu (điểm %).** Số dương: "
            "ViVút rõ hơn. In đậm: chắc chắn về mặt thống kê.\n",
            table(["Hệ thống", *self.in_quiet_and_noise()],
                  [[self.label(n), *(delta(r["vs_main"][t][n][c]) for t in self.asr for c in both)]
                   for n in names]),
        )

    def unfinished(self, names: list[str]) -> None:
        """Say so when a system has not read everything (yet)."""
        parts = []
        for n in names:
            test, words = (self.r["readings"][n][k] for k in ("test", "tv48"))
            if test[0] < test[1] or words[0] < words[1]:
                parts.append(f"{self.label(n)} (mới có {test[0]}/{test[1]} câu và "
                             f"{words[0]}/{words[1]} từ của bộ 48 từ)")
        if parts:
            self.add(f"**Chưa đủ bản đọc:** {'; '.join(parts)}. Các bảng chỉ tính bản đã có.\n")

    def systems(self) -> None:
        r, main = self.r, self.main
        names = [n for n in self.others if n not in self.large]
        there = [n for n in names if n in r["sets"]]
        self.add("## 8. So với các hệ thống tiếng Việt khác\n")
        if there:
            self.add("Cùng câu, tất cả đều nhận chữ đã viết thành lời (không có chữ số), nên bảng "
                     "so giọng đọc chứ không so khả năng đọc số. Hệ thống có nhiều giọng dùng "
                     "giọng cùng vùng và giới tính; hệ thống ít giọng hơn thì dùng giọng nó có.\n")
            self.compare(there)
        self.unfinished([n for n in names if n != "turbo_gpu"])  # the header names that one
        if r["absent"]:
            self.add(f"Chưa có bản đọc để so của: {', '.join(r['absent'])}. Cần chạy lại bước "
                     "`systems` (Piper cần thêm `--piper-python`).\n")
        ours = {f"vivut-{main}": "**ViVút**", f"vivut-{self.small}": "ViVút int8"}
        speeds = {k: r["speed"][k] for k in (*ours, *names) if k in r["speed"]}
        if speeds:
            rows = []
            for k, s in speeds.items():
                about, t = r["systems"].get(k), s["threads"]
                last = t[max(t, key=int)]
                rows.append([
                    about["label"] if about else ours[k],
                    *(num(t[n]["rtf"], 3) if n in t else "–" for n in ("1", "4")),
                    num(last["ttfa_ms"], 0), num(s["model_bytes"] / 1e6, 1), num(last["load_s"]),
                    num(last["peak_mb"], 0), (about["license"] or "–") if about else "Apache-2.0",
                ])
            self.add("**Tốc độ, kích thước, giấy phép**\n", table(
                ["Hệ thống", "RTF 1 luồng ↓", "RTF 4 luồng ↓", "Chờ tiếng đầu, 4 luồng (ms) ↓",
                 "Tệp (MB) ↓", "Nạp (giây) ↓", "Bộ nhớ (MB) ↓", "Giấy phép"], rows))
            slow = [self.label(n) for n in there if n not in r["speed"]]
            if slow:
                self.add(f"Chưa đo tốc độ trên máy này: {', '.join(slow)}.\n")
            self.busy_note(speeds)

    def large_models(self) -> None:
        """A reference from above, not a competitor of the same size."""
        about = {n: self.r["systems"][n] for n in self.large}
        if not about:
            return
        facts = list(dict.fromkeys(k for s in about.values() for k in s["facts"]))
        self.add(
            "### Mô hình lớn cần GPU: mốc tham khảo phía trên\n",
            "Những mô hình này không cùng hạng với ViVút: chúng cần GPU và lớn hơn rất nhiều. "
            "Chúng cho biết độ rõ có thể tới đâu khi không bị giới hạn về kích thước và tốc độ.\n",
            table(["Mô hình", *facts, "Giấy phép"],
                  [[s["label"], *(s["facts"].get(k, "–") for k in facts), s["license"] or "–"]
                   for s in about.values()]),
        )
        there = [n for n in about if n in self.r["sets"]]
        if there:
            self.compare(there)
        self.unfinished(list(about))

    def published(self) -> None:
        self.add(
            "**Số do tác giả các hệ thống tự công bố, không phải chúng tôi đo.** Câu kiểm tra, máy "
            "nghe và cách tính đều khác, nên **không so trực tiếp được** với các bảng trên. Riêng "
            "phần 48 từ thì cùng câu và cùng cách chấm.\n",
            table(["Hệ thống", "Tham số", "Số tác giả công bố", "Đo bằng gì", "Giấy phép"],
                  PUBLISHED),
        )

    def limits(self) -> None:
        self.add(
            "## 9. Giới hạn của các phép đo\n",
            "- Máy nghe không phải người nghe. Nó có thể đoán đúng chữ đọc chưa rõ, và nghe sai "
            "câu đọc tốt.\n"
            "- Các bản đọc của giọng mẫu đã được lọc bằng chính hai máy nghe này: bản nào cả hai "
            "cùng nghe sai thì phải đọc lại hoặc bị bỏ. Vì vậy điểm của giọng mẫu đẹp hơn thật. "
            "Hàng *VieNeu v3 Turbo (GPU)* ở mục 8 là lần đọc thứ hai, không qua lọc.\n"
            "- Máy nghe không biết từ vựng học từ giọng mẫu, nên chỉ dùng để so ViVút với giọng "
            "mẫu, không dùng để so với hệ thống khác.\n"
            "- Dấu phẩy có ngắt hơi được đếm theo cả câu: một chỗ ngắt sai chỗ vẫn có thể được "
            "tính thay cho dấu phẩy bị bỏ qua.\n"
            "- Tốc độ chỉ đúng với máy này, và máy phải rảnh khi đo.\n"
            "- Độ tự nhiên và cảm xúc chưa được đo đáng tin cậy: chỉ có thể nghe và chấm trong "
            "`index.html`.\n",
        )


# -- index.html -----------------------------------------------------------------------------
def _flac(wav: np.ndarray, sr: int) -> str:
    import soundfile as sf

    buffer = io.BytesIO()
    sf.write(buffer, wav, sr, format="FLAC", subtype="PCM_16")
    return "data:audio/flac;base64," + base64.b64encode(buffer.getvalue()).decode()


def _same_level(row: dict) -> tuple[np.ndarray, int]:
    """The clip at its own sample rate and at one speech level: a louder one seems clearer."""
    import soundfile as sf

    from training.vi.evaluate import load_audio

    x, sr = (load_audio(row), FS) if "pcm" in row else sf.read(row["path"], dtype="float32")
    x = x * 10 ** ((-23 - speech_db(load_audio(row))) / 20)
    return x * min(1.0, 0.97 / max(np.abs(x).max(), 1e-6)), sr


def pick_sentences(sets: dict[str, list[dict]], voices: list[str]) -> list[tuple[str, str]]:
    """(sentence, voice) pairs, the same number for each voice, spread over the test set.

    Most other systems read a sentence with one voice only, so the pairs are taken from them.
    """
    read = {n: [(r["sid"], r["voice"]) for r in rows] for n, rows in sets.items()}
    sids = list(dict.fromkeys(s for s, _ in read["teacher"]))
    turns = [(s, voices[i % len(voices)]) for i, s in enumerate(sids)]
    for pairs in read.values():
        if len(dict(pairs)) == len(pairs) and {v for _, v in pairs} == set(voices):
            turns = pairs
            break
    each, picked = -(-LISTEN_SENTENCES // len(voices)), []
    for voice in voices:
        mine = [p for p in turns if p[1] == voice and p in read["teacher"]]
        picked += [mine[int(k)] for k in np.linspace(0, len(mine) - 1, min(each, len(mine)))]
    return picked


def page_data(report: dict, sets: dict[str, list[dict]]) -> dict:
    meta, main = report["meta"], report["meta"]["main"]
    # The teacher stands for "turbo_gpu" too: it is the same system.
    others = sorted(report["systems"], key=lambda n: report["systems"][n]["group"] == "large")
    order = [main, "teacher", meta["small"], *(n for n in others if n != "turbo_gpu")]
    order = [n for n in order if n in sets]
    voices = {v["name"]: v for v in meta["voices"]}

    def reading(name: str, sid: str, voice: str) -> dict | None:
        """The same voice if the system has it, else the same gender, else what there is."""
        def distance(r: dict) -> tuple:
            return r["voice"] != voice, r.get("gender") != voices[voice]["gender"]

        return min((r for r in sets[name] if r["sid"] == sid), key=distance, default=None)

    # The page cannot ask for votes on a system that read none of its sentences.
    picked = pick_sentences(sets, list(voices))
    order = [n for n in order if any(reading(n, sid, voice) for sid, voice in picked)]
    names = {n: "ViVút" if n == main else report["sets"][n]["label"] for n in order}
    sentences = []
    for sid, voice in picked:
        rows = {n: reading(n, sid, voice) for n in order}
        sentences.append({
            "id": sid, "text": rows["teacher"]["text"],
            "voice": f"{voices[voice]['teacher']}, miền {voices[voice]['region']}",
            "clips": {n: _flac(*_same_level(r)) for n, r in rows.items() if r},
        })
    key = hashlib.blake2b(json.dumps(sentences).encode(), digest_size=6).hexdigest()
    return {"key": key, "main": main, "names": names, "sentences": sentences,
            "date": meta["date"]}


def as_html(markdown: str) -> str:
    """The report for the page. It stays plain text without markdown-it-py (part of rich)."""
    try:
        from markdown_it import MarkdownIt
    except ImportError:
        return f"<pre>{html.escape(markdown)}</pre>"
    page = MarkdownIt("commonmark", {"html": False}).enable("table").render(markdown)
    page = re.sub(r"\[[+-]?[\d,]+(–|; )[+-]?[\d,]+\]", r'<span class="interval">\g<0></span>', page)
    page = page.replace("<table>", '<div class="scroll"><table>')
    return page.replace("</table>", "</table></div>")


def write_report(report: dict, sets: dict[str, list[dict]], out: Path) -> None:
    text = Writer(report).write()
    (out / "REPORT.md").write_text(text, encoding="utf-8", newline="\n")
    # The page has a title of its own.
    page = page_data(report, sets) | {"report": as_html(text.split("\n", 1)[1])}
    data = json.dumps(page, ensure_ascii=False).replace("</", "<\\/")
    template = Path(__file__).with_name("listen.html").read_text(encoding="utf-8")
    page = template.replace("/*DATA*/null", data)
    (out / "index.html").write_text(page, encoding="utf-8", newline="\n")
