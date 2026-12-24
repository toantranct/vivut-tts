"""MOODS.md (Vietnamese) and the blind listening page of ``training.vi.evaluate_moods``."""
from __future__ import annotations

import json
import zlib
from collections import Counter
from pathlib import Path

from training.vi.eval_report import (
    TONE_NAMES,
    _flac,
    _same_level,
    asr_name,
    num,
    table,
)
from training.vi.eval_report import delta as _delta
from training.vi.eval_report import rate as _rate
from training.vi.mood_metrics import FEATURES, MOODS, NEUTRAL

SHORT = (16, 12)  # about 5 minutes: sentences to name, pairs
SOURCES = {"teacher": "Giọng mẫu", "ours": "ViVút"}
WORDS_FAIR = 0.9  # share of clips with words that were read in every mood
# How much more is heard wrong (points) when calm readings are changed by a machine in a known way:
# 40 test clips of the teacher (10 sentences, 4 voices), 24 December 2026. By judge.pt as they are,
# by judge.pt at their usual pitch (see calm_pitch), and by Zipformer.
CONTROL = {
    "Thanh đúng; cao hơn 4 nửa cung, lên xuống rộng gấp 1,4":
        ((16.6, 12.9, 20.8), (5.7, 2.5, 7.9), (-0.2, -0.5, 0.0)),
    "Thanh đúng; thấp hơn 2 nửa cung, lên xuống còn 0,7":
        ((9.0, 4.1, 14.0), (2.8, -0.9, 6.4), (-0.2, -0.6, 0.4)),
    "Thanh bị ép phẳng: lên xuống còn 0,35":
        ((25.3, 22.8, 28.1), (21.5, 15.7, 26.7), (0.0, -0.4, 0.4)),
    "25% số thanh bị đổi thành thanh khác":
        ((17.2, 14.4, 20.5), (16.0, 12.7, 19.0), (4.0, 2.4, 5.6)),
    "25% số thanh bị đổi; cao hơn 4 nửa cung, rộng gấp 1,4":
        ((29.6, 25.7, 34.1), (20.9, 17.0, 24.5), (3.2, 1.6, 5.0)),
    "25% số thanh bị đổi; thấp hơn 2 nửa cung, còn 0,7":
        ((22.1, 17.3, 26.6), (17.0, 14.6, 19.8), (3.7, 1.8, 5.9)),
}
DOUBT = 6  # points: right tones alone gave that much more at the usual pitch


def label(mood: str) -> str:
    name = MOODS[mood]
    return name[0].upper() + name[1:]


def ear(tag: str) -> str:
    return "Zipformer" if "zipformer" in tag.lower() else asr_name(tag)


def rate(e: dict | None, scale: float = 100.0, digits: int = 1) -> str:
    """Like ``eval_report.rate``, but one or two sentences get no interval."""
    if e and e["value"] is not None and e.get("sentences", 9) < 3:
        return f"{num(scale * e['value'], digits)} (ít câu)"
    return _rate(e, scale, digits)


def delta(e: dict | None, scale: float = 100.0, digits: int = 1) -> str:
    if e and e["value"] is not None and e.get("sentences", 9) < 3:
        return f"{scale * e['value']:+.{digits}f} (ít câu)".replace(".", ",")
    return _delta(e, scale, digits)


def increases(more: dict[str, dict], doubt: float) -> str:
    """The moods with more errors than neutral speech. ``more``: shares of 1; ``doubt``: points
    that the measure itself may add."""
    clear = [k for k, e in more.items() if 100 * e["lo"] > doubt]
    unsure = [k for k, e in more.items() if e["lo"] > 0 and k not in clear]
    named = [", ".join(f"“{MOODS[k]}” {delta(more[k])}" for k in at) for at in (clear, unsure)]
    said = [f"tăng rõ ở {named[0]}"] if clear else []
    said += [f"{named[1]} có thể chỉ là sai số của phép đo (mục 4)"] if unsure else []
    return "; ".join(said) or "chưa thấy cảm xúc nào làm tăng chắc chắn"


# -- MOODS.md -------------------------------------------------------------------------------
class Writer:
    def __init__(self, report: dict) -> None:
        self.r, self.meta = report, report["meta"]
        self.sources = list(self.meta["clips"])
        self.voices = {v["name"]: v["teacher"] for v in self.meta["voices"]}
        self.parts: list[str] = []

    def add(self, *text: str) -> None:
        self.parts += text

    def write(self) -> str:
        for part in (self.header, self.profile, self.telling, self.identity, self.clarity,
                     self.variety, self.limits):
            part()
        return "\n".join(self.parts) + "\n"

    def moods(self, by_group: dict) -> list[str]:
        return [m for m in MOODS if m in by_group]

    def header(self) -> None:
        r, m = self.r, self.meta
        self.add(
            "# Giọng đọc có cảm xúc: nghe ra không, còn là người đó không, còn rõ không\n",
            f"Ngày {m['date']}. " + " ".join(
                f"{SOURCES[s]}: {m['sentences'][s]} câu khác nhau, " + ", ".join(
                    f"{MOODS[k]} {n}" for k, n in m["clips"][s].items() if n) + "."
                for s in self.sources) + "\n",
            "**Tất cả đều do máy đo.** Máy chỉ biết âm thanh khác nhau thế nào, không biết người "
            "nghe cảm thấy gì. Muốn biết điều đó, hãy làm bài nghe trong `listen/index.html`.\n",
            "Số trong ngoặc vuông là khoảng tin cậy 95%. **In đậm** là khác biệt chắc chắn về mặt "
            "thống kê.\n",
            "## Tóm tắt\n",
        )
        for s in self.sources:
            t, i, c = r["telling"][s], r["identity"][s], r["clarity"][s]
            if "new_voice" in t:
                e = t["new_voice"]
                self.add(f"- {SOURCES[s]}: một chương trình nhỏ, chưa từng nghe giọng đó và câu "
                         f"đó, gọi đúng tên cảm xúc {rate(e['right'])}% (chọn bừa được "
                         f"{num(100 * e['chance'], 0)}%).")
            felt = [k for k in self.moods(i) if k != NEUTRAL]
            if felt and NEUTRAL in i:
                low = min(felt, key=lambda k: i[k]["own"]["value"])
                source = ""
                if "source" in i:
                    source = (", giọng bình thường của chính nguồn đó "
                              f"{num(i['source']['own']['value'], 2)}")
                self.add(f"- {SOURCES[s]}, độ giống chính người đó (1 là giống hệt): hai câu bình "
                         f"thường {num(i[NEUTRAL]['own']['value'], 2)}; cảm xúc lệch nhiều nhất, "
                         f"“{MOODS[low]}”, {num(i[low]['own']['value'], 2)}{source}; hai người "
                         f"khác nhau {num(i[NEUTRAL]['others']['value'], 2)}.")
            for key, what, doubt in ((f"{m['asr'][0]}/ser", "tiếng bị nghe sai", 0),
                                     ("calm/tone", "thanh bị nghe sai", DOUBT)):
                more = {k: c[k][key]["more"] for k in self.moods(c)
                        if c[k].get(key, {}).get("more", {}).get("n", 0) >= 3}
                if not more:
                    continue
                self.add(f"- {SOURCES[s]}, {what} thêm so với đọc bình thường cùng câu (điểm %): "
                         f"{increases(more, doubt)}.")
        self.add("")

    def profile(self) -> None:
        self.add("## 1. Mỗi cảm xúc khác giọng bình thường ở đâu\n",
                 "Mỗi ô là chênh lệch so với cùng giọng đó đọc bình thường đúng câu đó, nên thanh "
                 "điệu của chữ không ảnh hưởng. *Tiếng hơi* dương là nhiều hơi hơn; *độ sáng* "
                 "dương là giọng sáng, căng hơn. *Độ to* chỉ có nghĩa khi các bản đọc chưa bị "
                 "chỉnh về cùng một mức.\n")
        head = [f"{name} ({unit})" for name, unit in FEATURES.values()]
        for s in self.sources:
            p = self.r["profile"][s]
            if not p:
                self.add(f"{SOURCES[s]}: không có câu nào được đọc cả hai cách.\n")
                continue
            rows = [[f"**{label(k)}**", p[k]["pitch"]["n"],
                     *(delta(p[k][f], 1) for f in FEATURES)] for k in self.moods(p)]
            self.add(f"### {SOURCES[s]}\n", table(["Cảm xúc", "Số câu", *head], rows))
            rows = [[self.voices.get(v, v), MOODS[k], p[f"{v}/{k}"]["pitch"]["n"],
                     *(delta(p[f"{v}/{k}"][f], 1) for f in FEATURES)]
                    for k in self.moods(p) for v in self.voices if f"{v}/{k}" in p]
            if len(self.voices) > 1:
                self.add(table(["Giọng", "Cảm xúc", "Số câu", *head], rows))

    def telling(self) -> None:
        self.add("## 2. Có phân biệt được các cảm xúc không\n",
                 "Một chương trình nhỏ học từ số đo ở mục 1 của giọng mẫu (trừ độ to), rồi đoán "
                 "cảm xúc của những câu nó chưa gặp. *Giọng chưa nghe*: giọng đó nó cũng chưa từng "
                 "gặp. ViVút được "
                 "chấm bằng đúng chương trình học từ giọng mẫu. **Đoán đúng chỉ có nghĩa là âm "
                 "thanh khác nhau một cách nhất quán, không có nghĩa là người nghe cảm được.**\n")
        rows = []
        for s in self.sources:
            t = self.r["telling"][s]
            for k, what in (("new_voice", "giọng chưa nghe"), ("known_voice", "giọng đã nghe")):
                if k in t:
                    e = t[k]
                    rows.append([SOURCES[s], what, rate(e["right"]), num(100 * e["chance"], 0),
                                 e["right"]["n"], ", ".join(MOODS[m] for m in e["moods"])])
        if rows:
            self.add(table(["", "Thử với", "Đoán đúng (%) ↑", "Chọn bừa (%)", "Số bản đọc",
                            "Các cảm xúc"], rows))
        for s in self.sources:
            t = self.r["telling"][s]
            best = t.get("new_voice") or t.get("known_voice")
            if not best:
                self.add(f"{SOURCES[s]}: chưa đủ bản đọc để học và thử (mỗi cảm xúc cần ít nhất 5 "
                         "câu khác nhau).\n")
                continue
            lines = [[label(m), *(f"**{n}**" if k == m else n for k in best["moods"]
                                  for n in [line.get(k, 0)])]
                     for m, line in best["confusion"].items()]
            self.add(f"{SOURCES[s]} (hàng: cảm xúc phải đọc; cột: máy đoán, số bản đọc)\n",
                     table(["", *(MOODS[k] for k in best["moods"])], lines))
            if self.meta["balanced"][s] < WORDS_FAIR:
                self.add(f"**Lưu ý:** chỉ {num(100 * self.meta['balanced'][s], 0)}% bản đọc có câu "
                         "được đọc bằng mọi cảm xúc. Phần còn lại có câu riêng cho từng cảm xúc, "
                         "nên máy có thể đã nhận ra câu chứ không phải cảm xúc.\n")

    def identity(self) -> None:
        self.add("## 3. Có còn là cùng một người không\n",
                 "Độ giống người nói (WeSpeaker, 1 là giống hệt), so với trung bình giọng bình "
                 "thường của giọng mẫu ở những câu khác. Hàng *bình thường* cho biết hai câu bình "
                 "thường của cùng một người giống nhau đến đâu: đó là mức tốt nhất có thể đòi hỏi. "
                 "*Đúng người*: giọng gần nhất trong các giọng chính là giọng đó.\n")
        for s in self.sources:
            i = self.r["identity"][s]
            if not i:
                self.add(f"{SOURCES[s]}: cần giọng bình thường của ít nhất hai người.\n")
                continue
            names = {k: label(k) for k in self.moods(i)}
            if "source" in i:  # after the neutral clips of the official voices
                names = {NEUTRAL: names.pop(NEUTRAL),
                         "source": "Bình thường, cùng nguồn với cảm xúc", **names}
            self.add(table(
                [SOURCES[s], "Giống chính mình ↑", "Giống người khác", "Đúng người (%) ↑",
                 *(self.voices.values() if len(self.voices) > 1 else ())],
                [[name, rate(i[k]["own"], 1, 2), rate(i[k]["others"], 1, 2),
                  rate(i[k]["right"], 100, 0),
                  *((rate(i[f"{v}/{k}"]["own"], 1, 2) if f"{v}/{k}" in i else "–"
                     for v in self.voices) if len(self.voices) > 1 else ())]
                 for k, name in names.items()]))

    def clarity(self) -> None:
        self.add("## 4. Có còn rõ không\n",
                 "Phần trăm bị nghe sai ↓, và *thêm* bao nhiêu điểm % so với cùng giọng đọc bình "
                 "thường đúng những câu đó. Hai loại máy nghe: máy chép lời (biết tiếng Việt, có "
                 "thể đoán chữ) và máy không biết từ vựng (`judge.pt`, không tính lỗi ở những âm "
                 "mà giọng vùng đó vốn đọc giống nhau). Máy sau chỉ học từ giọng bình thường, nên "
                 "ở giọng có cảm xúc nó có thể nghe kém hơn người.\n")
        names = {**{f"{a}/ser": f"Tiếng, {ear(a)}" for a in self.meta["asr"]},
                 "judge/syllable": "Cả tiếng, máy không biết từ vựng", "judge/tone": "Thanh",
                 "calm/tone": "Thanh, đưa về cao độ bình thường",
                 "judge/coda": "Âm cuối", "judge/nucleus": "Nguyên âm", "judge/onset": "Phụ âm đầu"}
        for s in self.sources:
            c = self.r["clarity"][s]
            keys = [k for k in names if any(k in c[m] for m in self.moods(c))]
            self.add(f"### {SOURCES[s]}\n", table(
                ["Cảm xúc", *(h for k in keys for h in (names[k], "thêm"))],
                [[label(m), *(cell for k in keys for cell in (
                    rate(c[m].get(k, {}).get("rate")), delta(c[m].get(k, {}).get("more"))))]
                 for m in self.moods(c)]))
            tones = [t for t in TONE_NAMES if any(f"tone/{t}" in c[m] for m in self.moods(c))]
            if tones:
                self.add(f"**Từng thanh, {SOURCES[s]}** (% bị nghe thành thanh khác). Cảm xúc làm "
                         "đổi cao độ, mà cao độ cũng tạo ra thanh, nên cần xem riêng.\n", table(
                    ["Cảm xúc", *(TONE_NAMES[t] for t in tones)],
                    [[label(m), *(rate(c[m].get(f"tone/{t}", {}).get("rate")) for t in tones)]
                     for m in self.moods(c)]))

        if any("calm/tone" in c for s in self.sources for c in self.r["clarity"][s].values()):
            self.add("**Đọc hai cột Thanh thế nào.** Máy không biết từ vựng chỉ quen cao độ bình "
                     "thường của bốn giọng: giọng chỉ cao lên hay lên xuống rộng hơn là nó đã nghe "
                     "sai nhiều hơn, dù thanh vẫn đúng. Vì vậy ở cột thứ hai, trước khi chấm, mỗi "
                     "câu được đưa về độ cao của bản đọc bình thường cùng câu, và nếu lên xuống "
                     "rộng hơn thì được thu lại cho bằng. Giọng đều đều hơn thì giữ nguyên, vì "
                     "thanh bị ép phẳng thì khó nghe thật. Bản bình thường cũng qua công cụ đó, "
                     "nên số ở cột này cao hơn. **Hãy dùng cột thứ hai.**\n\n"
                     "Phép thử với 40 câu bình thường được máy sửa theo cách đã biết trước, và mức "
                     "nghe sai thêm (điểm %):\n", table(
                ["Đã sửa gì", "Thanh", "Thanh, đưa về cao độ bình thường", "Tiếng, Zipformer"],
                [[what, *(_delta(dict(zip(("value", "lo", "hi"), v)), 1) for v in heard)]
                 for what, heard in CONTROL.items()]),
                f"Vậy ở cột thứ hai, mức tăng dưới khoảng {DOUBT} điểm có thể chỉ là sai số của "
                "phép đo. Máy chép lời đoán chữ theo cả câu nên bỏ qua phần lớn thanh sai: nó "
                "nghe đúng chữ không có nghĩa là thanh còn đúng.\n")

    def variety(self) -> None:
        self.add("## 5. Đọc lại cùng một câu thì khác nhau bao nhiêu\n",
                 "Người thật không đọc hai lần giống hệt nhau. Số 0 là lần nào cũng y như nhau.\n")
        rows = [[SOURCES[s], label(m), v["n"], rate(v["pitch"], 1, 2), rate(v["length"], 100, 1),
                 rate(v["timbre"], 1, 2)]
                for s in self.sources for m, v in self.r["variety"][s].items()]
        self.add(table(["", "Cảm xúc", "Số cặp", "Cao độ (nửa cung)", "Độ dài (%)",
                        "Âm sắc (dB)"], rows)
                 if rows else "Chưa có câu nào được đọc từ hai lần trở lên.\n")

    def limits(self) -> None:
        self.add(
            "## 6. Giới hạn\n",
            "- Không có người nghe nào trong các bảng trên.\n"
            "- Máy đoán cảm xúc chỉ biết vài số đo trung bình của cả câu. Nó bỏ qua chỗ nhấn, "
            "tiếng cười, tiếng thở và nghĩa của câu.\n"
            "- Khi cảm xúc làm đổi cách đọc rất mạnh, máy đo cao độ và máy nghe đều dễ sai hơn.\n"
            "- UTMOS và emotion2vec không được dùng ở đây. Theo tài liệu, thứ hạng của UTMOS chỉ "
            "tương quan khoảng 0,22 với người nghe trên mười ngôn ngữ, có tiếng Việt; emotion2vec "
            "chỉ nhận ra 12% câu ngạc nhiên do máy đọc mà người nghe thấy rõ "
            "(`runs/vi/notes/EMOTION_RESEARCH.md`; chúng tôi chưa tự kiểm chứng).\n"
            "- `zipformer` có giấy phép CC BY-NC-ND, chỉ dùng để thử nghiệm.\n",
        )


def write_report(report: dict, out: Path) -> None:
    (out / "MOODS.md").write_text(Writer(report).write(), encoding="utf-8", newline="\n")


# -- the listening page ---------------------------------------------------------------------
def _spread(rows: list[dict], n: int, used: Counter, order) -> list[dict]:
    """``n`` rows, every (mood, voice) equally often. ``order``: sort key, the best rows first;
    among equally good ones the sentences that were used least."""
    cells: dict[tuple, list[dict]] = {}
    for r in sorted(rows, key=lambda r: (order(r), zlib.crc32(r["id"].encode()))):
        cells.setdefault((r["mood"], r["voice"]), []).append(r)
    voices = sorted({v for _, v in cells})
    # Neighbours differ in mood and voice, so a short test has some of everything.
    turns = sorted(cells, key=lambda c: (
        (voices.index(c[1]) + list(MOODS).index(c[0])) % len(voices), list(MOODS).index(c[0])))
    out = []
    while len(out) < n and any(cells.values()):
        for c in turns:
            if cells[c] and len(out) < n:
                r = min(cells[c], key=lambda r: (order(r), used[r["sid"]]))
                cells[c].remove(r)
                used[r["sid"]] += 1
                out.append(r)
    return out


def moods_read(rows: list[dict]) -> dict[tuple, set]:
    """{(voice, sentence): moods it was read in}."""
    out: dict[tuple, set] = {}
    for r in rows:
        out.setdefault((r["voice"], r["sid"]), set()).add(r["mood"])
    return out


def pick_moods(rows: list[dict], n: int) -> list[dict]:
    """Clips whose mood is to be named, first sentences that were read in every mood: there the
    words give nothing away. A second take only when there is nothing else."""
    read = moods_read(rows)
    return _spread(rows, n, Counter(), lambda r: (-len(read[r["voice"], r["sid"]]), r["take"]))


def pick_pairs(rows: list[dict], other: list[dict] | None, n: int) -> list[tuple[dict, dict]]:
    """(clip, the clip it competes with): the same mood and words from another version, or the
    neutral reading of the same words, first where the words were written for the mood."""
    def key(r: dict, mood: str) -> tuple:
        return r["voice"], mood, r["sid"]

    read = Counter((r["voice"], r["sid"]) for r in rows if r["take"] == 0)
    rival = {key(r, r["mood"]): r for r in reversed(other or rows)}
    want = [r for r in rows if r["take"] == 0 and (other or r["mood"] != NEUTRAL)
            and key(r, r["mood"] if other else NEUTRAL) in rival]
    picked = _spread(want, n, Counter(), lambda r: read[r["voice"], r["sid"]])
    return [(r, rival[key(r, r["mood"] if other else NEUTRAL)]) for r in picked]


def write_page(rows: list[dict], other: list[dict] | None, args) -> None:
    import soundfile as sf

    voices = {v["name"]: v["teacher"] for v in json.loads(
        (Path(__file__).parents[2] / "data/vi/voices.json").read_text(encoding="utf-8"))}
    picks, pairs = pick_moods(rows, args.picks), pick_pairs(rows, other, args.pairs)
    if not picks and not pairs:
        raise SystemExit(f"{args.clips}: no clips to listen to")

    def clip(r: dict) -> str:
        return _flac(*_same_level(r))

    names = ["có cảm xúc", "bình thường"]
    if other:
        names = [args.clips.name, args.against.name]
        names = names if names[0] != names[1] else [f"{n} {i}" for i, n in enumerate(names, 1)]
    data = {
        "title": args.title, "source": args.clips.name, "names": names,
        "moods": [[m, label(m)] for m in MOODS if any(r["mood"] == m for r in rows)],
        "picks": [{"id": r["id"], "mood": r["mood"], "voice": voices.get(r["voice"], r["voice"]),
                   "text": r["text"], "clip": clip(r)} for r in picks],
        "pairs": [{"id": a["id"], "mood": a["mood"], "voice": voices.get(a["voice"], a["voice"]),
                   "text": a["text"], "clips": [clip(a), clip(b)]} for a, b in pairs],
    }
    data["key"] = f"{zlib.crc32(json.dumps(data).encode()):08x}"
    read = moods_read(rows)
    neutral_words = [len(read[r["voice"], r["sid"]]) == len(data["moods"]) for r in picks]
    data["fair"] = sum(neutral_words) >= WORDS_FAIR * len(picks)

    def version(n_picks: int, n_pairs: int) -> dict:
        """Size and length: every clip once or a little more, and a moment to choose."""
        one, two = picks[:n_picks], pairs[:n_pairs]
        clips = [*one, *(c for p in two for c in p)]
        seconds = 1.2 * sum(sf.info(str(r["path"])).duration for r in clips)
        seconds += 4 * len(one) + 5 * len(two)
        return {"size": [len(one), len(two)], "minutes": max(1, round(seconds / 60))}

    n_moods = len({r["mood"] for r in picks}) or 1
    data["short"] = version(max(1, round(SHORT[0] / n_moods)) * n_moods, SHORT[1])
    data["full"] = version(len(picks), len(pairs))
    template = Path(__file__).with_name("moods.html").read_text(encoding="utf-8")
    text = json.dumps(data, ensure_ascii=False).replace("</", "<\\/")
    args.out.mkdir(parents=True, exist_ok=True)
    (args.out / "index.html").write_text(
        template.replace("/*DATA*/null", text), encoding="utf-8", newline="\n")
    size = (args.out / "index.html").stat().st_size / 1e6
    for name in ("short", "full"):
        (a, b), minutes = data[name]["size"], data[name]["minutes"]
        print(f"{name}: {a} sentences to name, {b} pairs, about {minutes} minutes")
    print(f"{args.out / 'index.html'}, {size:.1f} MB")
    if not data["fair"]:
        print("Note: not every sentence was read in every mood, so the words can give the mood "
              "away. The page says so.")
