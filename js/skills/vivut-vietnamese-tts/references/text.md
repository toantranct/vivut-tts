# Text for ViVút

## Tags

| Tag | What it does |
|---|---|
| `[nghỉ 2s]`, `[nghỉ 300ms]` | silence for exactly this time, 10 seconds at most |
| `[nghỉ]` | a pause of medium length |
| `[cười]`, `[cười nhẹ]`, `[cười to]` | a laugh, softly, loudly |
| `[thở dài]` | a sigh |
| `[hắng giọng]` | clearing the throat |
| `[hít thở]` | a breath |

They are sounds that VieNeu-TTS made with the same voice. Use few of them, where a person would really laugh or sigh.

## How things are read

Numbers, money, dates, times, phone numbers, units, addresses, abbreviations and chat spelling are written out before they are read:

| Written | Read |
|---|---|
| `Căn hộ 68m2 giá 3,45 tỷ` | căn hộ sáu mươi tám mét vuông giá ba phẩy bốn lăm tỷ |
| `Hẹn 7h30 T2 ngày 25/12 tại Q.1` | hẹn bảy giờ ba mươi phút thứ hai ngày hai mươi lăm tháng mười hai tại quận một |
| `Xe chạy 100km/h` | xe chạy một trăm ki lô mét trên giờ |

Look at the reading with `vivut normalize`, `normalize()` or the tool `normalize_text`. Only the writer can know some things: whether `15/3` is a date, a fraction or a house number, or what an abbreviation means in this company. Write those out in words.

Markdown marks, links, code blocks and emoji are not read when the text comes as a stream, through the standard input or through the MCP server. In a plain string they should not be there.

## Text that sounds good

- Short sentences with one thought each. A comma is a short pause, a full stop a longer one, an empty line longer still.
- No tables, headings or bullet points. Say "có ba việc" and then name them.
- For a voice assistant, ask the LLM for it in the system prompt:

```text
Câu trả lời của bạn sẽ được đọc thành tiếng. Viết câu ngắn, như khi nói chuyện, câu đầu tiên thật ngắn.
Không dùng bảng, gạch đầu dòng, tiêu đề hay emoji.
```
