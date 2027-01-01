---
title: Đọc tiếng Việt và tiếng Anh với ViVút Pro
short: ViVút Pro
description: ViVút Pro đọc tiếng Việt và tiếng Anh trong cùng một văn bản. Cách chọn phiên bản, cách dùng với Python, JavaScript, dòng lệnh và máy chủ, tham số, kết quả đo, giới hạn.
---
# Đọc tiếng Việt và tiếng Anh với ViVút Pro

Gói `vivut` có hai phiên bản. **Bản nhẹ** nằm sẵn trong gói và là mặc định. **ViVút Pro** là model lớn hơn, được tải về khi dùng lần đầu. ViVút Pro đọc tiếng Việt và tiếng Anh trong cùng một văn bản, và tự quyết định cách đọc từng câu, nên giọng lên xuống, nhanh chậm và ngắt nghỉ giống người nói hơn.

Để thử với văn bản của bạn, chọn ViVút Pro ở dòng "Phiên bản" trong [phần nghe thử](/#demo).

## Chọn phiên bản {#choose}

| | Bản nhẹ | ViVút Pro |
|---|---|---|
| Phù hợp với | Văn bản chỉ có tiếng Việt, máy yếu, trang web cần tải nhanh | Văn bản có tiếng Anh, nội dung được nghe lâu |
| Ngôn ngữ | Tiếng Việt, từ tiếng Anh đọc gần đúng | Tiếng Việt, tiếng Anh và câu có cả hai |
| Giọng | Mai Anh, Đức Trí, Kim Thanh, Adam | Bảo Trang, Tiến Đạt, Kim Oanh, Gia Huy |
| Đọc lại cùng một văn bản | Luôn giống nhau | Mỗi lần một khác, giống nhau khi có cùng `seed` |
| Model của gói Python | {{n.python.size}} MB, có sẵn trong gói | {{n.pro.python_mb}} MB, tải một lần |
| Tải về trong trình duyệt | {{web_mb}} MB, gồm cả mã | Thêm khoảng {{pro_mb}} MB, tải một lần |
| Thời gian tạo một giây âm thanh | {{n.pro.work.light:1}} ms | {{n.pro.work.pro:1}} ms |
| Tiếng cười, khoảng nghỉ, phụ đề, streaming, máy chủ | Có | Có |
| Cảm xúc | Thử nghiệm | Thử nghiệm |

Thời gian tạo âm thanh được đo trên một luồng CPU {{n.pro.work.cpu}}, khi các chương trình khác dùng gần một nửa bộ xử lý.

**Với văn bản chỉ có tiếng Việt, bản nhẹ vẫn rõ hơn và chỉ cần khoảng một nửa thời gian xử lý**, xem [Kết quả đo](#measurements).

ViVút Pro có từ phiên bản 1.1.0 của gói Python và gói npm.

## Giọng đọc {#voices}

ViVút Pro có bốn giọng riêng. Bấm vào một câu để nghe. Lần bấm đầu tiên tải ViVút Pro, khoảng {{pro_mb}} MB.

| Giá trị `voice` | Giọng | Nghe thử |
|---|---|---|
| `bao-trang` | Bảo Trang, nữ, miền Bắc | [Họp lúc 3h, see you there!](say:bao-trang,,pro) |
| `tien-dat` | Tiến Đạt, nam, miền Bắc | [Họp lúc 3h, see you there!](say:tien-dat,,pro) |
| `kim-oanh` | Kim Oanh, nữ, miền Nam | [Họp lúc 3h, see you there!](say:kim-oanh,,pro) |
| `gia-huy` | Gia Huy, nam, miền Nam | [Họp lúc 3h, see you there!](say:gia-huy,,pro) |

Giọng mặc định là `bao-trang`. Hai phiên bản không dùng chung giọng: `mai-anh` chỉ có ở bản nhẹ, `bao-trang` chỉ có ở ViVút Pro.

## Python {#python}

{{example:pro.py}}

Ở lần đầu tiên, gói tải {{n.pro.python_mb}} MB từ Hugging Face, kiểm tra từng tệp bằng SHA-256 rồi giữ lại trên máy. Từ lần sau không cần mạng. Văn bản không được gửi đi đâu.

| Hệ điều hành | Nơi giữ model |
|---|---|
| Windows | `%LOCALAPPDATA%\vivut` |
| macOS | `~/Library/Caches/vivut` |
| Linux | `~/.cache/vivut` |

Biến môi trường `VIVUT_CACHE` chọn thư mục khác. `HF_ENDPOINT` chọn máy chủ thay cho `huggingface.co`.

`speak`, `stream`, `astream`, `live`, thẻ trong văn bản và phụ đề dùng như với bản nhẹ. Khi đọc [stream của LLM](/docs/streaming/), âm thanh bắt đầu khi đã có {{n.pro.live.least}} đến {{n.pro.live.most}} từ.

ViVút Pro cần ONNX Runtime 1.20 trở lên.

### Máy không có mạng, container {#offline}

Trên máy có mạng, tải model vào một thư mục:

```sh
vivut download pro --to vivut-pro
```

Chép thư mục này sang máy không có mạng rồi truyền đường dẫn qua `model`:

```python
tts = ViVut(model="vivut-pro")
```

Dòng lệnh dùng `--model vivut-pro`, máy chủ còn nhận biến môi trường `VIVUT_MODEL`. Với container, chạy `vivut download pro` khi build và đặt `VIVUT_CACHE` thành một thư mục mà chương trình đọc được.

## JavaScript {#javascript}

{{example:pro.js}}

- Gói npm chỉ chứa mã của ViVút Pro. Model nặng {{n.pro.javascript_mb}} MB, được tải từ Hugging Face khi gọi `ViVut.load({ edition: "pro" })` lần đầu, được kiểm tra rồi giữ trong bộ nhớ đệm của trình duyệt. Trong Node.js, Deno và Bun, model được giữ trong thư mục như với Python.
- Âm thanh cho các thẻ như `[cười]` nặng {{n.pro.sounds_mb}} MB mỗi giọng và chỉ được tải khi văn bản có thẻ.
- ViVút Pro không chạy trong Cloudflare Workers.

### Content-Security-Policy, tự phục vụ tệp {#hosting}

Nếu trang có [Content-Security-Policy](/docs/#csp), thêm địa chỉ của Hugging Face vào `connect-src`:

```http
connect-src 'self' https://huggingface.co https://*.hf.co
```

Để tải model từ máy chủ của bạn, chép thư mục `node_modules/vivut/src` vào trang web, đặt các tệp `.bin` trong [thư mục `js` trên Hugging Face]({{pro}}/tree/main/js) vào thư mục `pro` của bản sao, và truyền đường dẫn của bản sao qua `baseUrl`. Tệp nào không có ở đó được tải từ Hugging Face.

### Khi không có WebAssembly SIMD {#simd}

ViVút Pro không chạy bằng JavaScript thuần. Khi trình duyệt không có WebAssembly SIMD, `load` báo lỗi trước khi tải model, với `code` là `NO_SIMD`. Bản nhẹ vẫn chạy được:

{{example:pro_fallback.js}}

## Dòng lệnh {#command-line}

```sh
vivut "Hẹn 3h, see you!" --edition pro              # phát ra loa
vivut "Hẹn 3h, see you!" --edition pro -o hen.wav   # ghi ra tệp
vivut voices --edition pro                          # danh sách giọng
vivut download pro                                  # tải model trước khi dùng
```

`--voice`, `--seed`, `--pace`, `--liveliness` và `--strength` có cùng ý nghĩa với các [tham số](#options). Lệnh của gói npm cũng đọc được bằng ViVút Pro, nhưng không có `download`:

```sh
npx vivut "Hẹn 3h, see you!" --edition pro
```

## Máy chủ {#server}

```sh
vivut serve --edition pro
```

Biến môi trường `VIVUT_EDITION=pro` có cùng tác dụng. `POST /v1/audio/speech` và WebSocket nhận thêm `seed`, `pace` và `liveliness`. Với thư viện OpenAI, truyền các tham số này qua `extra_body`:

{{tabs:curl=pro.sh|Python=pro_openai.py}}

Khi không có `seed`, mỗi yêu cầu nhận một cách đọc mới. Nếu hệ thống của bạn lưu lại âm thanh theo văn bản, gửi kèm `seed`.

Tên giọng của OpenAI và Google được đổi sang giọng cùng giới tính của ViVút Pro, xem [Chuyển từ OpenAI](/docs/openai/#same).

## Tham số {#options}

{{tabs:Python=pro_options.py|JavaScript=pro_options.js}}

| Tham số | Giá trị | Mô tả |
|---|---|---|
| `seed` | số nguyên từ 0 | Cùng văn bản, tham số và `seed` thì đọc y như nhau. Không có `seed` thì mỗi lần đọc một khác |
| `pace` | -3 đến 3 | Giọng tự đọc nhanh hay chậm. Mỗi bậc thay đổi khoảng {{n.pro.pace.step}}% thời gian: 3 ngắn hơn {{n.pro.pace.end}}%, -3 dài hơn {{n.pro.pace.end}}%. Mặc định 0 |
| `liveliness` | -3 đến 3 | Giọng lên xuống nhiều hay ít. Ở -3, biên độ cao độ giảm {{n.pro.liveliness.less}}%, ở 3 tăng {{n.pro.liveliness.more}}%. Mặc định 0 |
| `strength` | 0 đến 1,5 | Mức độ của cảm xúc, dùng cùng `mood`. Mặc định 1 |
| `phrasing` | 0 đến 1 | Tỷ lệ giữ lại các khoảng nghỉ ở vị trí không có dấu câu. Mặc định 1 |
| `breaths` | `True`, `False` | Hít thở giữa hai câu, {{n.pro.breaths.least}} đến {{n.pro.breaths.most}} lần mỗi phút tuỳ giọng. Mặc định `False`. Chỉ có trong Python |

`speed` kéo giãn âm thanh theo đúng tỷ lệ. Dùng `pace` khi muốn giọng tự đọc nhanh hoặc chậm hơn. Các tham số khác và thẻ trong văn bản giống bản nhẹ, xem [Tham chiếu API](/docs/reference/#options).

### Mỗi lần đọc một khác {#seed}

ViVút Pro chọn ngẫu nhiên một trong những cách mà người nói có thể đọc, nên hai lần đọc cùng một văn bản không giống nhau.

`seed` cho cùng một cách đọc trên cùng một máy với cùng phiên bản của các gói. Phiên bản ONNX Runtime khác, loại bộ xử lý khác hoặc gói JavaScript có thể cho cách đọc khác. Văn bản đưa vào từng phần cũng được đọc khác với văn bản đưa vào một lần. Để giữ một cách đọc, giữ tệp âm thanh.

## Kết quả đo {#measurements}

Các phép đo dưới đây được thực hiện ngày {{pro_date}}. ZeroTTS 0.1.5 là model đã tạo dữ liệu huấn luyện cho ViVút Pro.

### Bài nghe thử {#listening}

**Chỉ có một người nghe, là thành viên của dự án**, và số cặp câu còn ít. Trừ các câu có cảm xúc, những phiên bản ViVút Pro trong bài nghe này cũ hơn model được phát hành; khi so hai bản với nhau, {{n.pro.listening.published.equal}}/{{n.pro.listening.published.of}} cặp nghe như nhau. Vì vậy, kết quả chỉ để tham khảo, chưa phải bằng chứng. Người nghe so sánh từng cặp mà không biết tên hệ thống:

| Văn bản | So với | Chọn ViVút Pro | Ngang nhau | Chọn hệ thống kia |
|---|---|---|---|---|
| Câu có cả hai thứ tiếng | Bản nhẹ | {{n.pro.listening.mixed.light.pro}} | {{n.pro.listening.mixed.light.equal}} | {{n.pro.listening.mixed.light.other}} |
| Câu có cả hai thứ tiếng | ZeroTTS | {{n.pro.listening.mixed.teacher.pro}} | {{n.pro.listening.mixed.teacher.equal}} | {{n.pro.listening.mixed.teacher.other}} |
| Câu tiếng Việt | Bản nhẹ | {{n.pro.listening.vietnamese.light.pro}} | {{n.pro.listening.vietnamese.light.equal}} | {{n.pro.listening.vietnamese.light.other}} |
| Câu tiếng Việt | ZeroTTS | {{n.pro.listening.vietnamese.teacher.pro}} | {{n.pro.listening.vietnamese.teacher.equal}} | {{n.pro.listening.vietnamese.teacher.other}} |
| Đoạn văn | Bản nhẹ | {{n.pro.listening.paragraphs.light.pro}} | {{n.pro.listening.paragraphs.light.equal}} | {{n.pro.listening.paragraphs.light.other}} |
| Đoạn văn | ZeroTTS | {{n.pro.listening.paragraphs.teacher.pro}} | {{n.pro.listening.paragraphs.teacher.equal}} | {{n.pro.listening.paragraphs.teacher.other}} |
| Câu có cảm xúc | Bản nhẹ, cùng cảm xúc | {{n.pro.listening.moods.light.pro}} | {{n.pro.listening.moods.light.equal}} | {{n.pro.listening.moods.light.other}} |

### Độ rõ {#clarity}

Whisper large-v3 chép lại {{n.pro.mixed.sentences}} câu có cả tiếng Việt và tiếng Anh. Bảng ghi tỷ lệ từ bị nghe sai, càng thấp càng rõ:

| Phiên bản | Từ tiếng Việt | Từ tiếng Anh |
|---|---|---|
| **ViVút Pro** | {{n.pro.mixed.vietnamese.pro:1}}% | {{n.pro.mixed.english.pro:1}}% |
| Bản nhẹ | {{n.pro.mixed.vietnamese.light:1}}% | {{n.pro.mixed.english.light:1}}% |
| ZeroTTS 0.1.5 | {{n.pro.mixed.vietnamese.teacher:1}}% | {{n.pro.mixed.english.teacher:1}}% |

VietASR nghe {{n.pro.vietnamese.sentences}} câu tiếng Việt đọc bằng bốn giọng. Một lượt đọc bị tính là hỏng khi thiếu từ, quá dài hoặc quá ngắn:

| Phiên bản | Âm tiết bị nghe sót | Lượt đọc hỏng trên {{n.pro.odd.of}} |
|---|---|---|
| **ViVút Pro** | {{n.pro.vietnamese.pro:2}}% | {{n.pro.odd.pro:1}} |
| Bản nhẹ | {{n.pro.vietnamese.light:2}}% | {{n.pro.odd.light:1}} |
| ZeroTTS 0.1.5 | {{n.pro.vietnamese.teacher:2}}% | {{n.pro.odd.teacher:1}} |

- Các câu này không có trong dữ liệu huấn luyện của ViVút Pro và bản nhẹ. ViVút Pro ở đây là model được phát hành.
- Whisper và VietASR cũng được dùng để lọc dữ liệu huấn luyện, nên kết quả có thể thiên về phía ViVút Pro.
- **Với văn bản chỉ có tiếng Việt, bản nhẹ là bản rõ hơn.**

So sánh giữa bản nhẹ và các hệ thống khác nằm ở trang [Kết quả đo](/docs/measurements/).

## Giới hạn {#limits}

- Cách đọc là ngẫu nhiên. Trong một nghìn lượt đọc có một đến hai lượt nghe không ổn; đổi `seed` để có cách đọc khác. Với thông báo được phát nhiều lần, nghe trước rồi giữ tệp âm thanh.
- Từ tiếng Anh viết giống từ tiếng Việt có thể bị đọc nhầm ngôn ngữ ở chỗ câu chuyển tiếng, ví dụ từ "diet" trong câu "He said he was on a diet, thế mà…".
- Chỉ đọc tiếng Việt và tiếng Anh. Không hát, không sao chép giọng nói của người khác.
- Cảm xúc là tính năng [thử nghiệm](/docs/voices/#moods) ở cả hai phiên bản. Khi có cảm xúc, ViVút Pro nghe tự nhiên hơn bản nhẹ, nhưng chỉ nghe giọng thì chưa nhận ra đó là cảm xúc nào: với lời trung tính, người nghe gọi đúng {{n.pro.named.neutral}}/{{n.pro.named.of}} câu. Nên dùng cảm xúc cho câu có lời phù hợp.
- Từ tiếng Anh ngắn nghe giống từ tiếng Việt chỉ hiểu được nhờ các từ xung quanh. "team" nghe như "tim": trong {{n.pro.team.of}} lượt đọc, Whisper nghe đúng {{n.pro.team.pro}}, với bản nhẹ là {{n.pro.team.light}}.

## Nguồn gốc {#origin}

ViVút Pro dùng giấy phép Apache 2.0, cho phép sử dụng thương mại, xem [Giấy phép và ghi công](/docs/licence/). Model có trên [Hugging Face]({{pro}}).

- Bốn giọng được học từ tiếng đọc của [ZeroTTS](https://github.com/zeroweight-ai/ZeroTTS) 0.1.5 của ZeroWeight AI, giấy phép MIT, tạo bằng bốn giọng có sẵn là `baotrang`, `tiendat`, `kimoanh` và `giahuy`. Ngày 6/11/2026, nhóm phát triển ZeroTTS xác nhận các giọng này được dùng cho mục đích thương mại và không phải giọng của người thật. Dữ liệu huấn luyện của ZeroTTS không được công bố. ViVút Pro chỉ học từ tiếng nói do model tạo ra.
- Phần tạo âm thanh bắt đầu từ model của bản nhẹ, nên những gì trang [Giấy phép](/docs/licence/) ghi về Chotu-TTS và VieNeu-TTS cũng áp dụng cho ViVút Pro.
- Tiếng cười, tiếng thở dài, tiếng hít thở và tiếng hắng giọng được tạo bằng VieNeu-TTS v3 Turbo theo chất giọng của bốn giọng trên, một số được tạo bằng chính ZeroTTS.
- Câu huấn luyện gồm các câu của bản nhẹ, thêm {{n.pro.sentences.new}} câu và {{n.pro.sentences.paragraphs}} đoạn văn được viết riêng cho dự án.

Cách hoạt động và các phép đo khác được mô tả bằng tiếng Anh trong [docs/pro.md]({{repository}}/blob/main/docs/pro.md).
