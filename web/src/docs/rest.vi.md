---
title: REST API
description: Máy chủ ViVút cung cấp API đọc văn bản tiếng Việt, tương thích với OpenAI, Google Cloud Text-to-Speech và Gemini, kèm WebSocket cho streaming. Endpoint, tham số, định dạng và mã lỗi.
---
# REST API

Máy chủ ViVút chuyển văn bản tiếng Việt thành giọng nói qua HTTP và WebSocket. API tương thích với OpenAI, Google Cloud Text-to-Speech và Gemini, nên có thể dùng lại chương trình và thư viện sẵn có.

## Khởi động máy chủ {#start}

```sh
pip install "vivut[server]"
vivut serve
```

Máy chủ chạy tại `http://127.0.0.1:8040` và mặc định chỉ nhận yêu cầu từ chính máy đó. Để mở cho máy khác, đặt khoá API hoặc chạy nhiều tiến trình, xem [Triển khai máy chủ](/docs/server/). Để đọc cả tiếng Anh, chạy `vivut serve --edition pro`, xem [ViVút Pro](/docs/pro/#server).

## Danh sách endpoint {#endpoints}

| Endpoint | Mô tả |
|---|---|
| `POST /v1/audio/speech` | Tạo giọng nói, tương thích OpenAI |
| `GET /v1/models`, `GET /v1/audio/voices` | Danh sách model, danh sách giọng |
| `POST /v1/text:synthesize` | Tạo giọng nói, tương thích Google Cloud (`v1` và `v1beta1`) |
| `GET /v1/voices` | Danh sách giọng theo định dạng Google Cloud |
| `POST /v1beta/models/{model}:generateContent` | Tạo giọng nói, tương thích Gemini |
| `POST /v1beta/models/{model}:streamGenerateContent` | Như trên, trả âm thanh về từng phần |
| `WebSocket /v1/stream` | Gửi văn bản và nhận âm thanh đồng thời, theo từng phần |
| `POST /v1/normalize` | Xem văn bản sau khi chuẩn hoá |
| `GET /health` | Kiểm tra trạng thái máy chủ |
| `GET /` | Trang dùng thử |
| `GET /openapi.json` | Mô tả API theo chuẩn OpenAPI |

## API tương thích OpenAI {#openai}

Dùng thư viện OpenAI và đổi `base_url` sang địa chỉ máy chủ ViVút:

{{tabs}}
#### Python

{{example:openai_client.py}}

#### JavaScript

{{example:openai_client.js}}

#### curl

{{example:start.sh}}

#### PowerShell

{{example:start.ps1}}
{{/tabs}}

| Tham số | Bắt buộc | Mô tả |
|---|---|---|
| `model` | có | `vivut-1.0`, với ViVút Pro là `vivut-pro-1.0`. Cũng nhận tên model của OpenAI như `tts-1`, `gpt-4o-mini-tts` |
| `input` | có | Văn bản cần đọc, tối đa 4.096 ký tự. Đổi giới hạn bằng biến môi trường `VIVUT_MAX_CHARS` |
| `voice` | có | `mai-anh`, `duc-tri`, `kim-thanh`, `adam` hoặc [tên giọng của OpenAI](/docs/openai/#same). ViVút Pro có [bốn giọng khác](/docs/pro/#voices) |
| `response_format` | không | `mp3` (mặc định), `opus`, `aac`, `flac`, `wav`, `pcm`. Định dạng AAC cần cài thêm `pip install "vivut[aac]"` |
| `speed` | không | Từ 0,25 đến 4. Mặc định 1 |
| `stream_format` | không | `audio` (mặc định) hoặc `sse` |
| `seed`, `pace`, `liveliness` | không | Chỉ có với ViVút Pro, xem [Tham số](/docs/pro/#options) |

Máy chủ trả âm thanh về ngay khi có phần đầu tiên, không chờ tạo xong toàn bộ.

Nếu đang dùng dịch vụ của OpenAI, xem [Chuyển từ OpenAI](/docs/openai/) để biết các điểm giống và khác.

**Lưu ý trên Windows:** `curl` không gửi tiếng Việt có dấu theo UTF-8. Dùng lệnh PowerShell ở trên, hoặc lưu phần JSON vào một tệp rồi dùng `--data-binary @yeu-cau.json`.

## API tương thích Google Cloud {#google-cloud}

{{example:google_cloud.sh}}

Với thư viện `google-cloud-texttospeech`, ngoài địa chỉ máy chủ còn phải chọn giao thức REST và đặt một khoá bất kỳ, vì mặc định thư viện dùng gRPC và đòi thông tin đăng nhập của Google:

```python
from google.cloud.texttospeech import TextToSpeechClient

client = TextToSpeechClient(
    transport="rest",
    client_options={"api_endpoint": "http://127.0.0.1:8040", "api_key": "none"},
)
```

| Tham số | Mô tả |
|---|---|
| `voice.name` | `vi-VN-ViVut-mai-anh`, `vi-VN-ViVut-adam`... để chọn giọng của ViVút. Tên giọng của Google, ví dụ `vi-VN-Wavenet-A`, được đổi sang giọng gần nhất |
| `audioConfig.audioEncoding` | `LINEAR16`, `MP3`, `OGG_OPUS`, `MULAW`, `ALAW`, `PCM` |
| `audioConfig.speakingRate`, `pitch`, `volumeGainDb`, `sampleRateHertz` | Tốc độ, cao độ, âm lượng, tần số lấy mẫu |
| `input.ssml` | Hỗ trợ `<break>`, `<say-as>`, `<sub>`, `<prosody>`, `<emphasis>`, `<p>`, `<s>`, `<voice>`, `<mark>`. Với `<audio>`, máy chủ không tải tệp mà đọc phần văn bản bên trong |
| `enableTimePointing` | Dùng với `v1beta1`. Giá trị `["SSML_MARK"]` trả về thời điểm của từng thẻ `<mark>` |

## API tương thích Gemini {#gemini}

{{example:gemini_tts.py}}

`generateContent` trả về một tệp WAV. `streamGenerateContent` và các model Gemini đời cũ trả về PCM 16 bit, 24 kHz, không có phần đầu tệp (header).

## WebSocket {#websocket}

Dùng WebSocket khi văn bản đến dần, ví dụ từ mô hình ngôn ngữ, ứng dụng điện thoại hoặc tổng đài. Một kết nối dùng được cho nhiều lượt đọc.

{{tabs:Python=websocket.py|JavaScript=websocket.js}}

### Tin nhắn gửi đi

| Tin nhắn | Mô tả |
|---|---|
| `{"type": "start", "voice": "adam", …}` | Bắt đầu một lượt đọc với cài đặt riêng: `voice`, `speed`, `pitch`, `format`, `sample_rate`, với ViVút Pro có thêm `seed`, `pace`, `liveliness`. Không bắt buộc |
| `{"type": "text", "text": "…"}` | Phần văn bản tiếp theo |
| `{"type": "flush"}` | Đọc hết phần đã gửi, không chờ thêm văn bản |
| `{"type": "end"}` | Kết thúc văn bản của lượt đọc |
| `{"type": "cancel"}` | Dừng đọc |

### Tin nhắn nhận về

| Tin nhắn | Mô tả |
|---|---|
| `{"type": "ready", …}` | Kết nối đã sẵn sàng |
| `{"type": "start", "id": "1", …}` | Bắt đầu một lượt đọc, kèm định dạng, tần số lấy mẫu và giọng |
| Dữ liệu nhị phân | Âm thanh |
| `{"type": "end", "id": "1", "seconds": 2.2}` | Kết thúc lượt đọc, kèm thời lượng |
| `{"type": "cancelled", "heard": "…"}` | Đã dừng. `heard` là phần văn bản người nghe đã nghe, dùng để cập nhật lịch sử hội thoại |
| `{"type": "error", "message": "…"}` | Yêu cầu bị lỗi. Kết nối vẫn mở |

Định dạng mặc định là `pcm` (16 bit, 24 kHz). Với tổng đài điện thoại, dùng `mulaw` hoặc `alaw` ở 8.000 Hz.

## Mã lỗi {#errors}

Lỗi được trả về theo đúng định dạng của từng dịch vụ, nên thư viện của OpenAI và Google xử lý được.

| Mã | Nguyên nhân |
|---|---|
| 400 | Yêu cầu không hợp lệ: thiếu tham số, giọng không tồn tại, văn bản quá dài, hoặc âm thanh vượt quá 64 MB khi không streaming. Nội dung lỗi ghi rõ nguyên nhân |
| 401 | Thiếu khoá API hoặc khoá sai. API tương thích Google trả về 403 khi thiếu khoá, 400 khi khoá sai |
| 403 | Yêu cầu đến từ trang web chưa được cho phép bằng `--cors`, hoặc dùng tên miền chưa được khai báo bằng `--allow-host` |
| 404 | Endpoint hoặc model không tồn tại |
| 405 | Sai phương thức HTTP |
| 408 | Máy chủ không nhận đủ yêu cầu trong 10 giây |
| 413 | Yêu cầu lớn hơn 1 MB. API tương thích Google trả về 400 |
| 429 | Máy chủ quá tải. Header `Retry-After` cho biết số giây nên chờ trước khi gửi lại |
| 500 | Lỗi của máy chủ |
| 503 | Máy chủ đang tắt hoặc có quá nhiều kết nối |
