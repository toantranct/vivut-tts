---
title: Chuyển từ OpenAI
description: OpenAI sẽ ngừng cung cấp tts-1, tts-1-hd và gpt-4o-mini-tts ngày 6/1/2027. Chạy máy chủ ViVút và đổi base_url để chương trình đọc tiếng Việt tiếp tục hoạt động.
---
# Chuyển từ OpenAI

Máy chủ ViVút nhận cùng định dạng yêu cầu với endpoint `/v1/audio/speech` của OpenAI. Chương trình đang đọc tiếng Việt bằng API của OpenAI chỉ cần đổi `base_url`.

OpenAI sẽ ngừng cung cấp các model `tts-1`, `tts-1-hd` và `gpt-4o-mini-tts` vào **ngày 6/1/2027**. Bản nhẹ của ViVút chỉ đọc **tiếng Việt**, [ViVút Pro](/docs/pro/#server) đọc **tiếng Việt và tiếng Anh**. ViVút không thay thế được các model này cho ngôn ngữ khác.

## Đổi địa chỉ máy chủ {#switch}

Cài đặt và chạy máy chủ ViVút:

```sh
pip install "vivut[server]"
vivut serve
```

Đổi `base_url` trong chương trình:

{{tabs:Python=openai_client.py|JavaScript=openai_client.js}}

Thư viện OpenAI cũng đọc địa chỉ máy chủ từ biến môi trường, không cần sửa mã:

```sh
OPENAI_BASE_URL=http://127.0.0.1:8040/v1
```

Biến này áp dụng cho mọi lời gọi tới OpenAI. Chỉ dùng khi chương trình không gọi API nào khác của OpenAI.

## Tham số và giọng tương ứng {#same}

| Tham số | ViVút hỗ trợ |
|---|---|
| `model` | `vivut-1.0`, với ViVút Pro là `vivut-pro-1.0`. Cũng nhận `tts-1`, `tts-1-hd`, `gpt-4o-mini-tts` |
| `input` | Văn bản tiếng Việt, với ViVút Pro có thể có tiếng Anh, tối đa 4.096 ký tự |
| `voice` | Giọng của ViVút, hoặc tên giọng của OpenAI theo bảng dưới |
| `response_format` | `mp3`, `opus`, `aac`, `flac`, `wav`, `pcm`. Định dạng AAC cần cài thêm `pip install "vivut[aac]"` |
| `speed` | Từ 0,25 đến 4 |
| `stream_format` | `audio`, `sse` |
| `instructions` | Chỉ đổi được tốc độ và cảm xúc (thử nghiệm). Yêu cầu về vùng miền, độ tuổi hoặc giọng thì thầm không có tác dụng |

Tên giọng của OpenAI được đổi sang giọng của ViVút:

| Giọng của OpenAI | Giọng của bản nhẹ | Giọng của ViVút Pro |
|---|---|---|
| `alloy`, `marin`, `nova` | Mai Anh, nữ, miền Bắc | Bảo Trang, nữ, miền Bắc |
| `coral`, `sage`, `shimmer` | Kim Thanh, nữ, miền Nam | Kim Oanh, nữ, miền Nam |
| `ash`, `cedar`, `onyx` | Đức Trí, nam, miền Bắc | Tiến Đạt, nam, miền Bắc |
| `ballad`, `echo`, `fable`, `verse` | Adam, nam, miền Nam | Gia Huy, nam, miền Nam |

OpenAI không công bố giới tính của các giọng. Bảng này do dự án tự xếp theo cảm nhận khi nghe.

## Điểm khác {#different}

| Nội dung | Với ViVút |
|---|---|
| Ngôn ngữ | Bản nhẹ chỉ đọc tiếng Việt, từ tiếng Anh trong câu được đọc gần đúng. ViVút Pro đọc tiếng Việt và tiếng Anh |
| Giọng đọc | Khác giọng của OpenAI. [Nghe thử](/docs/voices/) trước khi chuyển |
| Chi phí, dữ liệu | Không có phí theo ký tự. Văn bản không rời khỏi máy chủ của bạn |
| Vận hành | Bạn tự quản lý máy chủ, xem [Triển khai máy chủ](/docs/server/) |

Máy chủ cũng có API tương thích với [Google Cloud Text-to-Speech](/docs/rest/#google-cloud) và [Gemini](/docs/rest/#gemini).

## Thông báo của OpenAI {#notice}

Nội dung dưới đây theo [trang Deprecations của OpenAI](https://developers.openai.com/api/docs/deprecations), đọc ngày 24/12/2026. Xem lại trang gốc trước khi quyết định.

- `tts-1`, `tts-1-hd`, `gpt-4o-mini-tts` và các bản có ngày của `gpt-4o-mini-tts` ngừng hoạt động ngày 6/1/2027.
- Model được đề xuất thay thế là `gpt-realtime-2.1-mini`. Model này chạy qua Realtime API, không chạy qua `/v1/audio/speech`.
- Trang này không nói endpoint `/v1/audio/speech` có ngừng hoạt động hay không.
