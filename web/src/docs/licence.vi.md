---
title: Giấy phép và ghi công
short: Giấy phép
description: ViVút dùng giấy phép Apache 2.0, cho phép sử dụng thương mại. Danh sách các dự án và dữ liệu mà ViVút sử dụng, kèm giấy phép của từng dự án.
---
# Giấy phép và ghi công

ViVút dùng [giấy phép Apache 2.0](https://www.apache.org/licenses/LICENSE-2.0) cho mã nguồn, model và giọng đọc của cả hai phiên bản. Bạn được sử dụng, sửa đổi và phân phối lại, kể cả cho mục đích thương mại, với điều kiện giữ lại giấy phép và tệp `NOTICE`.

## Dự án và dữ liệu được sử dụng {#built-on}

| Tên | Giấy phép | Vai trò |
|---|---|---|
| [Chotu-TTS](https://github.com/KingNish24/chotu-tts) của KingNish | Apache 2.0 | Mã nguồn và model ban đầu, được phát triển tiếp thành ViVút |
| [VieNeu-TTS](https://github.com/pnnbao97/VieNeu-TTS) v3 Turbo của Phạm Nguyễn Ngọc Bảo | Apache 2.0 | Đọc các câu trong dữ liệu huấn luyện và tạo các đoạn tiếng cười, tiếng thở, bằng các giọng có sẵn của model |
| [ZeroTTS](https://github.com/zeroweight-ai/ZeroTTS) 0.1.5 của ZeroWeight AI | MIT | Bốn giọng có sẵn của model đọc các câu mà từ đó bốn giọng của [ViVút Pro](/docs/pro/#origin) được học. ZeroTTS tạo âm thanh bằng MOSS-Audio-Tokenizer-Nano của OpenMOSS (Apache 2.0) |
| [sea-g2p](https://github.com/pnnbao97/sea-g2p) của Phạm Nguyễn Ngọc Bảo | Apache 2.0 | Đổi văn bản thành âm vị |
| VoxCPM2 của OpenBMB | Apache 2.0 | Làm mẫu cho giọng có cảm xúc khi huấn luyện |
| [Tatoeba](https://tatoeba.org) | CC BY 2.0 FR | Câu huấn luyện |
| Wikipedia tiếng Việt | CC BY-SA 4.0 | Câu huấn luyện |
| Be Vietnam Pro, JetBrains Mono | SIL Open Font License 1.1 | Phông chữ của trang web |

So với Chotu-TTS, ViVút có thêm phần xử lý tiếng Việt và thanh điệu, các giọng đọc, vocoder đã sửa, streaming, các gói SDK, máy chủ và trang web. Một phần câu huấn luyện được viết riêng cho dự án.

Danh sách đầy đủ nằm trong tệp [NOTICE]({{repository}}/blob/main/NOTICE). Xin cảm ơn tác giả của các dự án trên.

OpenAI, Google Cloud và Gemini là nhãn hiệu của chủ sở hữu tương ứng. ViVút không liên kết với các công ty này.

## Sử dụng có trách nhiệm {#responsible-use}

Không dùng ViVút để mạo danh, lừa đảo hoặc gọi điện hàng loạt cho người không đồng ý nhận cuộc gọi.

Cho người nghe biết đây là giọng tổng hợp khi thông tin đó quan trọng với họ. Nhiều quốc gia có quy định pháp luật về việc này. Kiểm tra quy định tại nơi sử dụng.
