---
title: Yêu cầu hệ thống
description: Phiên bản trình duyệt, môi trường JavaScript, hệ điều hành, phiên bản Python, dung lượng và bộ nhớ mà ViVút cần. Đo tốc độ trên máy đang dùng.
---
# Yêu cầu hệ thống

ViVút chạy trên CPU, không cần GPU. Trang này ghi yêu cầu tối thiểu và những môi trường đã được thử.

Bấm nút dưới đây để đo tốc độ của bản nhẹ trên máy đang dùng:

{{device}}

## Trình duyệt {#browser}

| Trình duyệt | Phiên bản tối thiểu | Năm ra mắt |
|---|---|---|
| Chrome, Edge và các trình duyệt dùng nhân Chromium | 93 | 2021 |
| Firefox | 114 | 2023 |
| Safari trên macOS, iOS, iPadOS | 16.4 | 2023 |

Phiên bản tối thiểu được xác định theo các tính năng mà mã nguồn sử dụng. ViVút đã được chạy thử trên Chrome, Firefox 162 (Linux), Safari (macOS), một điện thoại Android bằng Chrome và một iPhone. Bạn có thể gửi kết quả đo tại [GitHub Issues]({{repository}}/issues).

Lần đầu, trình duyệt tải {{web_mb}} MB, gồm cả mã, và lưu trong bộ nhớ đệm. Tiếng cười và tiếng thở nặng thêm khoảng 0,14 MB cho mỗi giọng, chỉ tải khi văn bản có thẻ như `[cười]`. [ViVút Pro](/docs/pro/) tải thêm khoảng {{pro_mb}} MB khi được dùng lần đầu.

### Khi không có WebAssembly {#without-webassembly}

ViVút dùng WebAssembly SIMD để tính toán. WebAssembly có thể bị tắt trong Lockdown Mode của iPhone, trong chế độ bảo mật nâng cao của Edge hoặc trên máy do công ty quản lý. Khi đó, ViVút tự chuyển sang JavaScript thuần.

Âm thanh không đổi, thời gian xử lý dài gấp mười lần trở lên. Trên một máy tính x64, tốc độ trong Chrome đạt khoảng 6 lần thời gian thực khi máy đang chạy các chương trình khác. Điện thoại cấu hình thấp có thể không đạt thời gian thực, khi đó `play` đợi có sẵn vài giây âm thanh rồi mới phát để tránh ngắt quãng.

ViVút Pro không chạy bằng JavaScript thuần, xem [Khi không có WebAssembly SIMD](/docs/pro/#simd).

## Node.js, Deno, Bun, Cloudflare Workers {#runtimes}

| Môi trường | Phiên bản đã thử | Lưu ý |
|---|---|---|
| Node.js | 20, 22, 24 | |
| Deno | 2.9 | Cần quyền `--allow-read` |
| Bun | 1.5 | |
| Cloudflare Workers | `workerd` chạy trên máy, chưa thử trên hệ thống của Cloudflare | Chiếm khoảng 2 MB khi tải lên. Cần gói trả phí, vì nạp model tốn hơn 10 ms CPU của gói miễn phí. Không chạy được ViVút Pro |

## Python {#python}

| Hệ điều hành | Bộ xử lý | Python |
|---|---|---|
| Windows 10, 11 | Intel, AMD | 3.10–3.14 |
| Linux 64 bit: Ubuntu 20.04, Debian 10, Raspberry Pi OS 64 bit trở lên | Intel, AMD, ARM | 3.10–3.14 |
| macOS 14 trở lên | Apple silicon | 3.10–3.14 |
| macOS 13 trở lên | Intel | 3.10–3.13 |

Gói Python không chạy trên Alpine Linux và các hệ điều hành 32 bit. Trên Windows dùng chip ARM, cần cài bản Python cho Intel, và cách này chưa được thử.

Danh sách này dựa trên các bản cài sẵn của hai gói phụ thuộc, [ONNX Runtime](https://onnxruntime.ai) và sea-g2p, tra cứu ngày 24/12/2026. ViVút đã được chạy thử trên Windows 11 với Python 3.12, 3.13 và 3.14. ViVút Pro cần ONNX Runtime 1.20 trở lên.

| Dung lượng | Giá trị |
|---|---|
| Tải về, gồm các gói phụ thuộc | từ 62 MB (macOS) đến 77 MB (Linux, bộ xử lý Intel) |
| Trên đĩa | khoảng 170 MB |
| Model của ViVút Pro, tải khi dùng lần đầu | {{n.pro.python_mb}} MB |
| Bộ nhớ khi chạy | khoảng {{n.python.memory}} MB |

## CPU và GPU {#cpu}

Để phát trực tiếp, máy phải tạo âm thanh nhanh hơn thời gian thực. Trên một máy ảo của GitHub ({{n.speed.cpu}}), ViVút mất khoảng {{n.python.work}} ms để tạo một giây âm thanh bằng một luồng CPU. Trên Core i7-13700F, nhân tiết kiệm điện mất khoảng gấp đôi nhân hiệu năng cao. Máy chậm hơn 20 lần vẫn đủ nhanh để phát trực tiếp.

ViVút Pro mất khoảng gấp đôi thời gian của bản nhẹ: {{n.pro.work.pro:1}} ms so với {{n.pro.work.light:1}} ms cho mỗi giây âm thanh, trên một luồng CPU {{n.pro.work.cpu}} khi các chương trình khác dùng gần một nửa bộ xử lý.

GPU không giúp chạy nhanh hơn, vì model quá nhỏ.

Để đo gói Python trên máy của bạn, tải [mã nguồn]({{repository}}) rồi chạy:

```sh
python benchmarks/speed/python.py
```

So sánh với các hệ thống khác nằm ở trang [Kết quả đo](/docs/measurements/#speed).
