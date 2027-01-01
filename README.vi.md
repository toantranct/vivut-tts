<p align="center"><picture>
  <source media="(prefers-color-scheme: dark)" srcset="brand/readme-header-dark.svg">
  <img src="brand/readme-header.svg" width="600" alt="ViVút. Nhẹ tựa gió, nhanh như chớp, rõ từng dấu.">
</picture></p>

<p align="center"><a href="README.md">English</a> · <strong>Tiếng Việt</strong></p>

<p align="center">
  <a href="https://github.com/toantranct/vivut-tts/actions/workflows/ci.yml"><img src="https://img.shields.io/github/actions/workflow/status/toantranct/vivut-tts/ci.yml?branch=main&amp;label=CI&amp;logo=githubactions&amp;logoColor=white" alt="CI"></a>
  <a href="https://github.com/toantranct/vivut-tts/releases"><img src="https://img.shields.io/github/v/release/toantranct/vivut-tts?include_prereleases&amp;label=Release&amp;color=D02F14&amp;logo=github&amp;logoColor=white" alt="Release"></a>
  <a href="https://pypi.org/project/vivut/"><img src="https://img.shields.io/pypi/v/vivut?style=flat&amp;label=PyPI&amp;color=D02F14&amp;logo=pypi&amp;logoColor=white" alt="PyPI"></a>
  <a href="https://www.npmjs.com/package/vivut"><img src="https://img.shields.io/npm/v/vivut?label=npm&amp;color=D02F14&amp;logo=npm&amp;logoColor=white" alt="npm"></a>
  <a href="https://huggingface.co/qtoan23/ViVut-1.0"><img src="https://img.shields.io/badge/Hugging%20Face-ViVut--1.0-D02F14?logo=huggingface&amp;logoColor=white" alt="Model trên Hugging Face"></a>
  <a href="https://github.com/toantranct/vivut-tts/blob/main/LICENSE"><img src="https://img.shields.io/badge/License-Apache%202.0-D02F14?logo=apache&amp;logoColor=white" alt="Giấy phép Apache 2.0"></a>
</p>

<p align="center">
  <a href="https://vivut.org/docs/#python"><img src="https://img.shields.io/badge/Python-3.10%E2%80%933.14-141F40?logo=python&amp;logoColor=white" alt="Python 3.10–3.14"></a>
  <a href="https://vivut.org/docs/#node"><img src="https://img.shields.io/badge/Node.js-20%2B-141F40?logo=nodedotjs&amp;logoColor=white" alt="Node.js 20+"></a>
  <a href="https://vivut.org/"><img src="https://img.shields.io/badge/Tr%C3%ACnh%20duy%E1%BB%87t-WebAssembly-141F40?logo=webassembly&amp;logoColor=white" alt="Trình duyệt"></a>
  <a href="https://vivut.org/docs/devices/#python"><img src="https://img.shields.io/badge/Windows-x64-141F40?logo=data:image/svg%2Bxml;base64,PHN2ZyB4bWxucz0iaHR0cDovL3d3dy53My5vcmcvMjAwMC9zdmciIHZpZXdCb3g9IjAgMCAyNCAyNCIgZmlsbD0iI2ZmZiI%2BPHBhdGggZD0iTTEgMWgxMC40djEwLjRIMXpNMTIuNiAxSDIzdjEwLjRIMTIuNnpNMSAxMi42aDEwLjRWMjNIMXpNMTIuNiAxMi42SDIzVjIzSDEyLjZ6Ii8%2BPC9zdmc%2B&amp;logoColor=white" alt="Windows"></a>
  <a href="https://vivut.org/docs/devices/#python"><img src="https://img.shields.io/badge/Linux-x64%20%7C%20ARM64-141F40?logo=linux&amp;logoColor=white" alt="Linux"></a>
  <a href="https://vivut.org/docs/devices/#python"><img src="https://img.shields.io/badge/macOS-Apple%20Silicon%20%7C%20Intel-141F40?logo=apple&amp;logoColor=white" alt="macOS"></a>
  <a href="https://github.com/toantranct/vivut-tts/tree/main/docker"><img src="https://img.shields.io/badge/Docker-m%C3%A1y%20ch%E1%BB%A7-141F40?logo=docker&amp;logoColor=white" alt="Docker"></a>
</p>

<p align="center"><a href="https://vivut.org/">Nghe thử trong trình duyệt</a> · <a href="https://vivut.org/docs/">Tài liệu</a> · <a href="https://huggingface.co/qtoan23/ViVut-1.0">Model trên Hugging Face</a> · <a href="https://vivut.org/docs/ai/">Dùng với trợ lý AI</a> · <a href="#lộ-trình">Lộ trình</a> · <a href="CHANGELOG.md">Thay đổi</a></p>

ViVút chuyển văn bản tiếng Việt thành giọng nói trên CPU, dùng được qua Python, JavaScript, dòng lệnh và REST API. Mã nguồn mở theo giấy phép Apache 2.0.

## Cài đặt

```sh
pip install vivut
```

```python
from vivut import ViVut

tts = ViVut()
tts.speak("Xin chào! Hôm nay bạn thế nào?").save("chao.wav")
```

| Môi trường | Cài đặt | Hướng dẫn |
|---|---|---|
| Python 3.10 trở lên | `pip install vivut` | [Python](https://vivut.org/docs/#python) |
| Trình duyệt, Node.js, Deno, Bun | `npm install vivut` | [JavaScript](https://vivut.org/docs/#javascript) |
| REST API và WebSocket | `pip install "vivut[server]"`, sau đó `vivut serve` | [REST API](https://vivut.org/docs/rest/) |
| Trợ lý AI: Claude Code, Codex, Cursor, VS Code | MCP server `npx -y vivut mcp`, plugin hoặc skill | [Trợ lý AI](https://vivut.org/docs/ai/) |

REST API tương thích với API của OpenAI, Google Cloud Text-to-Speech và Gemini. Với thư viện OpenAI, chỉ cần đổi `base_url`.

## Tính năng

- Model nằm sẵn trong gói cài đặt: 3,8 MB cho Python (tính cả các gói phụ thuộc là ONNX Runtime, NumPy và từ điển thì tải về khoảng 62 đến 77 MB), 1,3 MB cho trình duyệt. Không cần GPU, khoá API hay kết nối mạng khi chạy.
- Bốn giọng: `mai-anh` (nữ, miền Bắc), `duc-tri` (nam, miền Bắc), `kim-thanh` (nữ, miền Nam), `adam` (nam, miền Nam).
- Đọc số, ngày giờ, đơn vị, địa chỉ và chữ viết tắt, ví dụ "Giá 1,5tr/tháng, hẹn 7h30 T2 ngày 25/12 tại Q.1".
- Streaming từ LLM: `tts.stream()` nhận trực tiếp stream của OpenAI, Gemini, Anthropic hoặc model chạy trên máy, và tạo âm thanh trong khi LLM đang trả lời.
- Thẻ trong văn bản cho tiếng cười, tiếng thở dài và khoảng nghỉ: `[cười]`, `[thở dài]`, `[nghỉ 2s]`.
- Thời điểm bắt đầu và kết thúc của từng từ, phụ đề `.srt` và `.vtt`.

## ViVút Pro

Một model thứ hai, lớn hơn, cho cùng gói cài đặt. Bản này đọc được tiếng Việt và tiếng Anh trong cùng một văn bản, và tự quyết định cách đọc từng câu, nên giọng lên xuống, nhanh chậm và ngắt nghỉ giống người hơn.

```python
from vivut import ViVut

tts = ViVut(edition="pro")
tts.speak("Chiều nay team mình họp lúc 3h, see you there!", voice="tien-dat").save("hop.wav")
```

- Lần dùng đầu tiên sẽ tải model từ Hugging Face, 15,4 MB, rồi giữ lại trên máy. Sau đó không cần mạng nữa. Lệnh `vivut download pro` tải trước.
- Bốn giọng riêng: `bao-trang` (nữ, miền Bắc), `tien-dat` (nam, miền Bắc), `kim-oanh` (nữ, miền Nam), `gia-huy` (nam, miền Nam).
- Mỗi lần đọc một khác, trừ khi có `seed`. `pace` và `liveliness` để xin một cách đọc khác. Thẻ, cảm xúc, streaming và máy chủ dùng như cũ.
- Trong 240 câu có cả hai thứ tiếng mà model chưa từng học, Whisper large-v3 nghe sai 3,5% từ tiếng Anh và 3,5% từ tiếng Việt; với bản nhẹ là 12,4% và 2,9%. Whisper cũng được dùng để lọc dữ liệu huấn luyện, nên kết quả có thể thiên về ViVút Pro. Trong bài nghe giấu tên 8 cặp câu như vậy, một người nghe là thành viên của dự án chọn ViVút Pro (một phiên bản trước) thay vì bản nhẹ 7 lần, 1 cặp ngang nhau.
- Bản này tốn công gấp đôi bản nhẹ, 9,6 ms cho mỗi giây tiếng trên một luồng của Core i7-13700F, và với tiếng Việt thuần thì bản nhẹ vẫn rõ hơn.

Xem thêm: [docs/pro.md](docs/pro.md) (tiếng Anh).

## Dùng để làm gì

- Chatbot, trợ lý ảo và tổng đài trả lời bằng giọng nói
- Loa báo đơn hàng, báo chuyển khoản, gọi số thứ tự
- Lồng tiếng cho video, bài giảng, sách nói
- Đọc báo và tài liệu cho người lớn tuổi, người khiếm thị
- Nút "Nghe" cho trang web và blog, chạy trên máy của người đọc
- Để trợ lý AI như Claude Code, Codex đọc kết quả thành tiếng

## Kết quả đo

Đo ngày 24/12/2026. Tốc độ và độ trễ: một luồng CPU của máy `ubuntu-latest` trên GitHub (Intel Xeon 6973P-C), mọi hệ thống đọc luân phiên 12 câu. Hai cột cuối là tỷ lệ âm tiết bị Whisper large-v3 nhận sai trong 60 câu mà ViVút chưa từng học, khi yên tĩnh và khi có tiếng ồn to bằng giọng đọc; ViVút đọc bằng cả bốn giọng. Tỷ lệ càng thấp, giọng đọc càng rõ.

| Hệ thống | Tốc độ so với thời gian thực | Độ trễ | Model | Yên tĩnh | Có tiếng ồn |
|---|---|---|---|---|---|
| **ViVút 1.0** | ×190 | 5,3 ms | 3,8 MB | 1,7% | 7,6% |
| sanoTTS vi-nano | ×207 | 2,0 ms | 0,2 MB | 4,8% | 32,8% |
| tiny-voca-vi 0.2.1 | ×94 | 44 ms | 14 MB | 1,7% | 10,7% |
| Piper vais1000 medium | ×16 | 209 ms | 63 MB | 3,9% | 22,1% |
| VieNeu-TTS v3 Turbo int8 | ×2,2 | 220 ms | 211 MB | 2,5% | 12,4% |
| ZeroTTS 0.1.5 | ×0,8 | 189 ms | 900 MB | 2,9% | 11,3% |

- Độ trễ: ViVút, sanoTTS vi-nano, VieNeu-TTS và ZeroTTS được đo khi phát trực tiếp, tức là đến đoạn âm thanh đầu tiên. tiny-voca-vi và Piper không phát được từng phần trong một câu, nên là thời gian tạo cả câu.
- Trên các máy Windows, macOS và ARM của GitHub, ViVút đứng thứ nhất hoặc thứ hai trong bảng về tốc độ, tuỳ máy.
- Gói JavaScript trong trình duyệt: ×180 với Chrome 159 và ×173 với Firefox 162 trên máy Linux của GitHub, ×64 với Safari 27 trên máy Mac ảo (M1) của GitHub, ×219 với Chrome trên điện thoại vivo X200 Pro mini (nút đo tốc độ trên vivut.org, lần nhanh nhất trong 6 lần).
- Khi so từng câu, chênh lệch về độ rõ với tiny-voca-vi 0.2.1, VieNeu-TTS v3 Turbo int8 và ZeroTTS nằm trong phạm vi sai số ở ít nhất một trong hai model nhận dạng (Whisper large-v3 và PhoWhisper).
- Hai model nhận dạng này cũng được dùng để lọc dữ liệu huấn luyện của ViVút, nên kết quả có thể thiên về phía ViVút.
- Bảng này không cho biết giọng đọc có tự nhiên hay không. Trong bài nghe thử đầu tiên, một thành viên của dự án so ViVút với VieNeu-TTS v3 Turbo, model đã tạo dữ liệu huấn luyện: VieNeu-TTS được chọn 4 lần, ngang nhau 2 lần, ViVút được chọn 0 lần. Trong hai bài nghe giấu tên, người nghe này chọn ZeroTTS thay vì ViVút ở cả 6 cặp.

**Chuẩn hoá văn bản:** ViVút đọc đúng mọi từ của 332/351 câu kiểm tra (94,6%, khoảng tin cậy 95% từ 91,7 đến 96,5), sea-g2p đạt 68,7%. Mỗi thư viện chỉ chạy một lần trên bộ câu này. Bộ câu do dự án tự soạn, quy tắc của ViVút đã được sửa theo 637 câu cùng loại, nên kết quả có lợi cho ViVút. Đáp án chưa được nhà ngôn ngữ học kiểm tra. Xem [benchmarks/text](benchmarks/text/README.vi.md).

Cách đo, khoảng tin cậy và các hệ thống khác: [Kết quả đo](https://vivut.org/docs/measurements/) và [docs/evaluation.md](docs/evaluation.md).

## Giới hạn

- Chỉ đọc tiếng Việt, từ tiếng Anh trong câu tiếng Việt được đọc gần đúng. ViVút Pro đọc được cả hai thứ tiếng, không đọc tiếng khác.
- Không hát, không sao chép giọng nói của người khác.
- Thẻ cảm xúc như `[vui]`, `[buồn]` là tính năng thử nghiệm: trong bài nghe đầu tiên, người nghe nhận đúng 5/22 câu.
- Âm tiết đứng riêng khó nghe hơn khi nằm trong câu.
- Cùng một văn bản và cùng tham số luôn cho cùng một cách đọc; với ViVút Pro thì chỉ khi có `seed`.
- Gói Python không chạy trên Alpine Linux và hệ điều hành 32 bit, chưa được thử trên Windows dùng chip ARM.

Không dùng ViVút để mạo danh hoặc lừa đảo. Cho người nghe biết đây là giọng tổng hợp khi thông tin đó quan trọng với họ.

## Lộ trình

Cập nhật ngày 24/12/2026. Đề xuất tính năng: [mở issue](../../issues/new/choose).

**Đã xong**

- [x] Model 0,9 triệu tham số, học từ 59 giờ giọng đọc của VieNeu-TTS v3 Turbo
- [x] Bốn giọng: nam và nữ, miền Bắc và miền Nam
- [x] Đọc số, ngày giờ, đơn vị, địa chỉ và chữ viết tắt, kể cả trong tin nhắn gõ không dấu
- [x] Gói Python và dòng lệnh
- [x] Gói JavaScript cho trình duyệt, Node.js, Deno, Bun và Cloudflare Workers
- [x] Streaming từ LLM
- [x] Máy chủ REST và WebSocket, tương thích với API của OpenAI, Google Cloud và Gemini
- [x] Tiếng cười, tiếng thở dài, khoảng nghỉ, thời điểm của từng từ và phụ đề
- [x] MCP server, skill và plugin cho trợ lý AI
- [x] Kiểm tra tự động trên Windows, Linux, macOS và trên Chrome, Firefox, Safari
- [x] Thử trên điện thoại Android và iPhone
- [x] So sánh tốc độ với chín model khác, chạy lại được bằng GitHub Actions
- [x] Phát hành 1.0 trên PyPI, npm và Hugging Face, mở trang vivut.org
- [x] Gói JavaScript nhanh gấp 1,7 lần bản đầu

**Đang làm**

- [ ] Giọng đọc tự nhiên hơn, với nhịp điệu và ngữ điệu gần giọng người hơn
- [ ] Model 8 bit, 1,6 MB thay vì 3,8 MB
- [ ] Cảm xúc mà người nghe nhận ra được
- [ ] Tạo giọng mới từ một đoạn ghi âm, khi chủ giọng đồng ý

**Dự kiến**

- [ ] Đọc công thức LaTeX trong stream
- [ ] Đọc từ kéo dài trong tin nhắn, ví dụ "đẹpppp"
- [ ] Giảm dung lượng tải về của gói Python

## Kho mã nguồn

| Thư mục | Nội dung |
|---|---|
| `src/vivut` | Gói Python và máy chủ |
| `js` | Gói JavaScript |
| `web` | Trang vivut.org |
| `benchmarks` | Bộ câu kiểm tra và chương trình đo |
| `training`, `data`, `scripts` | Dữ liệu và chương trình [huấn luyện](docs/training.md) |

Đọc thêm: [cách hoạt động](docs/how-it-works.md), [hướng dẫn đóng góp](CONTRIBUTING.md).

Câu bị đọc sai: gửi qua [mẫu báo lỗi](../../issues/new?template=misreading.yml). Nội dung khác: contact@vivut.org.

## Giấy phép

Apache 2.0, cho phép sử dụng thương mại. ViVút được phát triển từ [Chotu-TTS](https://github.com/KingNish24/chotu-tts) của KingNish. Dữ liệu huấn luyện và các đoạn tiếng cười, tiếng thở được tạo bằng [VieNeu-TTS](https://github.com/pnnbao97/VieNeu-TTS) của Phạm Nguyễn Ngọc Bảo. Các giọng của ViVút Pro học từ tiếng đọc của [ZeroTTS](https://github.com/zeroweight-ai/ZeroTTS) của ZeroWeight AI. Danh sách đầy đủ nằm trong tệp [NOTICE](NOTICE).

OpenAI, Google Cloud và Gemini là nhãn hiệu của chủ sở hữu tương ứng. ViVút không liên kết với các công ty này.
