---
title: Bắt đầu nhanh
description: Cài đặt ViVút và tạo giọng nói tiếng Việt bằng Python, dòng lệnh, JavaScript hoặc REST API. Model nằm sẵn trong gói, chạy trên CPU.
---
# Bắt đầu nhanh

ViVút chuyển văn bản tiếng Việt thành giọng nói trên CPU của máy bạn. Model nằm sẵn trong gói cài đặt, không cần khoá API, GPU hay kết nối mạng khi chạy.

Bản nhẹ, phiên bản mặc định, chỉ đọc tiếng Việt; từ tiếng Anh trong câu được đọc gần đúng. Với văn bản có tiếng Anh, dùng phiên bản thứ hai là [ViVút Pro](/docs/pro/).

Nghe thử: [Chào bạn, mình đang nói ngay trong trình duyệt của bạn.](say:)

## Python {#python}

```sh
pip install vivut
```

Yêu cầu Python 3.10 trở lên, trên [Windows, macOS hoặc Linux](/docs/devices/#python). Model nằm sẵn trong gói; tệp model riêng có trên [Hugging Face]({{model}}).

{{example:start.py}}

`speak` trả về một đối tượng `Audio`. Gọi `audio.play()` để phát ra loa. Trong Jupyter Notebook, đặt `audio` ở dòng cuối của ô để hiện trình phát.

`save` chọn định dạng theo đuôi tệp. MP3, FLAC, OGG và Opus cần cài thêm `pip install "vivut[audio]"`.

Với văn bản dài, dùng `stream` để nhận âm thanh từng phần. Phần đầu tiên có sau vài mili giây:

{{example:stream.py}}

Tạo một đối tượng `ViVut` và dùng chung cho cả chương trình, kể cả khi có nhiều luồng hoặc nhiều tác vụ asyncio.

## Dòng lệnh {#command-line}

Gói Python cài kèm lệnh `vivut`:

```sh
vivut "Xin chào!"                                 # phát ra loa
vivut "Xin chào!" -o chao.wav --voice adam        # ghi ra tệp
vivut - -o truyen.wav < truyen.txt                # đọc văn bản trong một tệp
vivut normalize "Giá 1,5tr/tháng"                 # xem văn bản sau khi chuẩn hoá
```

PowerShell không hỗ trợ `<`. Dùng hai lệnh sau để đọc một tệp:

```powershell
$OutputEncoding = [Text.UTF8Encoding]::new()
Get-Content -Encoding utf8 truyen.txt | vivut - -o truyen.wav
```

Để phát trong khi âm thanh đang được tạo, macOS cần cài thêm `pip install "vivut[play]"`. Trên Linux, chỉ cần gói này khi không có `aplay`, `paplay` hoặc `ffplay`. Windows không cần cài thêm.

`vivut --help` liệt kê mọi tuỳ chọn.

Gói npm cũng có lệnh `vivut`, chạy được khi máy không có Python. Lệnh này phát ra loa hoặc ghi tệp WAV:

```sh
npx vivut "Xin chào!" -o chao.wav
```

## JavaScript trong trình duyệt {#javascript}

Trang HTML dưới đây không cần công cụ build:

{{example:page.html}}

Trình duyệt chỉ phát âm thanh sau khi người dùng bấm chuột, chạm hoặc gõ phím. Vì vậy, gọi `play` trong hàm xử lý sự kiện của một nút. Trong ví dụ, model được tải ngay khi mở trang. Nếu người dùng bấm trước khi tải xong, âm thanh phát sau khi tải xong.

Với Vite, webpack hoặc Next.js, cài gói từ npm:

```sh
npm install vivut
```

{{example:start.js}}

Các công cụ này tự đóng gói tệp dữ liệu của ViVút. Với esbuild, chép thư mục `node_modules/vivut/src` vào trang web và truyền đường dẫn của thư mục đó qua `baseUrl`.

### Tuỳ chọn khi tải model {#load}

Lần đầu mở trang, trình duyệt tải ViVút ({{web_mb}} MB, gồm cả mã). `ViVut.load` nhận giọng mặc định, vị trí các tệp dữ liệu và hàm theo dõi tiến độ tải:

{{example:load.js}}

### Content-Security-Policy {#csp}

ViVút tính toán trong một Worker nên không chặn giao diện của trang. Nếu trang có Content-Security-Policy, cần cho phép:

```http
script-src 'self' 'wasm-unsafe-eval'; worker-src 'self'; connect-src 'self'
```

### iPhone ở chế độ im lặng {#iphone}

Khi iPhone ở chế độ im lặng, Safari tắt tiếng Web Audio, API mà ViVút dùng để phát âm thanh ([WebKit 237322](https://bugs.webkit.org/show_bug.cgi?id=237322)). Từ iOS 17, đặt `navigator.audioSession.type` thành `playback` để vẫn phát được. Không đặt giá trị này trên trang có dùng micro, vì việc ghi âm sẽ dừng lại.

{{example:iphone.js}}

### Tiện ích Chrome {#chrome-extension}

ViVút chạy được trong tiện ích dùng Manifest V3. Chép thư mục `node_modules/vivut/src` vào tiện ích và đặt tên là `vivut`. Ví dụ về `manifest.json`:

```json
{
  "manifest_version": 3,
  "name": "Đọc trang web",
  "version": "1.0",
  "action": { "default_popup": "popup.html" },
  "content_security_policy": {
    "extension_pages": "script-src 'self' 'wasm-unsafe-eval'"
  },
  "content_scripts": [
    { "matches": ["https://example.org/*"], "js": ["content.js"] }
  ],
  "web_accessible_resources": [
    { "resources": ["vivut/*"], "matches": ["https://example.org/*"] }
  ]
}
```

| Nơi chạy mã | Cách thiết lập |
|---|---|
| Popup và các trang khác của tiện ích | Import `./vivut/index.js`. Nếu manifest không có `'wasm-unsafe-eval'`, ViVút dùng JavaScript thuần, chậm hơn từ mười lần trở lên |
| Content script, trong trang của website khác | Khai báo `vivut/*` trong `web_accessible_resources` và nạp gói bằng `await import(chrome.runtime.getURL('vivut/index.js'))` |
| Service worker | Đóng gói mã thành một tệp, ví dụ bằng esbuild, vì service worker không cho phép `import()`. Gọi `ViVut.load` trong hàm xử lý sự kiện như `chrome.runtime.onMessage` và truyền `chrome.runtime.getURL('vivut/')` qua `baseUrl`. `speak` và `stream` dùng được, `play` thì không |

## Node.js, Deno, Bun {#node}

Cài gói `vivut` từ npm. `speak` trả về toàn bộ âm thanh, `toWav` chuyển âm thanh thành tệp WAV:

{{example:node.js}}

`play` chỉ có trong trình duyệt. Để nhận âm thanh từng phần, dùng `stream`.

## REST API {#rest}

Cài đặt và chạy máy chủ:

```sh
pip install "vivut[server]"
vivut serve
```

Ở cửa sổ dòng lệnh khác, gửi yêu cầu:

{{tabs}}
#### Linux, macOS

{{example:start.sh}}

#### PowerShell

{{example:start.ps1}}
{{/tabs}}

API tương thích với OpenAI, Google Cloud Text-to-Speech và Gemini. Với thư viện OpenAI, chỉ cần đổi `base_url`. Xem [REST API](/docs/rest/).

## Xem tiếp {#next}

- [Dùng với trợ lý AI](/docs/ai/): MCP server, skill và prompt cài đặt.
- [Giọng đọc](/docs/voices/): danh sách giọng, tốc độ, cao độ, tiếng cười, khoảng nghỉ, phụ đề.
- [ViVút Pro](/docs/pro/): phiên bản đọc cả tiếng Việt và tiếng Anh.
- [Chuẩn hoá văn bản](/docs/text/): cách đọc số, ngày giờ, đơn vị và chữ viết tắt.
- [Streaming từ LLM](/docs/streaming/): OpenAI, Gemini, Anthropic, Vercel AI SDK và model chạy trên máy.
- [Tham chiếu API](/docs/reference/): mọi hàm và tham số của gói Python và JavaScript.
- [Ví dụ JavaScript]({{repository}}/tree/main/examples/js): chương trình và trang web mẫu.
