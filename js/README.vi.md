# ViVút cho JavaScript

<p align="center"><a href="https://github.com/toantranct/vivut-tts/blob/main/js/README.md">English</a> · <strong>Tiếng Việt</strong></p>

<p align="center">
  <a href="https://www.npmjs.com/package/vivut"><img src="https://img.shields.io/npm/v/vivut?label=npm&amp;color=D02F14&amp;logo=npm&amp;logoColor=white" alt="npm"></a>
  <a href="https://github.com/toantranct/vivut-tts/blob/main/LICENSE"><img src="https://img.shields.io/badge/License-Apache%202.0-D02F14?logo=apache&amp;logoColor=white" alt="Giấy phép Apache 2.0"></a>
</p>

<p align="center">
  <a href="https://nodejs.org/"><img src="https://img.shields.io/badge/Node.js-20%2B-141F40?logo=nodedotjs&amp;logoColor=white" alt="Node.js 20+"></a>
  <a href="https://vivut.org/"><img src="https://img.shields.io/badge/Tr%C3%ACnh%20duy%E1%BB%87t-WebAssembly-141F40?logo=webassembly&amp;logoColor=white" alt="Trình duyệt: WebAssembly"></a>
  <a href="https://github.com/toantranct/vivut-tts/blob/main/js/package.json"><img src="https://img.shields.io/badge/G%C3%B3i%20ph%E1%BB%A5%20thu%E1%BB%99c-0-141F40" alt="Không phụ thuộc gói nào"></a>
  <a href="https://github.com/toantranct/vivut-tts/blob/main/js/src/sizes.js"><img src="https://img.shields.io/badge/Trang%20web%20t%E1%BA%A3i-1%2C3%20MB-141F40" alt="Trang web tải 1,3 MB"></a>
</p>

ViVút chuyển văn bản tiếng Việt thành giọng nói trong trình duyệt, Node.js, Deno, Bun và Cloudflare Workers. Model nằm sẵn trong gói `vivut`.
Gói không phụ thuộc gói nào khác, không cần máy chủ và khoá API.

[Nghe thử](https://vivut.org/) · [Tài liệu](https://vivut.org/docs/)

```sh
npm install vivut
```

## Trình duyệt

```js
import { ViVut } from 'vivut';

const voice = ViVut.load();
button.onclick = async () => (await voice).play('Xin chào! Hôm nay bạn thế nào?');
```

- Trình duyệt chỉ phát âm thanh sau khi người dùng bấm chuột, chạm hoặc gõ phím. Nếu `play` được gọi trước đó, âm thanh bắt đầu ở lần tương tác đầu tiên.
- Lần gọi `play` mới dừng lần đang phát. Để đọc nối tiếp nhiều văn bản, truyền tất cả trong một lần gọi:
  ``tts.play(texts.map((text) => `${text}\n`))``.
- ViVút tính toán trong một Worker nên không chặn giao diện của trang.

Vite, webpack và Next.js tự đóng gói Worker và các tệp dữ liệu. Với esbuild, chép thư mục `node_modules/vivut/src` vào trang web và truyền đường dẫn của
thư mục đó: `ViVut.load({ baseUrl: '/vivut/' })`.

Khi không dùng công cụ build:

```html
<script src="https://cdn.jsdelivr.net/npm/vivut@1"></script>
<script>
  const voice = ViVut.load();
  document.onclick = async () => (await voice).play('Xin chào!');
</script>
```

## Node.js, Deno, Bun

```js
import { writeFile } from 'node:fs/promises';
import { ViVut } from 'vivut';

const tts = await ViVut.load();
const audio = await tts.speak('Đơn hàng 1234 sẽ được giao ngày 25/12.', { voice: 'duc-tri' });
await writeFile('don-hang.wav', audio.toWav('bytes'));
```

Tạo một đối tượng `tts` và dùng chung cho cả chương trình, kể cả khi xử lý nhiều yêu cầu cùng lúc.

## Dòng lệnh và trợ lý AI

```sh
npx vivut "Xin chào!"                              # phát ra loa
npx vivut "Xin chào!" -o chao.wav --voice adam     # ghi ra tệp WAV
```

Lệnh `npx -y vivut mcp` chạy MCP server cho Claude Code, Codex, Cursor, VS Code và các trợ lý khác. Cách cài MCP server và skill:
[Dùng với trợ lý AI](https://vivut.org/docs/ai/).

## Streaming từ LLM

Truyền nguyên stream của thư viện vào `stream` hoặc `play`. ViVút tạo âm thanh trong khi mô hình ngôn ngữ (LLM) đang trả lời, với ngữ điệu như khi đọc cả câu.

```js
const stream = await openai.chat.completions.create({ model, messages, stream: true });
for await (const chunk of tts.stream(stream)) send(chunk);   // Float32Array, 24.000 mẫu mỗi giây
```

| Nguồn | Truyền vào |
|---|---|
| OpenAI (Chat Completions, Responses), Anthropic, Gemini (Interactions, `generateContentStream`), Ollama, LangChain, LangGraph | Stream của thư viện |
| Vercel AI SDK | Kết quả của `streamText`. Không truyền riêng `textStream`, vì `textStream` không báo lỗi |
| Máy chủ của bạn | Kết quả của `fetch`: văn bản thường, server-sent events hoặc JSON Lines |
| Nguồn khác | Mọi iterable trả về chuỗi |

```js
tts.play(fetch('/api/chat', { method: 'POST', body: question }));   // không cần await
```

Trong stream, ViVút bỏ qua ký hiệu Markdown, khối mã, URL và emoji. Gọi `stop()` hoặc thoát khỏi vòng lặp cũng đóng yêu cầu tới LLM. Khi LLM báo lỗi trong
stream, chương trình nhận được lỗi đó.

Chương trình đầy đủ cho từng thư viện và hai trang web mẫu nằm trong [examples/js](https://github.com/toantranct/vivut-tts/tree/main/examples/js).

## Tham số

Dùng cho `speak`, `stream` và `play`:

| Tham số | Mô tả |
|---|---|
| `voice` | `mai-anh` (nữ, miền Bắc, mặc định), `duc-tri` (nam, miền Bắc), `kim-thanh` (nữ, miền Nam), `adam` (nam, miền Nam) |
| `speed` | Tốc độ đọc, từ 0,5 đến 2. Mặc định 1 |
| `pitch` | Cao độ, từ -10 đến 10 nửa cung. Mặc định 0 |
| `phrasing` | Mức thêm khoảng nghỉ ngắn vào câu dài, từ 0 (tắt) đến 1. Mặc định là mức riêng của từng giọng |
| `signal` | `AbortSignal` để dừng |
| `mood` | Cảm xúc, tính năng thử nghiệm. Danh sách nằm trong `moods` của `tts.voices` |
| `destination` | Chỉ dùng cho `play`: `AudioNode` nhận âm thanh thay cho loa |
| `onChunk` | Chỉ dùng cho `play`: hàm được gọi với từng phần âm thanh trước khi phát |

Thẻ trong văn bản: `[cười]`, `[thở dài]`, `[hắng giọng]`, `[hít thở]` và khoảng nghỉ `[nghỉ 2s]`, `[nghỉ 300ms]`.

```js
const playing = tts.play(text);
await playing.started;      // bắt đầu phát
playing.currentTime;        // số giây đã phát
playing.stop();             // dừng phát
await playing.finished;     // true: đã phát hết, false: bị dừng trước đó. Mọi lỗi được chuyển tới đây

audio.samples;              // Float32Array từ -1 đến 1
audio.duration;             // thời lượng, tính bằng giây
audio.words;                // [..., { text: 'ngày', start: 2.41, end: 2.65 }, { text: '25/12.', start: 2.66, end: 4.1 }]
Int16Array.from(audio.samples, (x) => 32767 * x);   // PCM 16 bit, dùng cho tổng đài và card âm thanh

await normalize('Giá 1,5tr/tháng');   // văn bản sau khi chuẩn hoá
```

Danh sách đầy đủ: [Tham chiếu API](https://vivut.org/docs/reference/#javascript).

## ViVút Pro

Model lớn hơn, giọng sinh động hơn, đọc được tiếng Việt lẫn tiếng Anh trong cùng một văn bản:

```js
const tts = await ViVut.load({ edition: 'pro' });
tts.play('[vui] Chiều nay team mình có meeting, see you at 5 pm!', { voice: 'gia-huy' });
```

Cách dùng còn lại giống hệt: `speak`, `stream`, `play`, luồng chữ từ LLM, các thẻ và các tham số ở trên. Điểm khác:

| Tham số | Mô tả |
|---|---|
| `voice` | `bao-trang` (nữ, miền Bắc, mặc định), `tien-dat` (nam, miền Bắc), `kim-oanh` (nữ, miền Nam), `gia-huy` (nam, miền Nam) |
| `seed` | Số nguyên. Trên cùng một thiết bị, cùng văn bản, tham số và seed thì luôn đọc y như nhau, nếu đưa cả văn bản một lần chứ không từng phần. Không có thì mỗi lần đọc một khác |
| `pace` | Giọng tự đọc nhanh hay chậm, từ -3 đến 3. Mặc định 0. Còn `speed` kéo giãn những gì đã đọc |
| `liveliness` | Giọng lên xuống nhiều hay ít, từ -3 đến 3. Mặc định 0 |
| `strength` | Độ đậm của `mood`, từ 0 (không có) đến 1,5. Mặc định 1 |
| `phrasing` | Tỉ lệ khoảng nghỉ không có dấu phẩy được giữ lại, từ 0 đến 1 (mặc định) |

- **Xem cách đọc:** `await normalize(text, { edition: 'pro' })` viết các con số trong câu tiếng Anh thành chữ tiếng Anh.
- **Dòng lệnh và trợ lý AI:** `npx vivut "Họp lúc 3h, see you there!" --edition pro` và `npx -y vivut mcp --edition pro`. Với lệnh thứ hai, trợ lý đọc được cả tiếng Anh.
- **Tệp:** gói chỉ chứa mã. Model nặng 5,9 MB, được tải từ Hugging Face ở lần dùng đầu tiên, kiểm tra rồi giữ lại trong bộ nhớ đệm của trình duyệt hoặc, trên máy chủ, trong
  thư mục đệm của người dùng (chọn nơi khác bằng `VIVUT_CACHE`). Âm thanh cho các thẻ nặng 0,19 MB mỗi giọng. Muốn tự phục vụ các tệp thì dùng `baseUrl` và đặt chúng vào thư mục `pro` ở đó; tệp nào không có sẽ được lấy từ Hugging Face.
- **Không có WebAssembly SIMD:** ViVút Pro không chạy bằng JavaScript thuần. Khi đó `load` báo lỗi trước khi tải, với `code` là `'NO_SIMD'`; hãy dùng bản nhẹ.

## Môi trường và cấu hình

| Môi trường | Phiên bản |
|---|---|
| Trình duyệt | Chrome và Edge 93, Firefox 114, Safari 16.4 trở lên, xác định theo các tính năng mà mã nguồn sử dụng |
| Node.js | 20 trở lên |
| Đã thử (tháng 12/2026) | Chrome, Node.js 20, 22, 24, Deno 2.9, Bun 1.5, `workerd` của Cloudflare, Vite 5 đến 8, webpack 5, Next.js 16, Firefox 162 trên Linux và Safari trên macOS (máy của GitHub), Chrome trên điện thoại Android (vivo X200 Pro mini), iPhone |

- **Tải model:** `load()` tải 1,3 MB, gồm `model.bin`, `voices.bin` và `text.bin`. `onProgress({ loaded, total })` cho biết tiến độ. Âm thanh cho các thẻ như
  `[cười]` nặng 0,14 MB mỗi giọng, chỉ tải khi văn bản có thẻ.
- **Tốc độ:** tạo một giây âm thanh mất khoảng 0,006 giây trên một luồng CPU (máy `ubuntu-latest` của GitHub, Intel Xeon 6973P-C, Node.js 24, tháng 12/2026). Trong trình duyệt thật trên máy Linux của GitHub, Chrome 159 tạo âm thanh nhanh gấp 180 lần thời gian thực, Firefox 162 gấp 173 lần, Safari 27 trên máy Mac ảo (M1) gấp 64 lần; từ lúc bấm đến lúc có tiếng mất 0,12 đến 0,13 giây.
- **Không có WebAssembly SIMD:** ViVút chuyển sang JavaScript thuần, chậm hơn từ mười lần trở lên. `tts.engine` cho biết cách tính toán đang dùng.
- **Content-Security-Policy:** cần `script-src 'self' 'wasm-unsafe-eval'; worker-src 'self'; connect-src 'self'`. Nếu lấy gói từ CDN thì `worker-src` cần thêm `blob:`, nếu không giọng nói sẽ chạy trong luồng của trang. ViVút Pro cần thêm `https://huggingface.co https://*.hf.co` trong `connect-src`, trừ khi bạn tự phục vụ các tệp của nó.
- **Next.js trên máy chủ, khi build bằng `--webpack`:** trong `next.config.mjs`, đặt `serverExternalPackages: ['vivut']` và
  `outputFileTracingIncludes: { '/**': ['./node_modules/vivut/src/*.bin'] }`. Turbopack không cần cấu hình.
- **Nuxt, trong server route:** bản build không kèm các tệp dữ liệu. Trong `nuxt.config.ts`, đặt
  ``nitro: { externals: { traceInclude: ['model', 'voices', 'text', 'sounds-mai-anh', 'sounds-duc-tri', 'sounds-kim-thanh', 'sounds-adam'].map((name) => `node_modules/vivut/src/${name}.bin`) } }``. Đã thử với Nuxt 4.7.
- **Cloudflare Workers:** import như bình thường. Nạp model tốn hơn 10 ms CPU của gói miễn phí.
- **iPhone ở chế độ im lặng:** Safari tắt tiếng Web Audio, API mà ViVút dùng để phát âm thanh. Từ iOS 17, trang không dùng micro có thể đặt
  `if (navigator.audioSession) navigator.audioSession.type = 'playback'` để vẫn phát được. Trang có dùng micro thì không đặt, vì việc ghi âm sẽ dừng lại.

## Giới hạn và giấy phép

Bản nhẹ chỉ đọc tiếng Việt. Từ tiếng Anh trong câu tiếng Việt được đọc gần đúng. ViVút Pro đọc được cả câu tiếng Anh.

Đây là giọng tổng hợp. Không dùng để mạo danh hoặc lừa đảo.

Giấy phép Apache 2.0, áp dụng cho cả các tệp dữ liệu trong gói. Xem tệp `NOTICE`.

OpenAI, Google Cloud và Gemini là nhãn hiệu của chủ sở hữu tương ứng. ViVút không liên kết với các công ty này.
