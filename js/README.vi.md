# ViVút cho JavaScript

ViVút chuyển văn bản tiếng Việt thành giọng nói trong trình duyệt, Node.js, Deno, Bun và Cloudflare Workers. Model nằm sẵn trong gói `vivut`.
Gói không phụ thuộc gói nào khác, không cần máy chủ và khoá API.

[Nghe thử](https://vivut.org/) · [Tài liệu](https://vivut.org/docs/) · [English](README.md)

```sh
npm install vivut
```

## Trình duyệt

```js
import { ViVut } from 'vivut';

const tts = await ViVut.load();
button.onclick = () => tts.play('Xin chào! Hôm nay bạn thế nào?');
```

- Trình duyệt chỉ phát âm thanh sau khi người dùng bấm chuột, chạm hoặc gõ phím. Nếu `play` được gọi trước đó, âm thanh bắt đầu ở lần tương tác đầu tiên.
- Lần gọi `play` mới dừng lần đang phát. Để đọc nối tiếp, chờ lần trước phát xong: `await tts.play(text).finished`.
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

## Streaming từ LLM

Truyền nguyên stream của thư viện vào `stream` hoặc `play`. ViVút tạo âm thanh trong khi mô hình ngôn ngữ (LLM) đang trả lời, với ngữ điệu như khi đọc cả câu.

```js
const stream = await openai.chat.completions.create({ model, messages, stream: true });
for await (const chunk of tts.stream(stream)) send(chunk);   // Float32Array, 24.000 mẫu mỗi giây
```

| Nguồn | Truyền vào |
|---|---|
| OpenAI (Chat Completions, Responses), Anthropic, Gemini (Interactions, `generateContentStream`), Ollama, LangChain | Stream của thư viện |
| Vercel AI SDK | Kết quả của `streamText`. Không truyền riêng `textStream`, vì `textStream` không báo lỗi |
| Máy chủ của bạn | Kết quả của `fetch`: văn bản thường, server-sent events hoặc JSON Lines |
| Nguồn khác | Mọi iterable trả về chuỗi |

```js
tts.play(await fetch('/api/chat', { method: 'POST', body: question }));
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
await playing.finished;     // phát xong, mọi lỗi được chuyển tới đây

audio.samples;              // Float32Array từ -1 đến 1
audio.duration;             // thời lượng, tính bằng giây
audio.words;                // [..., { text: 'ngày', start: 2.41, end: 2.65 }, { text: '25/12.', start: 2.66, end: 4.1 }]
Int16Array.from(audio.samples, (x) => 32767 * x);   // PCM 16 bit, dùng cho tổng đài và card âm thanh

await normalize('Giá 1,5tr/tháng');   // văn bản sau khi chuẩn hoá
```

Danh sách đầy đủ: [Tham chiếu API](https://vivut.org/docs/reference/#javascript).

## Môi trường và cấu hình

| Môi trường | Phiên bản |
|---|---|
| Trình duyệt | Chrome và Edge 93, Firefox 114, Safari 16.4 trở lên, xác định theo các tính năng mà mã nguồn sử dụng |
| Node.js | 20 trở lên |
| Đã thử (tháng 12/2026) | Chrome, Node.js 20, 22, 24, Deno 2.9, Bun 1.5, `workerd` của Cloudflare, Vite 5 đến 8, webpack 5, Next.js 16 |
| Chưa thử | Firefox, Safari, điện thoại |

- **Tải model:** `load()` tải 1,3 MB, gồm `model.bin`, `voices.bin` và `text.bin`. `onProgress({ loaded, total })` cho biết tiến độ. Âm thanh cho các thẻ như
  `[cười]` nặng 0,14 MB mỗi giọng, chỉ tải khi văn bản có thẻ.
- **Tốc độ:** tạo một giây âm thanh mất khoảng 0,01 giây trên một nhân CPU nhanh (Intel Core i7-13700F, Node.js 22, tháng 12/2026).
- **Không có WebAssembly SIMD:** ViVút chuyển sang JavaScript thuần, chậm hơn khoảng chín lần. `tts.engine` cho biết cách tính toán đang dùng.
- **Content-Security-Policy:** cần `script-src 'self' 'wasm-unsafe-eval'; worker-src 'self'; connect-src 'self'`.
- **Next.js trên máy chủ, khi build bằng `--webpack`:** trong `next.config.mjs`, đặt `serverExternalPackages: ['vivut']` và
  `outputFileTracingIncludes: { '/**': ['./node_modules/vivut/src/*.bin'] }`. Turbopack không cần cấu hình.
- **Cloudflare Workers:** import như bình thường. Nạp model tốn hơn 10 ms CPU của gói miễn phí.
- **iPhone ở chế độ im lặng:** Safari tắt tiếng Web Audio, API mà ViVút dùng để phát âm thanh. Từ iOS 17, trang không dùng micro có thể đặt
  `if (navigator.audioSession) navigator.audioSession.type = 'playback'` để vẫn phát được. Trang có dùng micro thì không đặt, vì việc ghi âm sẽ dừng lại.

## Giới hạn và giấy phép

ViVút chỉ đọc tiếng Việt, không có phiên bản tiếng Anh. Từ tiếng Anh trong câu tiếng Việt được đọc gần đúng.

Đây là giọng tổng hợp. Không dùng để mạo danh hoặc lừa đảo.

Giấy phép Apache 2.0, áp dụng cho cả các tệp dữ liệu trong gói. Xem tệp `NOTICE`.

OpenAI, Google Cloud và Gemini là nhãn hiệu của chủ sở hữu tương ứng. ViVút không liên kết với các công ty này.
