---
title: Tham chiếu API Python và JavaScript
short: Tham chiếu API
description: Danh sách hàm, tham số, giá trị trả về, thẻ trong văn bản và lỗi của gói vivut cho Python và JavaScript.
---
# Tham chiếu API Python và JavaScript

Trang này liệt kê các hàm, tham số và thẻ của gói `vivut`. Tham số cùng tên có cùng ý nghĩa trong Python và JavaScript. Máy chủ có trang riêng: [REST API](/docs/rest/).

## Tham số đọc văn bản {#options}

Dùng cho `speak`, `stream`, `astream` (Python) và `play` (JavaScript).

| Tham số | Giá trị | Mô tả |
|---|---|---|
| `text` | chuỗi hoặc stream | Văn bản cần đọc. Nhận chuỗi, iterable trả về chuỗi, [stream của LLM](/docs/streaming/) và, trong JavaScript, kết quả của `fetch` hoặc một Promise trả về các giá trị trên |
| `voice` | `mai-anh`, `duc-tri`, `kim-thanh`, `adam`; với ViVút Pro: `bao-trang`, `tien-dat`, `kim-oanh`, `gia-huy` | Giọng đọc. Cũng nhận tên đầy đủ như `"Mai Anh"` hoặc một phần tử của `tts.voices` |
| `speed` | 0,5 đến 2 | Tốc độ đọc. Mặc định 1 |
| `pitch` | -10 đến 10 | Cao độ, tính bằng nửa cung. Mặc định 0 |
| `phrasing` | 0 đến 1 | Mức thêm khoảng nghỉ ngắn vào câu dài, ở vị trí không có dấu câu. 0 là tắt. Mặc định là mức riêng của từng giọng, với ViVút Pro là 1 |
| `breaths` | `True`, `False` | Thêm tiếng hít thở vào một số khoảng nghỉ. Mặc định `False`. Chỉ có trong Python |
| `signal` | `AbortSignal` | Dừng đọc khi có tín hiệu. Chỉ có trong JavaScript |
| `mood` | xem [Cảm xúc](/docs/voices/#moods) | Cảm xúc, tính năng thử nghiệm |
| `strength` | 0 đến 1,5 | Mức độ của cảm xúc. Mặc định 1. Trong JavaScript chỉ có với ViVút Pro |
| `seed` | số nguyên từ 0 | Cùng một số thì đọc y như nhau, không có thì [mỗi lần đọc một khác](/docs/pro/#seed). Chỉ có với ViVút Pro |
| `pace` | -3 đến 3 | Giọng tự đọc nhanh hay chậm. Mặc định 0. Chỉ có với ViVút Pro |
| `liveliness` | -3 đến 3 | Giọng lên xuống nhiều hay ít. Mặc định 0. Chỉ có với ViVút Pro |

## Python {#python}

### Khởi tạo ViVut {#python-init}

`ViVut(voice, *, edition, model, threads)` tạo đối tượng dùng chung cho cả chương trình. Mọi tham số đều không bắt buộc. `edition`, `model` và `threads` phải được truyền theo tên, ví dụ `ViVut("adam", threads=4)`.

| Tham số | Mô tả |
|---|---|
| `voice` | Giọng mặc định |
| `edition` | `"light"` là bản nhẹ, mặc định. `"pro"` là [ViVút Pro](/docs/pro/) |
| `model` | Thư mục chứa model khác, hoặc model của ViVút Pro [trên máy không có mạng](/docs/pro/#offline) |
| `threads` | Số luồng CPU cho mỗi văn bản. Mặc định 1, tối đa bằng số nhân mà chương trình được dùng |

### Phương thức và thuộc tính {#python-methods}

| Tên | Mô tả |
|---|---|
| `tts.speak(text, …)` | Tạo toàn bộ âm thanh, trả về một `Audio` |
| `tts.stream(text, …)` | Tạo âm thanh từng phần, trả về lần lượt các mảng NumPy `float32` |
| `tts.astream(text, …)` | Như `stream`, dùng với asyncio. `text` có thể là nguồn bất đồng bộ |
| `tts.live(…)` | Dùng khi làm trợ lý thoại. Đưa văn bản vào bằng `feed`, `finish`, `pause`. `heard` cho biết phần đã nghe, `words` cho biết thời điểm của từng từ |
| `tts.voices` | Danh sách giọng. Mỗi giọng là một `Voice` gồm `id`, `name`, `gender`, `region`, `moods` |
| `tts.voice` | Giọng mặc định |
| `tts.edition` | Phiên bản đang dùng, `"light"` hoặc `"pro"` |
| `tts.sample_rate` | Tần số lấy mẫu, luôn là 24000 |
| `normalize(text, edition)` | Hàm của gói `vivut`, trả về văn bản sau khi chuẩn hoá. Với `edition="pro"`, số trong câu tiếng Anh được viết thành chữ tiếng Anh |

### Audio {#python-audio}

| Tên | Mô tả |
|---|---|
| `samples` | Mảng `float32` từ -1 đến 1, một kênh |
| `sample_rate`, `duration` | Tần số lấy mẫu và thời lượng tính bằng giây |
| `words` | Danh sách `Word` gồm `text`, `start`, `end`, tính bằng giây |
| `save(path)` | Ghi tệp, chọn định dạng theo đuôi: `.wav`, `.pcm`, phụ đề `.srt` và `.vtt`. Khi đã cài `vivut[audio]`, có thêm `.mp3`, `.flac`, `.ogg`, `.opus` |
| `to_bytes(format)` | Trả về nội dung tệp âm thanh, ví dụ `to_bytes("mp3")` |
| `play()` | Phát ra loa và chờ đến khi phát xong |

## JavaScript {#javascript}

### ViVut.load {#javascript-load}

`await ViVut.load({ voice, edition, baseUrl, worker, onProgress })` tải model và trả về đối tượng dùng chung cho cả trang. Mọi tuỳ chọn đều không bắt buộc.

| Tuỳ chọn | Mô tả |
|---|---|
| `voice` | Giọng mặc định |
| `edition` | `"light"` là bản nhẹ, mặc định. `"pro"` là [ViVút Pro](/docs/pro/#javascript) |
| `baseUrl` | Thư mục chứa các tệp dữ liệu, dùng khi chúng không nằm cạnh mã của gói |
| `worker` | `false` để tính toán trong luồng chính của trang. Mặc định dùng Worker trong trình duyệt |
| `onProgress` | Hàm theo dõi tiến độ tải, nhận `loaded` và `total` tính bằng byte |

### Phương thức và thuộc tính {#javascript-methods}

| Tên | Mô tả |
|---|---|
| `await tts.speak(text, options)` | Tạo toàn bộ âm thanh, trả về một `Audio` |
| `tts.stream(text, options)` | Tạo âm thanh từng phần, đọc bằng `for await`. Mỗi phần là một `Float32Array` có thêm `words` và `work` (thời gian xử lý, tính bằng ms). Gọi `stop()` để dừng |
| `tts.play(text, options)` | Phát ra loa, chỉ có trong trình duyệt. Lần gọi mới dừng lần đang phát. Để đọc nối tiếp nhiều văn bản, truyền một danh sách, mỗi văn bản kết thúc bằng `\n` |
| `tts.voices` | Danh sách giọng, gồm `id`, `name`, `gender`, `region`, `moods` |
| `tts.edition` | Phiên bản đang dùng, `"light"` hoặc `"pro"` |
| `tts.sampleRate` | Tần số lấy mẫu, luôn là 24000 |
| `tts.engine` | Cách tính toán đang dùng: `relaxed-simd`, `simd`, hoặc `javascript` khi không có WebAssembly |
| `tts.close()` | Giải phóng bộ nhớ. Sau đó không dùng đối tượng này được nữa |
| `await normalize(text, { edition })` | Hàm của gói `vivut`, trả về văn bản sau khi chuẩn hoá. `edition` như trong Python |

### play {#play}

`play` nhận thêm hai tuỳ chọn:

| Tuỳ chọn | Mô tả |
|---|---|
| `destination` | `AudioNode` nhận âm thanh thay cho loa, dùng để thêm hiệu ứng |
| `onChunk` | Hàm được gọi với từng phần âm thanh trước khi phát |

và trả về một đối tượng:

| Tên | Mô tả |
|---|---|
| `started` | Promise hoàn tất khi bắt đầu phát |
| `finished` | Promise trả về `true` khi đã phát hết, `false` khi bị dừng trước đó bằng `stop()` hoặc bởi một lần gọi `play` khác. Mọi lỗi được chuyển tới đây |
| `currentTime` | Số giây đã phát |
| `words` | Các từ đã có âm thanh, kèm thời điểm bắt đầu và kết thúc |
| `stop()` | Dừng phát |

### Audio {#javascript-audio}

| Tên | Mô tả |
|---|---|
| `samples`, `sampleRate`, `duration`, `words` | Như trong Python |
| `toWav()` | Trả về tệp WAV: `Blob` trong trình duyệt, `Uint8Array` ở môi trường khác |

## Thẻ trong văn bản {#tags}

| Thẻ | Mô tả |
|---|---|
| `[cười]`, `[cười nhẹ]`, `[cười to]` | Tiếng cười |
| `[thở dài]`, `[hắng giọng]`, `[hít thở]` | Tiếng thở dài, tiếng hắng giọng, tiếng hít thở |
| `[nghỉ 2s]`, `[nghỉ 300ms]` | Khoảng nghỉ đúng thời gian đã ghi, tối đa 10 giây. Cũng viết được là `[pause 2s]` |
| `[nghỉ]` | Khoảng nghỉ 0,8 giây |
| `[vui]`, `[buồn]`, `[bình thường]`… | Cảm xúc (thử nghiệm), có tác dụng đến thẻ cảm xúc tiếp theo hoặc hết đoạn văn |

## Lỗi {#errors}

| Python | JavaScript | Nguyên nhân |
|---|---|---|
| `ValueError` | `RangeError` | Giọng không tồn tại hoặc giá trị nằm ngoài khoảng cho phép. Nội dung lỗi ghi rõ các giá trị hợp lệ |
| `TypeError` | `TypeError` | Sai tên tham số, hoặc `text` không phải văn bản |
| `RuntimeError` | `Error` | LLM báo lỗi trong stream, ví dụ khi quá tải. Trong Python, cũng xuất hiện khi máy không phát được âm thanh |
| `ConnectionError` | `Error` | Không tải được model của ViVút Pro |
| không có | `Error` có `code` là `NO_SIMD` | ViVút Pro [không chạy được](/docs/pro/#simd) vì không có WebAssembly SIMD |
| `PermissionError` | không có | Tệp cần ghi đang được chương trình khác mở |
| lỗi gốc | lỗi gốc | Nguồn văn bản bị lỗi, ví dụ mất kết nối. ViVút đọc hết phần văn bản đã nhận rồi mới báo lỗi |

Lỗi tham số được báo trước khi tạo âm thanh. Với `play`, mọi lỗi được chuyển tới `finished`.
