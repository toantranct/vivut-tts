---
title: Giọng đọc
description: Bốn giọng đọc miền Bắc và miền Nam của ViVút, tham số tốc độ và cao độ, thẻ tiếng cười và khoảng nghỉ, thời điểm của từng từ để làm phụ đề.
---
# Giọng đọc

Bản nhẹ của ViVút có bốn giọng đọc: hai giọng miền Bắc và hai giọng miền Nam. ViVút Pro có [bốn giọng khác](/docs/pro/#voices). Tốc độ và cao độ được chỉnh bằng tham số. Tiếng cười và khoảng nghỉ được thêm bằng thẻ trong văn bản.

Bấm vào các câu mẫu trên trang này để nghe.

## Danh sách giọng {#voices}

| Giá trị `voice` | Giọng | Nghe thử |
|---|---|---|
| `mai-anh` | Mai Anh, nữ, miền Bắc | [Trời hôm nay trong xanh, gió thổi nhè nhẹ.](say:mai-anh) |
| `duc-tri` | Đức Trí, nam, miền Bắc | [Trời hôm nay trong xanh, gió thổi nhè nhẹ.](say:duc-tri) |
| `kim-thanh` | Kim Thanh, nữ, miền Nam | [Trời hôm nay trong xanh, gió thổi nhè nhẹ.](say:kim-thanh) |
| `adam` | Adam, nam, miền Nam | [Trời hôm nay trong xanh, gió thổi nhè nhẹ.](say:adam) |

Giọng mặc định là `mai-anh`. Hai giọng miền Nam đọc thanh hỏi và thanh ngã giống nhau, đúng với cách phát âm miền Nam.

## Tốc độ và cao độ {#options}

Chọn giọng, tốc độ và cao độ khi gọi `speak`, `stream` hoặc `play`:

{{tabs:Python=options.py|JavaScript=options.js}}

| Tham số | Giá trị | Mô tả |
|---|---|---|
| `speed` | 0,5 đến 2 | Tốc độ đọc. Mặc định 1 |
| `pitch` | -10 đến 10 | Cao độ, tính bằng nửa cung. Mặc định 0. Chất giọng không đổi |

## Tiếng cười, tiếng thở {#sounds}

Đặt thẻ trong văn bản, tại vị trí cần chèn âm thanh. Mỗi giọng có các đoạn âm thanh riêng, được tạo bằng VieNeu-TTS v3 Turbo với cùng giọng đó.

| Thẻ | Nghe thử |
|---|---|
| `[cười]`, `[cười nhẹ]`, `[cười to]` | [[cười] Thôi, mình chịu thua bạn rồi.](say:mai-anh) |
| `[thở dài]` | [[thở dài] Lại trễ mất chuyến tàu cuối.](say:adam) |
| `[hắng giọng]` | [[hắng giọng] Xin mời cả nhà ổn định chỗ ngồi.](say:duc-tri) |
| `[hít thở]` | [[hít thở] Rồi, mình bắt đầu nhé.](say:kim-thanh) |

## Khoảng nghỉ {#pauses}

Độ dài khoảng nghỉ phụ thuộc vào dấu câu hoặc thẻ trong văn bản:

| Cách viết | Khoảng nghỉ |
|---|---|
| Dấu phẩy | Ngắn |
| Dấu chấm | Dài hơn dấu phẩy |
| Dòng trống | Dài hơn dấu chấm |
| `[nghỉ 2s]`, `[nghỉ 300ms]` | Đúng thời gian đã ghi, tối đa 10 giây |
| `[nghỉ]` | 0,8 giây |

Ví dụ: [Và người thắng cuộc là [nghỉ 1s] bạn!](say:mai-anh)

Trong câu dài, ViVút thêm khoảng nghỉ ngắn ở một số vị trí không có dấu câu. Đặt `phrasing` bằng 0 để tắt.

## Thời điểm của từng từ, phụ đề {#words}

Thuộc tính `words` của `Audio` chứa thời điểm bắt đầu và kết thúc của từng từ, tính bằng giây. Dùng dữ liệu này để làm phụ đề, tô sáng từ đang đọc hoặc xác định phần người dùng đã nghe.

{{tabs:Python=subtitles.py|JavaScript=subtitles.js}}

Từ được giữ nguyên như trong văn bản đầu vào. Ví dụ, `7h30` là một từ. Số và chữ viết tắt đứng cạnh nhau có thể được gộp làm một, ví dụ `7h30 T2` hoặc `TP. HCM`.

Gói Python ghi được phụ đề `.srt` và `.vtt`. Trong JavaScript, `playing.words` có dữ liệu ngay trong lúc phát.

## Cảm xúc (thử nghiệm) {#moods}

Cảm xúc là tính năng thử nghiệm: trong bài nghe đầu tiên, người nghe nhận đúng {{n.moods.heard}}/{{n.moods.of}} câu, tương đương đoán ngẫu nhiên. Chưa nên dùng trong sản phẩm.

Chọn cảm xúc bằng tham số `mood` hoặc bằng thẻ như `[vui]`, `[buồn]`. Danh sách cảm xúc của từng giọng nằm trong `tts.voices` và có thể thay đổi ở các phiên bản sau.
