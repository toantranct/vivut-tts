---
title: Câu hỏi thường gặp
description: Giới hạn của ViVút và câu trả lời về ngôn ngữ, chi phí, kết nối mạng, quyền riêng tư, điện thoại, độ dài văn bản, lỗi đọc sai. Địa chỉ liên hệ.
---
# Câu hỏi thường gặp

Trang này liệt kê các giới hạn của ViVút, câu hỏi thường gặp và địa chỉ liên hệ.

## Giới hạn {#limits}

- Chỉ đọc tiếng Việt, với bốn giọng có sẵn.
- Từ và tên nước ngoài trong câu tiếng Việt được đọc gần đúng.
- Không hát, không sao chép giọng nói của người khác.
- Cảm xúc là tính năng [thử nghiệm](/docs/voices/#moods).
- Âm tiết đứng riêng khó nghe hơn khi nằm trong câu.
- Cùng một văn bản và cùng tham số luôn cho cùng một cách đọc.
- Giọng đọc kém sinh động hơn các model lớn.

## Có đọc được tiếng Anh không? {#languages}

Không. ViVút chỉ đọc tiếng Việt và không có phiên bản tiếng Anh. Từ tiếng Anh trong câu tiếng Việt được đọc gần đúng.

## Có mất phí không? {#price}

Không. ViVút dùng giấy phép Apache 2.0, cho phép sử dụng thương mại. Xem [Giấy phép](/docs/licence/).

## Có cần kết nối mạng không? {#network}

Gói Python, gói JavaScript trong Node.js và máy chủ có sẵn model, không gọi ra mạng khi chạy. Trong trình duyệt, model được tải một lần. Sau lần truy cập đầu tiên, trang vivut.org vẫn tạo được giọng nói khi không có mạng.

## Văn bản có được gửi đi đâu không? {#privacy}

Không. Âm thanh được tạo trên máy đang chạy ViVút: máy tính của bạn, trình duyệt của người dùng hoặc máy chủ của bạn. Trang vivut.org đếm lượt truy cập bằng Cloudflare Web Analytics và không dùng cookie.

## Có chạy được trên điện thoại không? {#phones}

Trình duyệt trên điện thoại từ khoảng năm 2023 có đủ tính năng cần thiết. Trên vivo X200 Pro mini bằng Chrome, ViVút nhanh gấp 219 lần thời gian thực (nút đo tốc độ, lần nhanh nhất trong 6 lần, ngày 24/12/2026). ViVút cũng đã được thử trên một iPhone và đọc bình thường. Trang [Yêu cầu hệ thống](/docs/devices/) có nút đo tốc độ trên thiết bị đang dùng. Bạn có thể gửi kết quả đo và lỗi tại [GitHub Issues]({{repository}}/issues).

## Vì sao lần phát đầu tiên chậm hơn? {#first-time}

Lần đầu, trình duyệt phải tải ViVút ({{web_mb}} MB, gồm cả mã). Từ lần sau, âm thanh bắt đầu sau vài chục mili giây. Trong chương trình của bạn, gọi `ViVut.load()` khi mở trang để model sẵn sàng trước khi cần đọc.

## Văn bản được dài tối đa bao nhiêu? {#length}

`stream` không giới hạn độ dài văn bản. `speak` giữ toàn bộ âm thanh trong bộ nhớ, khoảng 96 KB cho mỗi giây, nên với văn bản dài cần dùng `stream`.

Máy chủ mặc định nhận tối đa 4.096 ký tự mỗi yêu cầu theo API của OpenAI. Đổi giới hạn bằng [biến môi trường](/docs/server/#settings) `VIVUT_MAX_CHARS`.

## Làm gì khi văn bản bị đọc sai? {#misreading}

Dùng `normalize` để xem văn bản sau khi chuẩn hoá và viết phần đọc sai thành lời, theo hướng dẫn ở [Xem trước và sửa cách đọc](/docs/text/#preview). Gửi câu bị đọc sai qua [mẫu báo lỗi]({{repository}}/issues/new?template=misreading.yml).

## Có thêm giọng khác không? {#more-voices}

Hiện chỉ có bốn giọng. Giọng mới, nếu có, được thông báo trong [kho mã nguồn]({{repository}}).

## Liên hệ {#contact}

| Nội dung | Địa chỉ |
|---|---|
| Đọc sai, lỗi, đề xuất tính năng | [GitHub Issues]({{repository}}/issues) |
| Nội dung khác | [{{email}}](mailto:{{email}}) |
| Lỗ hổng bảo mật | [{{security}}](mailto:{{security}}). Không công bố trước khi lỗ hổng được sửa |
