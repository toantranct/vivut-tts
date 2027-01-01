---
title: Chuẩn hoá văn bản
description: Cách ViVút đọc số, số tiền, ngày giờ, số điện thoại, đơn vị, địa chỉ, chữ viết tắt và tin nhắn tiếng Việt. Xem trước và sửa cách đọc.
---
# Chuẩn hoá văn bản

Trước khi đọc, ViVút đổi số, ngày giờ, đơn vị, địa chỉ và chữ viết tắt trong văn bản thành lời. Bước này chạy tự động, không cần xử lý văn bản trước.

Cột "Đọc" trong các bảng dưới đây là kết quả của gói `vivut`, được tạo tự động khi dựng trang.

## Số, số tiền, số điện thoại {#numbers}

{{reads:
Căn hộ 68m2 giá 3,45 tỷ, trả trước 30%.
Còn lại góp 18,5tr/tháng.
Tổng cộng 1.250.000đ, đã gồm VAT 8%.
Tỷ số trận chung kết là 2-1.
3/4 số học sinh đi xe buýt.
Gọi 0912 345 678 hoặc 1900 1234.
}}

## Ngày giờ {#dates}

{{reads:
Chuyến tàu SE3 khởi hành lúc 19h30 ngày 24/12/2026.
Hẹn 7h30 T2 ngày 25/12 tại Q.1.
Quầy mở cửa từ 8h-11h30, nghỉ CN.
Thế kỷ XXI bắt đầu từ năm 2001.
}}

## Đơn vị, địa chỉ, chữ viết tắt {#units}

{{reads:
Xe chạy 100km/h, tốn 6,5l/100km.
Nhiệt độ 37,5°C, độ ẩm 80-85%.
Giao tới 125/3 Nguyễn Trãi, P.2, Q.5, TP.HCM.
GS.TS Nguyễn Văn An, ĐH Bách khoa HN.
UBND phường nhận hồ sơ, xem HSD và MST trên giấy.
}}

## Tin nhắn, địa chỉ web, Markdown {#messages}

{{reads:
Mk k ăn cay đc, vs lại h cũng trễ r.
Xem thêm tại vivut.org hoặc email contact@vivut.org.
**Lưu ý:** mang theo CCCD 😀
}}

## Xem trước và sửa cách đọc {#preview}

Hàm `normalize` trả về văn bản sau khi chuẩn hoá, không tạo âm thanh:

{{tabs:Python=normalize.py|JavaScript=normalize.js|REST=normalize.sh}}

Một số cách viết có nhiều cách đọc. Ví dụ, `15/3` có thể là ngày 15 tháng 3 hoặc là số nhà. ViVút chọn cách đọc theo các từ xung quanh.

Khi kết quả không đúng ý, viết phần đó thành lời trong văn bản đầu vào, ví dụ `ngày mười lăm tháng ba`. Phần đã viết thành lời được giữ nguyên.

Với [ViVút Pro](/docs/pro/), số trong câu tiếng Anh được đọc bằng tiếng Anh. Để xem trước, dùng `normalize(text, edition="pro")` trong Python hoặc `normalize(text, { edition: "pro" })` trong JavaScript.

## Độ chính xác {#score}

ViVút đọc đúng mọi từ của {{n.text.right}}/{{n.text.of}} câu kiểm tra ({{n.text.percent}}%). Dự án tự soạn bộ câu này. Quy tắc của ViVút đã được sửa theo {{n.text.development}} câu cùng loại, còn các chương trình khác chưa từng thấy chúng, nên kết quả có lợi cho ViVút.

Điều kiện đo và kết quả của các chương trình khác nằm ở trang [Kết quả đo](/docs/measurements/#text).

Bộ câu kiểm tra và chương trình chấm điểm nằm trong thư mục [benchmarks/text]({{repository}}/blob/main/benchmarks/text/README.vi.md).

## Báo lỗi đọc sai {#report}

Gửi câu bị đọc sai qua [mẫu báo lỗi trên GitHub]({{repository}}/issues/new?template=misreading.yml), gồm nguyên văn cả câu, phần nghe được và cách đọc đúng.
