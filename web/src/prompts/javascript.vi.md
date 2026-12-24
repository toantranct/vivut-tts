Cài ViVút vào dự án này và chạy thử. ViVút là thư viện JavaScript đọc văn bản tiếng Việt thành giọng nói ngay trong trình duyệt hoặc Node.js, không cần khoá API hay máy chủ.

1. Đọc tài liệu trước: https://vivut.org/llms.txt và https://vivut.org/docs/start.md
   Nếu không mở được, làm bước 2 trước rồi đọc `node_modules/vivut/README.md` và `node_modules/vivut/index.d.ts`
2. Xem dự án dùng npm, pnpm, yarn hay bun rồi cài gói `vivut` bằng công cụ đó.
3. Nếu dự án là trang web, tạo một trang hoặc thành phần thử nghiệm riêng có nút "Nghe", bấm vào thì đọc câu "Xin chào! Hôm nay là ngày 24/12." bằng `tts.play()`. Nếu dự án chạy trên Node.js, tạo tệp ví dụ mới dùng `tts.speak()` và lưu thành tệp WAV.
4. Chỉ gọi `await ViVut.load()` một lần cho cả chương trình.
5. Chạy thử. Nếu có lỗi thì sửa và chạy lại.
6. Báo cho tôi cách nghe và những gì đã thay đổi. Hỏi tôi trước khi sửa các tệp có sẵn.
