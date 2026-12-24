Cài ViVút vào dự án này và chạy thử. ViVút là thư viện Python đọc văn bản tiếng Việt thành giọng nói, chạy hoàn toàn trên máy, không cần khoá API hay GPU.

1. Đọc tài liệu trước: https://vivut.org/llms.txt và https://vivut.org/docs/start.md
   Nếu không mở được, làm bước 2 trước rồi đọc phần trợ giúp có trong gói: `python -c "import vivut; help(vivut.ViVut)"`
2. Xem dự án dùng pip, uv hay poetry rồi cài gói `vivut` bằng công cụ đó (cần Python 3.10 trở lên). Nếu chưa có dự án, tạo môi trường ảo trong thư mục này.
3. Tạo tệp mới `vi_du_vivut.py`: đọc câu "Xin chào! Hôm nay là ngày 24/12." và lưu thành `chao.wav`. Không tự viết số và ngày tháng ra chữ, thư viện tự làm việc này.
4. Chạy tệp đó. Nếu có lỗi thì sửa và chạy lại.
5. Báo cho tôi đường dẫn tệp âm thanh và những gì đã thay đổi. Hỏi tôi trước khi sửa các tệp có sẵn.
