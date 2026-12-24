Cài và chạy máy chủ ViVút trên máy này. ViVút đọc văn bản tiếng Việt thành giọng nói, API tương thích với OpenAI, không cần khoá API hay GPU.

1. Đọc tài liệu trước: https://vivut.org/llms.txt và https://vivut.org/docs/rest.md
   Nếu không mở được, làm bước 2 và 3 trước rồi đọc `http://127.0.0.1:8040/openapi.json`
2. Tạo môi trường ảo Python (3.10 trở lên) và cài `vivut[server]`.
3. Chạy `vivut serve` ở chế độ nền, kiểm tra bằng `GET http://127.0.0.1:8040/health`.
4. Gửi `POST http://127.0.0.1:8040/v1/audio/speech` với `model` là `vivut-1.0`, `voice` là `mai-anh`, `input` là "Xin chào! Hôm nay là ngày 24/12." và lưu kết quả thành `chao.mp3`.
5. Nếu dự án đang dùng thư viện OpenAI, chỉ cho tôi dòng `base_url` cần đổi và hỏi tôi trước khi sửa.
6. Báo cho tôi đường dẫn tệp âm thanh và cách dừng máy chủ. Không mở máy chủ ra mạng bên ngoài.
