# Contributing

[Tiếng Việt](#đóng-góp)

The most useful report is **a text that is read wrongly**. Use the form "Misreading" and give the whole sentence, what you heard and how it should be read.
No programming is needed.

## Code

```
git clone https://github.com/toantranct/vivut-tts && cd vivut-tts
python -m venv .venv && . .venv/bin/activate      # Windows: .venv\Scripts\activate
pip install -e ".[dev]"
pytest tests/unit/text tests/unit/engine tests/sdk tests/server
cd js && npm test
```

- One change per pull request, with a test that fails without it.
- Text rules live in `textnorm_vi_rules.py`. A new rule must be general, and must not change any other sentence for the worse: run
  `python benchmarks/text/run.py --system vivut --part dev` before and after. Do not use the hidden part (`--part test`) while you work on the rules.
  The JavaScript tables are generated from the Python rules (`js/tools/build_text.py`).
- Sound must stay the same bit for bit unless the change is about sound. If it is, add short examples to the pull request, before and after.
- Training tests need PyTorch: `pip install -e ".[train]"`.
- Plain, short comments in English that say why. No new dependency without a good reason.

By sending a change you agree that it is published under the Apache License 2.0. Please do not send recordings of people without their written consent,
or data whose licence does not allow it.

## Đóng góp

Báo cáo có ích nhất là **câu bị đọc sai**. Chọn mẫu "Đọc sai", ghi nguyên văn cả câu, phần nghe được và cách đọc đúng. Không cần biết lập trình.
Có thể viết báo lỗi và thảo luận bằng tiếng Việt.

Khi gửi mã:

- Mỗi pull request chỉ có một thay đổi, kèm bài kiểm tra thất bại khi không có thay đổi đó.
- Quy tắc đọc văn bản phải tổng quát, không sửa riêng cho một câu. Chạy `python benchmarks/text/run.py --system vivut --part dev` trước và sau khi sửa.
  Không dùng phần giữ kín (`--part test`) khi đang sửa quy tắc.
- Nếu thay đổi không liên quan đến âm thanh, âm thanh phải giữ nguyên từng bit. Nếu có, gửi kèm vài đoạn mẫu trước và sau.
- Không thêm thư viện phụ thuộc khi không có lý do rõ ràng.

Mã được gửi sẽ phát hành theo giấy phép Apache 2.0. Không gửi bản ghi âm của người khác khi chưa có sự đồng ý bằng văn bản của họ, và không gửi dữ liệu có
giấy phép không cho phép việc này.
