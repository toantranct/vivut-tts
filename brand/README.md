# Diện mạo của ViVút

[English](README.en.md)

"Vi vút" là tiếng gió, tiếng sáo diều. Khi giọng đọc nói hai tiếng này, cao độ hạ xuống rồi vút lên
([đo](source/melody-name.svg) ngày 24/12/2026, giọng Đức Trí). Mọi thứ ở đây đều đi ra từ đường nét đó: mỗi nét là một thanh điệu,
dày ở chỗ nói to, mảnh ở hai đầu.

## Logo

Chữ cái đầu ghép từ hai dấu: dấu huyền đi xuống, dấu sắc đi lên. Dấu sắc trên chữ "ú" chính là nét đi lên ấy, thu nhỏ lại.

| File | Dùng cho |
|---|---|
| `logo.svg`, `logo-dark.svg` | tên, trên nền sáng và nền tối |
| `logo-inline.svg` | như trên, để nhúng vào trang: lấy màu của chữ và `--voice` |
| `mark.svg`, `mark-dark.svg`, `mark-mono.svg` | riêng biểu tượng; file cuối lấy màu của chữ |
| `favicon.svg`, `favicon.ico`, `apple-touch-icon.png`, `icon-*.png` | thẻ trình duyệt, điện thoại, ứng dụng đã cài |
| `share-vi.png`, `share-en.png` | hình khi chia sẻ liên kết, 1200 x 630 |
| `readme-header.svg`, `readme-header-dark.svg` | đầu trang README |

Khi chiều cao dưới 20 px, dùng biểu tượng thay cho tên. Chừa khoảng trống quanh logo ít nhất bằng bề ngang chữ "u". Trên ảnh chụp và
nền màu, dùng một màu: trắng hoặc chàm.

## Màu

Mực chàm trên nền trắng mây, và một màu mạnh duy nhất là màu son. Màu son thuộc về giọng đọc: nét vẽ khi đang nói, nút bấm để nghe,
và các liên kết. Mọi giá trị nằm trong [tokens.css](tokens.css), cho nền sáng và nền tối.

| Tên | Sáng | Tối | Dùng cho | Tương phản thấp nhất, sáng / tối |
|---|---|---|---|---|
| `--paper` | `#f8fafd` | `#0d142c` | nền trang | |
| `--card` | `#ffffff` | `#151e38` | khối nổi, ô nhập | |
| `--sunken` | `#ebf2f7` | `#080e22` | mã nguồn, rãnh trượt | |
| `--ink` | `#141f40` | `#ecf1f5` | chữ, biểu tượng, mục đang chọn | 14,29 / 13,45 |
| `--ink-soft` | `#46536c` | `#b8c2d1` | chữ phụ | 6,84 / 8,50 |
| `--ink-faint` | `#5c687e` | `#95a2b7` | chú thích | 4,97 / 5,92 |
| `--voice` | `#d02f14` | `#fb784f` | giọng đọc, liên kết, nút chính | 4,53 / 5,75 |
| `--on-voice` | `#ffffff` | `#0d142c` | chữ trên nút chính | 5,12 / 6,85 |
| `--ok`, `--warn`, `--bad` | `#1a763f` `#8c5f0e` `#b51446` | `#71d790` `#f5c25f` `#fc899d` | trạng thái, luôn kèm chữ hoặc biểu tượng | 4,94 / 6,70 |
| `--control` | `#758193` | `#72819c` | viền ô nhập | 3,49 / 3,89 |

Độ tương phản là giá trị thấp nhất trên bốn nền `--paper`, `--card`, `--sunken`, `--voice-soft` (WCAG 2.2 mức AA cần 4,5 cho chữ và 3
cho viền). Lệnh `python brand/tools/build.py --check` đo mọi cặp màu và báo lỗi khi có cặp không đạt.

## Chữ

| | Bộ chữ | Độ đậm | File |
|---|---|---|---|
| Tiêu đề và nội dung | Be Vietnam Pro, của Lâm Bảo, Tony Le và ViệtAnh Nguyễn | 400, 600 | 23 + 13 KB |
| Mã nguồn | JetBrains Mono | 400 | 9 KB |

Cả hai có đủ chữ tiếng Việt và dùng giấy phép mở SIL Open Font License 1.1; file trong `fonts/` đã được cắt gọn còn chữ Latin và tiếng
Việt. Tiêu đề đậm 600, chữ hơi sát nhau (`--tracking-tight`). Chữ Việt có khi mang hai dấu ở trên và một dấu ở dưới: từ độ cao dòng
1,245 trở lên, chữ thường của bộ chữ này không bao giờ chạm nhau, nên không xếp khít hơn `--leading-tight` (1,25). Nội dung dùng 1,65.

## Khoảng cách, góc bo, chuyển động

Khoảng cách tăng theo bước 4 px (`--space-1` đến `--space-9`), ít thứ và nhiều khoảng thở. Góc bo: 6 px cho phần nhỏ, 10 px cho ô nhập
và mã nguồn, 18 px cho khối lớn, tròn hẳn cho nút bấm.

Chuyển động giống cánh diều: cất lên ngay, đậu xuống êm. Mọi thứ đi vào theo hướng của dấu sắc, từ phía dưới bên trái (`--lift-x`,
`--lift-y`, `--ease-lift`), trong 220 ms; bấm nút thì đáp lại trong 120 ms. Chỉ giọng đọc được chuyển động lâu hơn, và chỉ khi đang có
tiếng. Khi giọng đọc nói tên mình, hai nét của logo có thể được viết ra đúng bằng thời gian ấy, 0,36 giây. Ai chọn "giảm chuyển động"
thì mọi thứ đứng yên.

## Cần tránh

1. Không cắt ngang tên, không hiện từng chữ cái, không bỏ dấu: "Vú" là một từ khác, còn "ViVut" chỉ dùng trong mã nguồn.
2. Không thêm màu mạnh thứ hai, không chuyển màu, không dùng hình quen thuộc của giọng nói (micro, robot, cột âm lượng, tia chớp).
3. Không để thứ gì chuyển động chỉ để trang trí, và không xếp tiêu đề tiếng Việt khít tới mức dấu chạm dòng trên.

## Tạo lại các file

    python -m pip install fonttools brotli pillow
    python brand/tools/build.py

Bản vẽ gốc nằm trong `source/`; mọi file khác được tạo ra từ đó và từ `tokens.css`.
`node brand/tools/melody.mjs` đo lại cao độ, `python brand/tools/fonts.py` cắt lại bộ chữ. Các chữ i, V, u, t trong logo được vẽ lại
theo Be Vietnam Pro.
