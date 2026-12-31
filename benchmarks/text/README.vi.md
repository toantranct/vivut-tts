# Đọc văn bản tiếng Việt thành lời: bộ câu kiểm tra

[English](README.md)

"Cọc 1,5tr, giao trước 8h30 T2 nha." Trước khi giọng nói đọc được câu này, một chương trình phải đổi nó thành chữ: "cọc một triệu rưỡi, giao trước tám giờ ba mươi phút thứ hai nha". Thư mục này đo xem một chương trình
làm việc đó tốt đến đâu. Ở đây có 988 câu thuộc 27 nhóm, kèm mọi cách đọc được chấp nhận, một bộ chấm và một chương trình chạy thử cho bất kỳ bộ chuẩn hoá nào.

## Kết quả

Phần giữ kín, 351 câu, chạy lần đầu và duy nhất ngày 24/12/2026. Một câu chỉ được tính khi đúng từng chữ. Trong ngoặc là khoảng tin cậy 95%.

| Chương trình | Câu đúng | |
|---|---:|---|
| **ViVút** | **94,6%** | (91,7-96,5) |
| sea-g2p | 68,7% | (63,6-73,3) |
| ViFastTts | 43,0% | (37,9-48,2) |
| vietnormalizer | 33,0% | (28,3-38,1) |
| underthesea | 11,4% | (8,5-15,1) |
| Để nguyên | 10,3% | (7,5-13,9) |

ViVút đọc đúng nhiều hơn, trên cùng các câu: 25,9 điểm so với sea-g2p (21,1 đến 30,8); 51,6 điểm so với ViFastTts (46,2 đến 57,0); 61,5 điểm so với vietnormalizer (56,1 đến 66,7); 83,2 điểm so với underthesea (79,2 đến 86,9).

Theo từng nhóm, tính bằng phần trăm. Mỗi nhóm chỉ có 13 câu, nên hai chương trình hơn kém nhau dưới khoảng 30 điểm trong một nhóm thì chưa nói lên điều gì.

| | ViVút | sea-g2p | ViFastTts | vietnormalizer | underthesea | Để nguyên |
|---|---:|---:|---:|---:|---:|---:|
| số | 100 | 100 | 69 | 46 | 0 | 0 |
| tiền | 92 | 77 | 31 | 31 | 0 | 0 |
| ngày tháng | 85 | 85 | 38 | 54 | 0 | 0 |
| giờ, thời lượng | 92 | 85 | 62 | 46 | 0 | 0 |
| khoảng từ đến | 100 | 54 | 31 | 23 | 0 | 0 |
| số điện thoại | 77 | 77 | 46 | 15 | 0 | 0 |
| địa chỉ | 85 | 62 | 15 | 23 | 0 | 0 |
| mã, biển số | 100 | 77 | 15 | 31 | 0 | 0 |
| tỉ số | 100 | 54 | 46 | 31 | 0 | 0 |
| phần trăm, phân số | 100 | 62 | 54 | 31 | 0 | 0 |
| đơn vị đo | 92 | 92 | 23 | 15 | 0 | 0 |
| toán | 92 | 77 | 38 | 0 | 0 | 0 |
| số La Mã | 92 | 69 | 77 | 54 | 0 | 0 |
| phiên bản, tên máy | 100 | 85 | 38 | 46 | 0 | 0 |
| web, e-mail | 92 | 92 | 31 | 15 | 15 | 15 |
| biểu tượng cảm xúc | 100 | 46 | 69 | 62 | 54 | 54 |
| cơ quan | 100 | 69 | 38 | 23 | 0 | 0 |
| trường học | 92 | 46 | 23 | 15 | 8 | 8 |
| y tế | 100 | 77 | 0 | 23 | 0 | 0 |
| kinh doanh | 92 | 62 | 31 | 38 | 0 | 0 |
| tin nhắn | 92 | 0 | 0 | 0 | 0 | 0 |
| tiếng Anh xen vào | 100 | 92 | 85 | 69 | 54 | 54 |
| hoá học | 92 | 69 | 15 | 31 | 8 | 8 |
| chữ hoa | 100 | 77 | 77 | 31 | 46 | 46 |
| Markdown | 100 | 77 | 69 | 62 | 38 | 38 |
| dấu câu | 100 | 92 | 77 | 77 | 54 | 54 |
| lỗi gõ dấu | 85 | 0 | 62 | 0 | 31 | 0 |

Điều kiện: mỗi chương trình dùng đúng cách mà tài liệu của nó nêu đầu tiên. Phiên bản: ViVút 1.0.0, [sea-g2p](https://github.com/pnnbao97/sea-g2p) 0.13.0 (Apache-2.0), [ViFastTts](https://github.com/dvchd/ViFastTts) 0.3.5 (MIT, `normalize_text` of its frontend),
[vietnormalizer](https://github.com/nghimestudio/vietnormalizer) 0.2.3 (MIT), [underthesea](https://github.com/undertheseanlp/underthesea) 9.5.0 (Apache-2.0, `text_normalize`).

Cần lưu ý:

- Người làm ViVút cũng là người làm bộ câu này. ViVút đã được sửa theo phần phát triển của bộ câu, các chương trình khác thì chưa từng thấy nó. Cả hai điều đều có lợi cho ViVút, và phần giữ kín chỉ bớt đi một phần lợi thế đó.
- sea-g2p là nền mà các quy tắc của ViVút dựa vào. `text_normalize` của underthesea dùng để sửa chính tả, không phải để đọc thành lời; nó có mặt vì thường là bộ chuẩn hoá tiếng Việt đầu tiên mà mọi người tìm thấy.
- "Để nguyên" là giữ nguyên văn bản: chừng ấy câu vốn đã đúng mà không cần làm gì.
- Hai cách đọc được thêm vào khi soát phần giữ kín, trước lúc chạy: "two" bên cạnh "tu" trong "B2B", và "lun" bên cạnh "luôn" ở chỗ người viết gõ "lun". Không có chúng thì ViVút đúng ít hơn hai câu và sea-g2p ít hơn một câu.
- Những gì ViVút còn đọc sai ở phần này: "2k8" chỉ người sinh năm 2008, vị trí trong video ("3:50"), mã như `*101#`, số điện thoại viết cách nhóm như một số lớn, tên người dùng, "sắt(III)", và "nhiềuuu" có thêm chữ.
- Sau lần chạy đó, người phụ trách dự án chốt lại hai cách đọc: "VND" nay đọc là "việt nam đồng", biển số xe đọc không có "chấm". Bộ câu vốn đã chấp nhận cả hai cách nên không thêm cách đọc nào.
- Các lỗi sửa sau đó, với tiếng Việt gõ không dấu ("Ma OTP cua ban la 482913") và giá tiền như "299.000Đ", không làm đổi câu nào trong phần giữ kín. Bản 1.0.2 đọc tên chữ cái trong số hiệu chuyến bay, số ghế và số đăng ký máy bay
  ("VN-215", "ghế 12K", "VN-A899"), và đọc HR là "hát a"; một câu trong phần giữ kín vì thế có lời đọc khác.
  Tệp quy tắc hiện có SHA-256 `2664decb43de3971115e6c612aa5093c4ac73163a800135ee50fe803fdf2265a`; các con số ở trên vẫn là của lần chạy duy nhất.

Chưa đo: *vinorm* chỉ chạy trên Linux và chỉ miễn phí cho mục đích phi thương mại; *NeMo text processing* cần pynini, thư viện này không có bản cho Windows, nơi thực hiện phép đo. *soe-vinorm* tải trọng số từ mạng dưới dạng
pickle của Python, loại tệp có thể chạy mã bất kỳ. Nếu bạn chạy được một trong số đó, chương trình dưới đây nhận kết quả của nó.

## Kiểm tra chương trình của bạn

Cần Python 3.10 trở lên, không cần cài thêm gì.

```
python benchmarks/text/run.py --system vivut                        # pip install vivut
python benchmarks/text/run.py --system my_package.text:normalize    # hàm bất kỳ nhận một chuỗi và trả về một chuỗi
python benchmarks/text/run.py --command "node my_normalizer.js"     # chương trình bất kỳ: mỗi dòng vào và ra là một chuỗi JSON
python benchmarks/text/run.py --system vivut --part dev --errors    # phần phát triển, in ra mọi câu sai
python benchmarks/text/run.py --compare benchmarks/text/results/*.json
```

Hãy sửa chương trình theo phần phát triển (`--part dev`). Phần giữ kín (`--part test`) chỉ còn là kín khi không ai nhìn vào nó trong lúc viết quy tắc: chạy một lần ở cuối và công bố con số đó.

## Các tệp

| Tệp | Nội dung |
|---|---|
| `dev.jsonl` | 637 câu để làm việc |
| `test.jsonl` | 351 câu để đo |
| `judge.py` | xét xem kết quả có phải là một cách đọc được chấp nhận không |
| `run.py` | chạy một chương trình và đếm |
| `results/` | kết quả của bảng trên, kèm mọi câu đã đọc |

Một dòng của bộ câu:

```json
{"id": "dev-money-01", "category": "money", "text": "...", "spoken": "...", "accept": "..."}
```

`spoken` là cách đọc tự nhiên nhất. `accept` chứa mọi cách đọc: `(một|mỗi|trên)` là một trong các chữ đó, `{PDF}` là đọc từng chữ cái theo tên bất kỳ của nó, `[Shopee]` là từ nước ngoài, phiên âm thế nào cũng được.

## Thế nào là đúng

- Là cách một người Việt sẽ đọc. Có nhiều cách thì cách nào cũng được tính: "một triệu rưỡi" và "một phẩy năm triệu", "một tháng" và "mỗi tháng", cách nói miền Bắc và miền Nam.
- Không bao giờ tính các khác biệt này: chữ hoa, dấu câu, "hoà" hay "hòa", "kỹ" hay "kĩ", "nghìn" hay "ngàn", "lẻ" hay "linh", "ki-lô-gam" hay "kilôgam", và cách phiên âm một từ nước ngoài.
- Chữ viết tắt phải được đọc như người ta vẫn đọc: "UBND" là "uỷ ban nhân dân". Nếu người ta cũng hay đọc từng chữ cái thì cả hai đều đúng.
- Lỗi gõ mà người đọc tự sửa trong đầu ("đựơc", "hòan thành") phải được sửa. Biểu tượng cảm xúc, dấu ngoặc kép và ký hiệu Markdown thì không đọc.

## Các câu được làm ra thế nào

Các câu đều được nghĩ ra, không có người thật, số điện thoại thật hay địa chỉ thật. Mô hình ngôn ngữ viết các câu theo một bản hướng dẫn, trong đó yêu cầu viết như trên báo, trong tin bán hàng, tin nhắn, tin ngân hàng, thông báo
của trường học, cơ quan và câu trả lời của trợ lý. Cách đọc được viết cùng lúc với câu, trước khi có chương trình nào đọc chúng.

Phần phát triển được dùng để sửa ViVút cho tới khi không còn câu nào sai. Sau đó các quy tắc và bộ chấm được khoá lại. Rồi ba người viết khác mới viết phần giữ kín. Họ không thấy các quy tắc và cũng không thấy phần phát triển,
nhưng trước mặt họ có ghi chú chung của dự án, trong đó nêu nghĩa của khoảng mười chữ viết tắt. 17 câu viết ra quá giống phần phát triển và đã được thay. Người viết quy tắc của ViVút soát lại các cách đọc, vẫn chưa chạy chương
trình nào; sau cùng mỗi chương trình chạy trên phần giữ kín đúng một lần.

Các quy tắc đã khoá là tệp `src/vivut/text/textnorm_vi_rules.py` có SHA-256 `9ee1d088f8b328fe99ef40dd1a53f0bc4fd7974681da5fcd8958a5ea3fb91dd8`. Chúng không được sửa theo phần giữ kín, nên con số của nó còn trung thực cho tới khi có phần giữ kín mới. Nếu sau này thấy cách đọc nào sai, chúng tôi sẽ sửa trong phiên bản mới của bộ câu và ghi số cũ cạnh số mới.

Đây là phiên bản 1.0, ngày 24 tháng 12 năm 2026.

## Giới hạn

- Chưa có nhà ngôn ngữ học nào soát các cách đọc. Mọi góp ý và câu mới đều được hoan nghênh: hãy mở một issue.
- Các nhóm có số câu bằng nhau. Trong văn bản thật, ngày tháng, số tiền và chữ viết tắt gặp nhiều hơn hoá học rất nhiều, nên con số trung bình không cho biết bao nhiêu câu trên một tờ báo được đọc đúng.
- Các câu khó hơn văn bản thường: câu nào cũng có thứ cần chuẩn hoá.
- Chỉ xét chữ, không xét chỗ nghỉ, chỗ nhấn hay cách phát âm từ nước ngoài.

## Giấy phép

Các câu và cách đọc (`dev.jsonl`, `test.jsonl`): [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/deed.vi), "The ViVút contributors". Các chương trình: Apache-2.0, như phần còn lại của kho mã này.
