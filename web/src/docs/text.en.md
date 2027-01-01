---
title: Text normalization
description: How ViVút reads Vietnamese numbers, prices, dates, times, phone numbers, units, addresses, abbreviations and chat messages. How to preview and correct a reading.
---
# Text normalization

Before reading, ViVút turns numbers, dates, times, units, addresses and abbreviations in the text into words. This step is automatic, so the text needs no preparation.

The column "Read" in the tables below is the output of the `vivut` package, generated when this page was built.

## Numbers, prices, phone numbers {#numbers}

{{reads:
Căn hộ 68m2 giá 3,45 tỷ, trả trước 30%.
Còn lại góp 18,5tr/tháng.
Tổng cộng 1.250.000đ, đã gồm VAT 8%.
Tỷ số trận chung kết là 2-1.
3/4 số học sinh đi xe buýt.
Gọi 0912 345 678 hoặc 1900 1234.
}}

## Dates and times {#dates}

{{reads:
Chuyến tàu SE3 khởi hành lúc 19h30 ngày 24/12/2026.
Hẹn 7h30 T2 ngày 25/12 tại Q.1.
Quầy mở cửa từ 8h-11h30, nghỉ CN.
Thế kỷ XXI bắt đầu từ năm 2001.
}}

## Units, addresses, abbreviations {#units}

{{reads:
Xe chạy 100km/h, tốn 6,5l/100km.
Nhiệt độ 37,5°C, độ ẩm 80-85%.
Giao tới 125/3 Nguyễn Trãi, P.2, Q.5, TP.HCM.
GS.TS Nguyễn Văn An, ĐH Bách khoa HN.
UBND phường nhận hồ sơ, xem HSD và MST trên giấy.
}}

## Chat messages, web addresses, Markdown {#messages}

{{reads:
Mk k ăn cay đc, vs lại h cũng trễ r.
Xem thêm tại vivut.org hoặc email contact@vivut.org.
**Lưu ý:** mang theo CCCD 😀
}}

## Preview and correct a reading {#preview}

The function `normalize` returns the text after normalization without creating audio:

{{tabs:Python=normalize.py|JavaScript=normalize.js|REST=normalize.sh}}

Some spellings can be read in more than one way. For example, `15/3` can be the 15th of March or a house number. ViVút decides by the surrounding words.

If the result is not what you want, write that part out in words in the input text, for example `ngày mười lăm tháng ba`. Words that are already spelled out are kept.

[ViVút Pro](/docs/pro/) reads the numbers of an English sentence in English. To preview that, use `normalize(text, edition="pro")` in Python or `normalize(text, { edition: "pro" })` in JavaScript.

## Accuracy {#score}

ViVút reads every word correctly in {{n.text.right}} of {{n.text.of}} test sentences ({{n.text.percent}}%). The project wrote this test set itself. The rules of ViVút were improved with {{n.text.development}} sentences of the same kind, which the other programs have never seen, so the results favour ViVút.

The conditions and the results of other programs are on the page [Measurements](/docs/measurements/#text).

The test sentences and the scoring program are in the folder [benchmarks/text]({{repository}}/tree/main/benchmarks/text).

## Report a misreading {#report}

Report a misread sentence with the [issue form on GitHub]({{repository}}/issues/new?template=misreading.yml). Include the whole sentence, what you heard and how it should be read.
