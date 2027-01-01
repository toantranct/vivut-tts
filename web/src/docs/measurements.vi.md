---
title: Kết quả đo
description: Độ rõ và tốc độ của ViVút so với các hệ thống đọc tiếng Việt khác, độ chính xác khi chuẩn hoá văn bản và bài nghe thử, kèm cách đo và ngày đo.
---
# Kết quả đo

Trang này so sánh độ rõ và tốc độ của ViVút với các hệ thống đọc tiếng Việt khác. Các phép đo được thực hiện ngày {{date}}. Chương trình đo nằm trong [kho mã nguồn]({{repository}}).

Mọi bảng dưới đây đo bản nhẹ. ViVút Pro được đo riêng, xem [phần ViVút Pro](#pro).

## Độ rõ {#clarity}

Cách đo:

1. Mỗi hệ thống đọc cùng {{n.clarity.sentences}} câu không có trong dữ liệu huấn luyện của ViVút. ViVút đọc bằng cả bốn giọng.
2. Một model nhận dạng tiếng nói chép lại âm thanh thành văn bản.
3. Văn bản gốc và bản chép được đổi sang âm vị rồi so sánh. Hai cách viết có cùng cách đọc không bị tính là sai.

Các bảng dưới đây ghi tỷ lệ âm tiết bị nghe sai, càng thấp càng rõ. Vạch mảnh là khoảng tin cậy {{n.clarity.confidence}}%. Ở cột có tiếng ồn, tiếng ồn to bằng giọng đọc.

### Nhận dạng bằng Whisper large-v3

{{chart:whisper}}

### Nhận dạng bằng PhoWhisper medium

{{chart:pho}}

### Lưu ý khi đọc kết quả

- **Hai model nhận dạng này đã được dùng khi làm ViVút.** Chúng loại các câu đọc sai khỏi dữ liệu huấn luyện, và PhoWhisper được dùng để chọn phiên bản model. Vì vậy, kết quả có thể thiên về phía ViVút. {{n.clarity.sentences}} câu kiểm tra không được dùng trong hai việc này.
- Độ rõ khác với độ tự nhiên. Model nhỏ có thể được nhận dạng đúng nhiều hơn cả model đã tạo dữ liệu huấn luyện cho nó, vì đọc mọi câu theo cách phổ biến nhất.
- Văn bản đầu vào đã được viết thành lời. Khả năng đọc số và chữ viết tắt được đo riêng, xem [Chuẩn hoá văn bản](#text).
- Hệ thống có ít giọng hơn đọc mọi câu bằng các giọng có sẵn.

Khi so từng câu, chênh lệch giữa ViVút và các hệ thống sau nằm trong phạm vi sai số ở ít nhất một trong hai model nhận dạng:

| Điều kiện | Hệ thống |
|---|---|
| Yên tĩnh | {{equal:any:quiet}} |
| Có tiếng ồn | {{equal:any:noise}} |

## Tốc độ {#speed}

Mỗi hệ thống đọc cùng {{n.speed.sentences}} câu, từ ngắn đến dài, trên cùng một máy ảo Linux của GitHub. Các hệ thống đọc luân phiên từng câu, nên tải của máy ảnh hưởng đến mọi hệ thống như nhau. Mỗi câu được đọc ba lần và lấy lần nhanh nhất. Số trong bảng là trung vị của các câu.

Mọi hệ thống chỉ được dùng **một luồng CPU**. Các hệ thống khác chạy nhanh hơn khi có nhiều luồng. Hệ thống có bản ONNX chạy trên cùng một phiên bản ONNX Runtime, sanoTTS chạy bằng chương trình NumPy của chính dự án đó.

Hệ thống không hỗ trợ streaming phải tạo xong cả câu mới có âm thanh, nên độ trễ cao hơn.

{{speed}}

Trang [Yêu cầu hệ thống](/docs/devices/) có nút đo tốc độ trên thiết bị của bạn.

### Đo lại trên máy của GitHub {#github}

Phép đo ở trên được lặp lại trên các loại máy ảo khác của GitHub. Chương trình [benchmarks/speed/systems.py]({{repository}}/blob/main/benchmarks/speed/systems.py) cài từng hệ thống từ nguồn công khai rồi đo trên từng máy.

{{github:machines}}

Bảng sau ghi tốc độ so với thời gian thực, tính bằng lần. {{github:rank}}

{{github:speed}}

Thời gian đến âm thanh đầu tiên, tính bằng mili giây:

{{github:first}}

Để đo trên máy của bạn, cài [uv](https://docs.astral.sh/uv/) rồi chạy các lệnh sau. Chương trình tải khoảng 2 GB model.

```sh
git clone {{repository}}
cd vivut-tts
python benchmarks/speed/systems.py
```

## Chuẩn hoá văn bản {#text}

Bộ kiểm tra gồm {{n.text.of}} câu thuộc {{n.text.categories}} nhóm: số, tiền, ngày giờ, số điện thoại, địa chỉ, đơn vị, chữ viết tắt, tin nhắn và các nhóm khác. Một câu được tính là đúng khi mọi từ đều đúng. Mỗi chương trình chỉ chạy **một lần** trên bộ câu này, ngày {{date}}.

{{texts}}

Điều kiện đo:

- Dự án tự soạn bộ câu này. Quy tắc của ViVút đã được sửa theo {{n.text.development}} câu cùng loại, còn các chương trình khác chưa từng thấy chúng, nên kết quả có lợi cho ViVút.
- Câu nào cũng có nội dung cần chuẩn hoá, và các nhóm có số câu bằng nhau. Đây không phải là tỷ lệ đúng trên văn bản thông thường.
- Đáp án được viết trước khi chạy và chưa được nhà ngôn ngữ học kiểm tra.
- vinorm, NeMo và soe-vinorm chưa được đo.

Kết quả theo từng nhóm, chương trình chấm điểm và lý do chưa đo ba chương trình trên nằm trong [benchmarks/text]({{repository}}/blob/main/benchmarks/text/README.vi.md). Ví dụ về cách đọc nằm ở trang [Chuẩn hoá văn bản](/docs/text/).

## Bài nghe thử {#listening}

Model nhận dạng đo được độ rõ, không đo được độ tự nhiên. Điểm tự nhiên do máy chấm chưa đáng tin cậy với tiếng Việt nên không được đưa vào trang này.

Cả hai bài nghe thử có cùng **một người nghe, là thành viên của dự án**. Người nghe so sánh 18 cặp câu, gồm 13 cặp ở bài đầu và 5 cặp với ZeroTTS ở bài thứ hai, mà không biết tên hệ thống, và chọn câu giống người thật hơn:

| Hệ thống so với ViVút | Chọn ViVút | Ngang nhau | Chọn hệ thống kia |
|---|---|---|---|
| VieNeu-TTS v3 Turbo, model đã tạo dữ liệu huấn luyện cho ViVút | {{n.listening.ours}} | {{n.listening.equal}} | {{n.listening.teacher}} |
| VoxCPM2 | 1 | 3 | 0 |
| ZeroTTS | {{n.listening.zero.ours}} | {{n.listening.zero.equal}} | {{n.listening.zero.theirs}} |
| tiny-voca-vi 0.2.1 | 0 | 1 | 0 |
| Piper, vais1000 medium | 1 | 0 | 0 |

Bài thứ hai còn so ZeroTTS với VieNeu-TTS v3 Turbo trong 6 cặp: người nghe chọn ZeroTTS 4 lần, thấy ngang nhau 2 lần và chọn VieNeu-TTS 0 lần. ZeroTTS đọc các câu trong bài này hết ít thời gian hơn từ 6 đến 34%, đây có thể là một phần lý do.

Một người nghe và ít câu như vậy chưa đủ để kết luận.

Với cảm xúc, người nghe này nhận đúng {{n.moods.heard}}/{{n.moods.of}} câu. Đoán ngẫu nhiên cũng đúng khoảng {{n.moods.guess}} câu, nên cảm xúc được ghi là tính năng thử nghiệm.

## ViVút Pro {#pro}

[ViVút Pro](/docs/pro/) được đo ngày {{pro_date}}. Whisper large-v3 chép lại {{n.pro.mixed.sentences}} câu có cả tiếng Việt và tiếng Anh. Bảng ghi tỷ lệ từ bị nghe sai:

| Phiên bản | Từ tiếng Việt | Từ tiếng Anh |
|---|---|---|
| ViVút Pro | {{n.pro.mixed.vietnamese.pro:1}}% | {{n.pro.mixed.english.pro:1}}% |
| Bản nhẹ | {{n.pro.mixed.vietnamese.light:1}}% | {{n.pro.mixed.english.light:1}}% |

**Với văn bản chỉ có tiếng Việt, bản nhẹ rõ hơn.** Trên một luồng CPU {{n.pro.work.cpu}}, bản nhẹ mất {{n.pro.work.light:1}} ms để tạo một giây âm thanh, ViVút Pro mất {{n.pro.work.pro:1}} ms.

Whisper cũng được dùng để lọc dữ liệu huấn luyện, nên kết quả có thể thiên về phía ViVút Pro. Điều kiện đo, bài nghe thử chỉ có một người nghe và các số liệu khác nằm ở trang [ViVút Pro](/docs/pro/#measurements).

## Hạn chế đã biết {#weak}

- {{n.hard.failed}}/{{n.hard.of}} câu khó bị đọc sai, phần lớn là âm tiết đứng riêng.
- Trong bốn giọng, Kim Thanh kém tự nhiên nhất so với giọng tương ứng của VieNeu-TTS.
- Bản nhẹ luôn đọc cùng một văn bản với cùng tham số theo cùng một cách. ViVút Pro [mỗi lần đọc một khác](/docs/pro/#seed).
