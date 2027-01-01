---
title: Triển khai máy chủ
description: Mở máy chủ ViVút ra mạng với khoá API và HTTPS, chạy bằng systemd, gắn vào ứng dụng Starlette hoặc FastAPI, đặt giới hạn và ước tính công suất.
---
# Triển khai máy chủ

Trang này hướng dẫn mở máy chủ ViVút ra mạng, chạy như một dịch vụ và chỉnh các giới hạn. Máy chủ chỉ dùng CPU, cần khoảng {{n.python.memory}} MB bộ nhớ cho mỗi tiến trình với bản nhẹ, và không ghi dữ liệu ra đĩa.

## Mở ra mạng và đặt khoá API {#open}

Mặc định, máy chủ chỉ nhận yêu cầu từ chính máy đang chạy. Để máy khác gọi được, đặt khoá API và dùng `--host 0.0.0.0`:

{{tabs}}
#### Linux, macOS

```sh
VIVUT_API_KEY=mot-khoa-that-dai vivut serve --host 0.0.0.0
```

#### PowerShell

```powershell
$env:VIVUT_API_KEY = "mot-khoa-that-dai"
vivut serve --host 0.0.0.0
```
{{/tabs}}

Chương trình gửi khoá trong header `Authorization: Bearer <khoá>` hoặc `x-goog-api-key: <khoá>`. Thư viện của OpenAI và Google tự thêm header này khi có `api_key`.

### Đặt sau proxy HTTPS {#proxy}

Máy chủ không hỗ trợ HTTPS. Khi mở ra Internet, đặt máy chủ sau Caddy, Nginx hoặc một proxy khác có HTTPS, và khai báo tên miền bằng `--allow-host`:

```sh
VIVUT_API_KEY=mot-khoa-that-dai vivut serve --allow-host voice.example.com
```

Khi chạy tại `127.0.0.1`, máy chủ trả về mã 403 cho tên miền chưa được khai báo.

Proxy cần đệm câu trả lời và giới hạn số kết nối từ mỗi địa chỉ IP. Nếu không, vài trăm client nhận dữ liệu chậm có thể chiếm hết kết nối. Với Nginx, `proxy_buffering` được bật sẵn, giới hạn kết nối bằng `limit_conn`.

### Gọi API từ trang web {#cors}

Trình duyệt chỉ gọi được API từ trang web ở tên miền khác khi tên miền đó được cho phép:

```sh
vivut serve --cors https://trang-cua-ban.vn
```

Không đặt khoá API trong mã của trang web, vì người xem trang đọc được khoá.

{{if docker}}
## Docker {#docker}

{{example:docker.sh}}

Hoặc dùng `docker compose -f docker/compose.yaml up --build`. Cấu hình này chỉ nhận yêu cầu từ chính máy đó, đặt hệ thống tệp ở chế độ chỉ đọc và bỏ mọi quyền không cần thiết.
{{end}}

## systemd {#systemd}

Cài ViVút vào một môi trường ảo riêng:

```sh
sudo python3 -m venv /opt/vivut
sudo /opt/vivut/bin/pip install "vivut[server]"
```

Lưu tệp dưới đây thành `/etc/systemd/system/vivut.service`:

{{example:vivut.service}}

Nếu đặt sau proxy, thêm `--allow-host voice.example.com` vào dòng `ExecStart`.

Bật dịch vụ:

```sh
sudo systemctl enable --now vivut
```

## Chạy ViVút Pro {#pro}

[ViVút Pro](/docs/pro/) đọc cả tiếng Việt và tiếng Anh. Mỗi máy chủ chạy một phiên bản:

```sh
vivut serve --edition pro
```

Ở lần khởi động đầu tiên, máy chủ tải model, {{n.pro.python_mb}} MB, và giữ trong thư mục đệm của người dùng đang chạy máy chủ. Để tải trước, chạy `vivut download pro` bằng cùng người dùng đó.

Với tệp dịch vụ systemd ở trên, thêm ba dòng vào phần `[Service]`. `CacheDirectory` tạo thư mục `/var/cache/vivut` mà dịch vụ được phép ghi:

```ini
Environment=VIVUT_EDITION=pro
Environment=VIVUT_CACHE=/var/cache/vivut
CacheDirectory=vivut
```

Khi máy chủ không có mạng, chép model sang như trong [hướng dẫn cho máy không có mạng](/docs/pro/#offline) và đặt `VIVUT_MODEL` thành đường dẫn của thư mục đó.

## Gắn vào ứng dụng Starlette hoặc FastAPI {#mounted}

Máy chủ là một ứng dụng ASGI, gắn được vào một đường dẫn của ứng dụng có sẵn:

{{example:mounted.py}}

Với FastAPI, dùng `app.mount("/giong-doc", create_app())`. Endpoint khi đó có dạng `/giong-doc/v1/audio/speech`.

Mặc định, phần của ViVút chỉ trả lời tại `localhost`. Nếu ứng dụng dùng tên miền khác, khai báo tên miền đó:

```python
from vivut.server import Settings, create_app

create_app(Settings(hosts=("api.example.com",)))
```

Cũng có thể đặt biến môi trường `VIVUT_HOSTS=api.example.com`. Giá trị `*` cho phép mọi tên miền.

Trên Windows, khi chạy ứng dụng bằng uvicorn (từ bản 0.36), thêm tuỳ chọn `--loop`:

```sh
uvicorn main:app --loop asyncio:SelectorEventLoop
```

Với event loop mặc định của Python trên Windows, chỉ cần vài chục kết nối bị ngắt trước khi được chấp nhận là máy chủ từ chối mọi kết nối mới. `SelectorEventLoop` không có lỗi này, nhưng làm máy chủ dừng khi có trên khoảng 500 kết nối cùng mở, nên cần một proxy giới hạn số kết nối ở phía trước. `vivut serve` đã tự xử lý cả hai trường hợp.

## Biến môi trường {#settings}

Hầu hết biến có tuỳ chọn cùng tên ở dòng lệnh, xem `vivut serve --help`. Riêng khoá API và `VIVUT_CACHE` chỉ đọc từ biến môi trường.

| Biến | Mặc định | Mô tả |
|---|---|---|
| `VIVUT_HOST`, `VIVUT_PORT` | `127.0.0.1`, `8040` | Địa chỉ và cổng của máy chủ |
| `VIVUT_API_KEY` | không có | Khoá API. `/`, `/health`, `/openapi.json` và `/v1/audio/voices` không yêu cầu khoá |
| `VIVUT_CORS` | không có | Các trang web được phép gọi API từ trình duyệt |
| `VIVUT_HOSTS` | không có | Các tên miền được chấp nhận ngoài `localhost`, phân cách bằng dấu phẩy. Tuỳ chọn dòng lệnh là `--allow-host` |
| `VIVUT_WORKERS` | 1 | Số tiến trình. Mỗi tiến trình nạp một model riêng |
| `VIVUT_PARALLEL` | gấp đôi số nhân CPU, tối đa 32 | Số yêu cầu được xử lý cùng lúc trong một tiến trình |
| `VIVUT_QUEUE` | 100 | Số yêu cầu được xếp hàng. Yêu cầu tiếp theo nhận mã 429 |
| `VIVUT_PATIENCE` | 15 giây | Thời gian chờ tối đa trong hàng, sau đó trả về mã 429 |
| `VIVUT_MAX_CHARS` | 4.096 ký tự (OpenAI), 5.000 byte (Google Cloud), 8.000 ký tự (Gemini) | Độ dài tối đa của văn bản trong một yêu cầu |
| `VIVUT_VOICE` | `mai-anh`, với ViVút Pro là `bao-trang` | Giọng dùng khi yêu cầu không chọn giọng |
| `VIVUT_EDITION` | `light` | Phiên bản, `light` hoặc `pro` |
| `VIVUT_MODEL` | không có | Thư mục chứa model khác, hoặc model của ViVút Pro trên máy không có mạng |
| `VIVUT_CACHE` | thư mục đệm của người dùng | Nơi giữ model của ViVút Pro |

## Ước tính công suất {#capacity}

Trên một máy ảo của GitHub ({{n.speed.cpu}}), ViVút mất khoảng {{n.python.work}} ms để tạo một giây âm thanh bằng một luồng CPU. Trên máy ảo chậm nhất trong [phép đo](/docs/measurements/#github), con số này là khoảng {{n.python.slowest}} ms. ViVút Pro cần khoảng gấp đôi thời gian của bản nhẹ.

Để biết công suất thực tế, chạy chương trình đo trong [mã nguồn]({{repository}}) ngay trên máy chủ sẽ triển khai:

```sh
python benchmarks/speed/server.py
```

Kết quả gồm độ trễ đến byte âm thanh đầu tiên, số yêu cầu xử lý được mỗi giây và bộ nhớ, khi có 1, 4 và 16 client gọi cùng lúc.

Giờ cao điểm chỉ nên dùng khoảng một nửa công suất đo được, phần còn lại dành cho lúc tải tăng đột ngột. Khi quá tải, máy chủ trả về mã 429 kèm header `Retry-After`.

Mỗi tiến trình nhận một số kết nối nhất định cùng lúc. Vượt quá giới hạn, máy chủ trả về mã 503 hoặc từ chối kết nối:

| Hệ điều hành | Số kết nối |
|---|---|
| Windows | khoảng 460 |
| Linux, macOS | khoảng 990, hoặc `ulimit -n` trừ 50 nếu số này thấp hơn. macOS thường đặt `ulimit -n` là 256 |

Để nhận nhiều kết nối hơn, tăng số tiến trình bằng `--workers` hoặc đặt proxy phía trước.

## Dữ liệu và nhật ký {#privacy}

Máy chủ không gửi văn bản và âm thanh ra ngoài, cũng không lưu lại. Nhật ký chỉ ghi đường dẫn, mã trả về, số byte và thời gian xử lý của mỗi yêu cầu.
