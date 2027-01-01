---
title: Dùng với trợ lý AI
short: Trợ lý AI
description: Cài MCP server và skill của ViVút cho Claude Code, Claude Desktop, Codex, Cursor, VS Code, Gemini CLI để đọc văn bản tiếng Việt, tạo tệp âm thanh và viết mã.
---
# Dùng với trợ lý AI

ViVút có MCP server và skill cho trợ lý AI. Qua MCP server, trợ lý đọc văn bản tiếng Việt ra loa và tạo tệp WAV trên máy của bạn, không cần khoá API. Skill hướng dẫn trợ lý viết mã với ViVút.

## Cài đặt {#install}

| Trợ lý | Cách cài |
|---|---|
| [Claude Code](#claude-code) | `claude plugin install vivut --marketplace toantranct/vivut-tts` |
| [Codex](#codex) | `codex plugin marketplace add toantranct/vivut-tts`, sau đó `codex plugin add vivut@vivut` |
| [Cursor (Grok Build)](#cursor) | <a href="cursor://anysphere.cursor-deeplink/mcp/install?name=vivut&amp;config=eyJjb21tYW5kIjoibnB4IiwiYXJncyI6WyIteSIsInZpdnV0IiwibWNwIl19">Thêm MCP server vào Cursor</a> |
| [VS Code](#vscode) | [Cài plugin vào VS Code](https://vscode.dev/redirect?url=vscode%3A%2F%2Fchat-plugin%2Finstall%3Fsource%3Dtoantranct%252Fvivut-tts%26plugin%3Dvivut) |
| [Claude Desktop](#claude-desktop) | Tải [vivut.mcpb]({{repository}}/releases/latest/download/vivut.mcpb) và mở bằng Claude Desktop |
| [Gemini CLI](#gemini) | `gemini mcp add --scope user vivut npx -y vivut mcp` |
| [Trợ lý khác hỗ trợ MCP](#other) | Khai báo lệnh `npx -y vivut mcp` |

Yêu cầu Node.js 20 trở lên. Claude Desktop có sẵn Node.js nên không cần cài thêm.

Sau khi cài, yêu cầu trợ lý bằng câu nói thông thường, ví dụ "Đọc to phần tóm tắt này" hoặc "Tạo tệp `thong-bao.wav` trên Desktop, giọng nam miền Nam".

### Khởi động không qua npx {#installed}

Mỗi lần khởi động, `npx` kiểm tra registry của npm. Trên máy thử nghiệm (Core i7-13700F, ngày 24/12/2026), bước này mất từ 1,3 đến 5 giây và cần kết nối mạng. Để bỏ bước này, cài lệnh `vivut` một lần:

```sh
npm install -g vivut
```

Sau đó thay `npx -y vivut mcp` bằng `vivut mcp` trong cấu hình của trợ lý. MCP server sẵn sàng sau khoảng 0,2 giây.

Plugin của Claude Code, plugin của Codex và tệp `vivut.mcpb` có sẵn MCP server, không dùng `npx`.

### Đọc cả tiếng Anh với ViVút Pro {#pro}

MCP server mặc định dùng bản nhẹ, chỉ đọc tiếng Việt. Để trợ lý đọc được cả tiếng Anh, thêm `--edition pro` vào cuối lệnh trong cấu hình của trợ lý:

```sh
npx -y vivut mcp --edition pro
```

Biến môi trường `VIVUT_EDITION=pro` có cùng tác dụng. Ở lần đọc đầu tiên, MCP server tải [ViVút Pro](/docs/pro/), khoảng {{pro_mb}} MB, từ Hugging Face.

## Công cụ của MCP server {#tools}

| Công cụ | Tham số | Mô tả |
|---|---|---|
| `speak` | `text`, `voice`, `speed`, `wait` | Đọc văn bản ra loa. Trả về ngay kèm thời lượng. Văn bản tiếp theo chờ đến lượt. Với `wait: true`, chỉ trả về khi đọc xong |
| `stop` | không có | Dừng đọc và bỏ các văn bản đang chờ |
| `save_speech` | `text`, `path`, `voice`, `speed`, `overwrite`, `words` | Ghi tệp WAV. Với `words: true`, trả về thời điểm bắt đầu và kết thúc của từng từ |
| `normalize_text` | `text` | Trả về văn bản sau khi chuẩn hoá, không tạo âm thanh |
| `list_voices` | không có | Danh sách giọng và các thẻ dùng được trong văn bản |

`voice` và `speed` giống như trong [Python và JavaScript](/docs/reference/#options). `path` là đường dẫn đầy đủ hoặc bắt đầu bằng `~`, có đuôi `.wav`.

MCP server giao tiếp qua stdio, hỗ trợ giao thức MCP từ phiên bản 2024-11-05 đến 2026-07-28.

## Skill {#skill}

Skill `vivut-vietnamese-tts` hướng dẫn trợ lý đọc văn bản, tạo tệp âm thanh, viết mã với gói Python hoặc JavaScript, và tránh các lỗi thường gặp. Plugin của Claude Code, Codex và VS Code đã có skill này. Với trợ lý khác, chạy trong thư mục dự án:

```sh
npx skills add toantranct/vivut-tts
```

Công cụ `skills` cần Node.js 22.20 trở lên, hỗ trợ Cursor, Gemini CLI và nhiều trợ lý khác. Công cụ này gửi thống kê sử dụng ẩn danh. Đặt biến môi trường `DO_NOT_TRACK=1` để tắt.

## Prompt cài đặt vào dự án {#prompt}

Dán một trong các prompt sau vào trợ lý đang mở dự án của bạn. Trợ lý cài gói, viết một ví dụ và chạy thử.

{{tabs}}
#### Python

{{prompt:python}}

#### JavaScript

{{prompt:javascript}}

#### REST API

{{prompt:rest}}
{{/tabs}}

## Cấu hình từng trợ lý {#assistants}

### Claude Code {#claude-code}

Lệnh trong [bảng cài đặt](#install) cài plugin gồm MCP server và skill, cần Claude Code 2.1.292 trở lên. Trong phiên làm việc, dùng `/plugin install vivut --marketplace toantranct/vivut-tts`.

Để chỉ cài MCP server:

```sh
claude mcp add --scope user vivut -- npx -y vivut mcp
```

`claude mcp list` cho biết MCP server đã kết nối hay chưa.

### Codex {#codex}

Hai lệnh trong [bảng cài đặt](#install) cài plugin gồm MCP server và skill. Codex CLI, tiện ích IDE và ứng dụng ChatGPT trên máy tính dùng chung cấu hình này.

Để chỉ cài MCP server:

```sh
npm install -g vivut
codex mcp add vivut -- vivut mcp
```

Codex chờ MCP server khoảng 1 giây trước lượt đầu tiên. Khi dùng `npx`, công cụ của ViVút có thể chưa có trong lượt này.

`codex exec` không hỏi ý kiến người dùng được, nên từ chối `save_speech`. Để cho phép, thêm vào `~/.codex/config.toml`:

```toml
[mcp_servers.vivut.tools.save_speech]
approval_mode = "approve"
```

### Cursor {#cursor}

Từ ngày 30/11/2026, Cursor có tên mới là Grok Build. Liên kết và tệp cấu hình giữ nguyên. Để cài thủ công, thêm đoạn sau vào `~/.cursor/mcp.json`. Lệnh `grok` trong terminal cũng đọc tệp này.

```json
{
  "mcpServers": {
    "vivut": {
      "command": "npx",
      "args": ["-y", "vivut", "mcp"]
    }
  }
}
```

### VS Code {#vscode}

Liên kết trong [bảng cài đặt](#install) cài plugin gồm MCP server và skill. Để chỉ cài MCP server, dùng [liên kết này](https://vscode.dev/redirect?url=vscode%3Amcp%2Finstall%3F%257B%2522name%2522%253A%2522vivut%2522%252C%2522command%2522%253A%2522npx%2522%252C%2522args%2522%253A%255B%2522-y%2522%252C%2522vivut%2522%252C%2522mcp%2522%255D%257D), hoặc chạy **MCP: Add Server** trong Command Palette, chọn **Command (stdio)** và nhập `npx -y vivut mcp`.

### Claude Desktop {#claude-desktop}

Nếu tệp `vivut.mcpb` không tự mở, vào **Settings > Desktop app > Extensions > Manage > Advanced settings**, chọn **Install Extension…** rồi chọn tệp.

### Gemini CLI {#gemini}

`gemini mcp list` cho biết MCP server đã kết nối hay chưa. Cài skill bằng lệnh `npx skills add`, xem [Skill](#skill).

### Trợ lý khác {#other}

Phần lớn trợ lý hỗ trợ MCP nhận cấu hình dạng `mcpServers` như của [Cursor](#cursor).

## Cập nhật {#update}

| Cách cài | Cách cập nhật |
|---|---|
| `npx -y vivut mcp` | Tự dùng phiên bản mới nhất |
| `npm install -g vivut` | `npm install -g vivut@latest` |
| Plugin của Claude Code | `claude plugin marketplace update vivut`, rồi `claude plugin update vivut@vivut`, sau đó khởi động lại Claude Code |
| Plugin của Codex | `codex plugin marketplace upgrade vivut` |
| Plugin của VS Code | Chạy **Chat: Update Plugins** trong Command Palette |
| Tệp `vivut.mcpb` của Claude Desktop | Tải và cài lại |
| `npx skills add` | `npx skills update vivut-vietnamese-tts` |

## Không nghe thấy âm thanh {#no-sound}

| Hiện tượng | Cách xử lý |
|---|---|
| Trợ lý báo đã đọc nhưng không có âm thanh | MCP server phát ra loa của máy đang chạy nó. Qua SSH, trong container hoặc trên cloud thường không có loa. Yêu cầu trợ lý ghi tệp WAV |
| Linux: `There is no program on this computer that plays sound` | Cài `pulseaudio-utils`, `alsa-utils`, `pipewire-bin` hoặc `ffmpeg` |
| Trợ lý không có công cụ của ViVút | `npx` khởi động chậm hoặc không có mạng. Xem [Khởi động không qua npx](#installed) |
| Âm thanh dừng giữa chừng khi dùng `claude -p`, `codex exec` | Các lệnh này tắt MCP server khi trả lời xong. Yêu cầu trợ lý dùng `wait: true` |
| `vivut: the server for AI assistants is in the npm package` | Lệnh `vivut` của gói Python đứng trước trong `PATH`. Dùng `npx -y vivut@latest mcp` |

Trên Linux, MCP server dùng chương trình phát âm thanh đầu tiên hoạt động được. Để chọn chương trình khác, đặt biến môi trường `VIVUT_PLAYER`. Chương trình này nhận mẫu âm thanh 16 bit, một kênh, 24.000 Hz qua stdin.

## Quyền truy cập của MCP server {#access}

| Nội dung | Phạm vi |
|---|---|
| Mạng | Không kết nối, trừ khi tải ViVút Pro ở lần dùng đầu tiên. Nội dung trò chuyện, gồm cả văn bản cần đọc, vẫn được gửi đến nhà cung cấp của trợ lý |
| Tệp | Chỉ ghi tệp `.wav` tại đường dẫn mà trợ lý yêu cầu qua `save_speech`. Không ghi đè tệp có sẵn nếu không có `overwrite: true`. Trên macOS, tạo tệp tạm để phát và xoá sau khi phát |
| Chương trình | Chỉ chạy chương trình phát âm thanh của hệ điều hành: PowerShell trên Windows, `afplay` trên macOS, `paplay`, `aplay`, `pw-cat`, `ffplay` hoặc `play` trên Linux |
| Thời gian chạy | Do trợ lý khởi động và dừng cùng trợ lý |
