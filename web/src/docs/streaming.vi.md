---
title: Streaming từ LLM
description: Truyền trực tiếp stream văn bản của OpenAI, Gemini, Anthropic, Ollama hoặc Vercel AI SDK vào ViVút để tạo giọng nói khi LLM đang trả lời.
---
# Streaming từ LLM

ViVút nhận trực tiếp stream văn bản của mô hình ngôn ngữ (LLM) và tạo âm thanh trong khi LLM đang trả lời. Truyền nguyên đối tượng stream của thư viện vào `tts.stream()`, không cần tự cắt câu hay gom văn bản.

ViVút đọc một từ khi đã có đủ ngữ cảnh phía sau, nên ngữ điệu giống như khi đọc cả câu. Khi LLM trả lời chậm hơn tốc độ đọc, ViVút nghỉ ở cuối một cụm từ.

Trong các ví dụ, `MODEL` là tên LLM cần dùng, `speaker` là thiết bị phát âm thanh, xem [Phát âm thanh trong Python](#speaker).

## OpenAI {#openai}

{{tabs:Python=llm_openai.py|JavaScript=llm_openai.js}}

Với Responses API:

{{example:llm_responses.py}}

## Gemini {#gemini}

{{tabs:Python=llm_gemini.py|JavaScript=llm_gemini.js}}

## Anthropic {#anthropic}

{{tabs:Python=llm_anthropic.py|JavaScript=llm_anthropic.js}}

## Vercel AI SDK {#ai-sdk}

Truyền kết quả của `streamText`. Không truyền riêng `textStream`, vì `textStream` không báo lỗi của LLM.

{{example:llm_ai_sdk.js}}

## Ollama, vLLM và nguồn văn bản khác {#local}

Ollama, llama.cpp, vLLM và LM Studio có API tương thích với OpenAI:

{{example:llm_local.py}}

Gói Python nhận thêm stream của LangChain, LangGraph (`stream_mode="messages"`), LlamaIndex, Mistral, Cohere và Amazon Bedrock. Gói JavaScript nhận thêm stream của LangChain và LangGraph (`streamMode: "messages"`).

`stream` cũng nhận mọi iterable trả về chuỗi, ví dụ một generator:

{{example:strings.py}}

## Trình duyệt {#browser}

Truyền trực tiếp `fetch(…)` vào `play`, không dùng `await`. Trên iPhone, Safari chỉ cho phép bắt đầu phát âm thanh ngay trong lần chạm, nên phải gọi `play` trước khi chờ câu trả lời.

ViVút đọc được văn bản thường, server-sent events của các nhà cung cấp và JSON Lines của Ollama.

{{example:llm_browser.js}}

## asyncio {#async}

Dùng `astream` với client bất đồng bộ:

{{example:llm_async.py}}

## Dừng khi người dùng ngắt lời {#stop}

`stop` dừng âm thanh và đóng stream của LLM. `words` cho biết người dùng đã nghe đến từ nào:

{{example:stop.js}}

Trong Python, thoát khỏi vòng lặp `for` để dừng.

## Prompt cho câu trả lời được đọc thành tiếng {#prompt}

Bản nhẹ chỉ đọc tiếng Việt, và câu trả lời dài có nhiều danh sách không phù hợp để nghe. Thêm vào system prompt:

```text
Trả lời bằng tiếng Việt. Câu trả lời sẽ được đọc thành tiếng, nên viết câu ngắn như đang nói chuyện.
Mở đầu bằng một câu rất ngắn. Không dùng bảng, danh sách, công thức LaTeX hay emoji.
Khi thật sự hợp, có thể chèn [cười] hoặc [thở dài].
```

Khi LLM tạm dừng, ví dụ để gọi công cụ, ViVút đọc câu đã có dấu kết thúc sau khoảng 0,4 giây im lặng. Từ cuối của câu chưa có dấu kết thúc được đọc sau 1,4 đến 2 giây. Con số ở cuối văn bản được đọc sau 5 giây, vì phần còn lại của số có thể đến sau. Nên yêu cầu LLM viết trọn câu, có dấu chấm và không kết thúc bằng số, trước khi gọi công cụ.

Trong stream, ViVút bỏ qua ký hiệu Markdown, thẻ HTML, khối mã, URL và emoji. Công thức LaTeX được đọc từng ký hiệu. Khi `text` là một chuỗi, URL và công thức được đọc thành lời.

## Phát âm thanh trong Python {#speaker}

`stream` trả về các mảng `float32`, 24.000 mẫu mỗi giây, một kênh. Phát bằng gói `sounddevice`:

```python
import sounddevice

speaker = sounddevice.OutputStream(samplerate=24000, channels=1)
speaker.start()
```

`speaker.write` chờ khi bộ đệm của loa đã đầy, nên vòng lặp chạy theo tốc độ phát.
