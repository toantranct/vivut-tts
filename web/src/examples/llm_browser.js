import { ViVut } from "vivut";
const tts = await ViVut.load();
// ---8<---
// [[Máy chủ của bạn gọi LLM và chuyển tiếp stream.||Your server calls the LLM and forwards the stream.]]
// [[Khoá API chỉ nằm trên máy chủ, không đưa vào mã của trang.||The API key stays on the server and is never put into the page.]]
const answer = await fetch("/api/hoi", {
  method: "POST", body: "Vì sao bầu trời màu xanh?",
});
tts.play(answer);
