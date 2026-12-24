const { MockLanguageModelV4, simulateReadableStream } = await import("ai/test");
const usage = { inputTokens: { total: 5 }, outputTokens: { total: 30 } };
const model = new MockLanguageModelV4({ doStream: async () => ({ stream: simulateReadableStream({ chunks: [
  { type: "text-start", id: "1" }, ..."Vì ánh sáng xanh bị tán xạ nhiều hơn các màu khác.".split(/(?= )/).map((delta) => ({ type: "text-delta", id: "1", delta })),
  { type: "text-end", id: "1" }, { type: "finish", finishReason: { unified: "stop", raw: "stop" }, usage },
] }) }) });
// ---8<---
import { streamText } from "ai";
import { ViVut } from "vivut";

const tts = await ViVut.load();
const answer = streamText({ model, prompt: "Vì sao bầu trời màu xanh?" });
for await (const chunk of tts.stream(answer)) speaker.write(chunk);
