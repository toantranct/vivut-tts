const MODEL = "claude-opus-5-6";
// ---8<---
import Anthropic from "@anthropic-ai/sdk";
import { ViVut } from "vivut";

const client = new Anthropic(), tts = await ViVut.load();

const answer = client.messages.stream({
  model: MODEL,
  max_tokens: 16000,
  messages: [{ role: "user", content: "Vì sao bầu trời màu xanh?" }],
});
for await (const chunk of tts.stream(answer)) speaker.write(chunk);
