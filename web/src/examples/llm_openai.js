const MODEL = "test";
// ---8<---
import OpenAI from "openai";
import { ViVut } from "vivut";

const client = new OpenAI(), tts = await ViVut.load();

const answer = await client.chat.completions.create({
  model: MODEL,
  messages: [{ role: "user", content: "Vì sao bầu trời màu xanh?" }],
  stream: true,
});
for await (const chunk of tts.stream(answer)) speaker.write(chunk);
