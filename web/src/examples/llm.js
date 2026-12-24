import OpenAI from "openai";
import { ViVut } from "vivut";

const openai = new OpenAI(), tts = await ViVut.load();
const model = "test", messages = [{ role: "user", content: "Vì sao trời xanh?" }];
// ---8<---
const answer = await openai.chat.completions.create({
  model, messages, stream: true,
});
tts.play(answer, { voice: "kim-thanh" });
