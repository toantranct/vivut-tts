import { ViVut } from "vivut";
const tts = await ViVut.load(), answer = "Vì sao bầu trời màu xanh?", microphone = new EventTarget();
// ---8<---
const playing = tts.play(answer);

microphone.addEventListener("speech", () => {
  playing.stop();  // [[dừng sau khoảng 10 ms||silent after about 10 ms]]
  const heard = playing.words.filter(({ end }) => end <= playing.currentTime);
  remember(heard.map(({ text }) => text).join(" "));
});
