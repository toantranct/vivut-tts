import { ViVut } from "vivut";
const tts = await ViVut.load();
// ---8<---
const playing = tts.play("Hẹn bạn 7h30 tối thứ Bảy ở hồ Gươm.");

function show() {
  const word = playing.words.findLast(({ start }) => start <= playing.currentTime);
  document.querySelector("#phu-de").textContent = word?.text ?? "";
  requestAnimationFrame(show);
}
show();
