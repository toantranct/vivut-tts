import { ViVut } from "vivut";

const voice = ViVut.load();
document.querySelector("button").onclick = async () =>
  (await voice).play("Xin chào! Hôm nay bạn thế nào?");
