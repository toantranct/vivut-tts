import { ViVut } from "vivut";

const voice = ViVut.load({ edition: "pro" });
document.querySelector("button").onclick = async () =>
  (await voice).play("Họp lúc 3h, see you there!", { voice: "gia-huy" });
