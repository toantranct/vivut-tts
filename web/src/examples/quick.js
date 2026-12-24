const btn = document.querySelector("button");
// ---8<---
import { ViVut } from "vivut";
const voice = ViVut.load();
btn.onclick = async () =>
  (await voice).play("Xin chào!");
