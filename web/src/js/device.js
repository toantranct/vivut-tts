/** "What it runs on": how fast the voice is on this very device, and what a report about it should say. */
import { load, tooOld } from './voice.js';

const root = document.querySelector('#device'), [button, copy] = root.querySelectorAll('button'), verdict = root.querySelector('[role=status]');
const table = root.querySelector('table'), cells = [...table.querySelectorAll('td')], { lang } = document.documentElement;
const RUNS = 5, SENTENCE = 'Chào bạn, mình là ViVút. Nhẹ tựa gió, nhanh như chớp, rõ từng dấu.';
const number = (x, digits = 0) => x.toLocaleString(lang, { maximumFractionDigits: digits, minimumFractionDigits: digits });

/** The sentence once: seconds of work for a second of speech, and milliseconds of work before the first sound. */
async function once(tts) {
  let work = 0, first = 0, samples = 0;
  for await (const chunk of tts.stream(SENTENCE)) {
    work += chunk.work ?? 0;
    first ||= work;
    samples += chunk.length;
  }
  return { rtf: work / 1000 / (samples / tts.sampleRate), first };
}

button.addEventListener('click', async () => {
  if (button.getAttribute('aria-disabled')) return;
  button.setAttribute('aria-disabled', true);
  button.textContent = button.dataset.busy;
  verdict.textContent = '';
  const speaker = new AudioContext(); // only to ask how long its way is
  try {
    const start = performance.now(), tts = await load(), waited = performance.now() - start, runs = [];
    await once(tts); // the first time, the browser still translates the program
    while (runs.length < RUNS) runs.push(await once(tts));
    const rtf = Math.min(...runs.map((run) => run.rtf)), first = Math.min(...runs.map((run) => run.first)), times = 1 / rtf;
    const late = (speaker.outputLatency || speaker.baseLatency || 0) * 1000;
    [root.dataset[tts.engine === 'javascript' ? 'plain' : 'simd'], `${number(waited / 1000, 1)} s`, `${number(rtf * 1000, 1)} ms`, `×${number(times, times < 9.95 ? 1 : 0)}`, `${number(first)} ms`,
      late ? `${number(late)} ms` : '–', navigator.hardwareConcurrency ? number(navigator.hardwareConcurrency) : '–'].forEach((text, i) => (cells[i].textContent = text));
    verdict.textContent = root.dataset[times > 5 ? 'fast' : times > 1.3 ? 'enough' : 'slow'].replace('{times}', number(times, times < 9.95 ? 1 : 0));
    table.hidden = copy.hidden = false;
  } catch (error) {
    console.error(error);
    verdict.textContent = root.dataset[tooOld(error) ? 'old' : 'failed'];
  } finally {
    speaker.close();
    button.removeAttribute('aria-disabled');
    button.textContent = button.dataset.again;
  }
});

copy.addEventListener('click', async () => {
  const lines = [...table.rows].map((row) => `${row.cells[0].textContent}: ${row.cells[1].textContent}`);
  await navigator.clipboard.writeText([...lines, navigator.userAgent].join('\n'));
  copy.textContent = copy.dataset.done;
});
root.hidden = false;
