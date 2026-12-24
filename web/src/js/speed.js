/**
 * The device of the visitor in the comparison of speed: its row, its place between the others, the scale.
 *
 * It is measured like the others, without a sound: the sentence is made once to warm up, then RUNS times, and
 * the best values count. The Worker itself takes the time (`work`), so that messages and the loudspeaker
 * are not in it.
 */
import { load } from './voice.js';

const table = document.querySelector('.speeds'), row = document.querySelector('#here'), invite = document.querySelector('#yours');
const RUNS = Number(invite.dataset.runs);
const button = invite.querySelector('button'), result = invite.querySelector('p'), { lang } = document.documentElement;
const number = (x, digits = 0) => x.toLocaleString(lang, { maximumFractionDigits: digits, minimumFractionDigits: digits });
const times = (x) => number(x, x < 9.95 ? 1 : 0);

/** Another end of the scale: everything with data-x moves. */
function scale(max) {
  for (const mark of table.querySelectorAll('[data-x]')) {
    const at = `${(mark.dataset.x / max) * 100}%`;
    for (const name of { rect: ['width'], line: ['x1', 'x2'], text: ['x'] }[mark.tagName]) mark.setAttribute(name, at);
  }
}

/** `rtf`, and milliseconds to the first sound. */
function show({ rtf, first }) {
  const fast = 1 / rtf;
  const next = [...table.tBodies[0].rows].find((one) => one !== row && Number(one.dataset.times) < fast);
  row.parentNode.insertBefore(row, next ?? null);
  row.querySelector('.fast').textContent = `×${times(fast)}`;
  row.querySelector('rect').dataset.x = fast;
  row.querySelector('.first').lastChild.data = ` ${number(first)} ms`;
  row.hidden = false;
  scale(Math.max(Number(table.dataset.max), Math.ceil(fast / 10) * 10));
  result.textContent = result.dataset.done.replace('{times}', times(fast)).replace('{first}', number(first));
}

// The picture of speed and clarity: the values of the dot under the pointer or finger
const told = document.querySelector('#told');
for (const dot of document.querySelectorAll('.map .touch')) {
  dot.addEventListener('pointerenter', () => {
    document.querySelector('.map [data-on]')?.removeAttribute('data-on');
    dot.parentNode.setAttribute('data-on', '');
    told.textContent = dot.dataset.says;
  });
}

let abort = null, done = false;

async function once(tts, text, signal) {
  let work = 0, first = 0, samples = 0;
  for await (const chunk of tts.stream(text, { voice: 'mai-anh', signal })) {
    work += chunk.work;
    first ||= work;
    samples += chunk.length;
  }
  return { rtf: work / 1000 / (samples / tts.sampleRate), first };
}

/** Somebody wants to hear something: that comes first, and it would spoil the numbers. */
export const cancel = () => abort?.abort();

/** `again`: also if there are numbers already. */
export async function measure(text, again = false) {
  if (abort || (done && !again)) return;
  const { signal } = (abort = new AbortController()), before = result.textContent;
  button.setAttribute('aria-disabled', true); // not `disabled`: that would lose the focus
  button.textContent = button.dataset.busy;
  try {
    const tts = await load(), runs = [];
    signal.throwIfAborted();
    await once(tts, text, signal);
    while (runs.length < RUNS) runs.push(await once(tts, text, signal));
    // The package can speak on the main thread when Workers are unavailable.
    // That mode supplies no work times. Never insert an unmeasured row or rescale to NaN.
    if (runs.some(({ rtf, first }) => !Number.isFinite(rtf) || rtf <= 0 || !Number.isFinite(first))) {
      result.textContent = result.dataset.unavailable;
      return;
    }
    show({ rtf: Math.min(...runs.map(({ rtf }) => rtf)), first: Math.min(...runs.map(({ first }) => first)) });
    done = true;
  } catch (error) {
    if (!signal.aborted) console.error(error);
    result.textContent = signal.aborted ? before : result.dataset.failed;
  } finally {
    abort = null;
    button.removeAttribute('aria-disabled');
    button.textContent = done ? button.dataset.again : button.dataset.idle;
  }
}

export function start(text) {
  invite.hidden = false;
  button.addEventListener('click', () => measure(text, true));
}
