/** An answer that arrives word by word, like that of a language model, while the voice reads it already. */
import { sayAloud } from './aloud.js';
import { state } from './voice.js';

const answer = document.querySelector('#answer'), button = document.querySelector('#write'), result = document.querySelector('#times-result'), times = document.querySelector('#times');
const [textBar, soundBar] = document.querySelectorAll('#times dd');
const text = answer.textContent, number = (x) => x.toLocaleString(document.documentElement.lang, { maximumFractionDigits: 1, minimumFractionDigits: 1 });
const WAIT = 400, EACH = 85; // milliseconds to the first word, and from one to the next
const LONGEST = 13; // initial time scale in seconds, extended for slow devices
let speech = null;

/** The words of the answer. Tags for moods are not shown. */
const words = text.replace(/\[[^\]]*\]\s*/g, '').split(' ');
answer.replaceChildren(...words.flatMap((word) => [Object.assign(document.createElement('span'), { textContent: word }), ' ']));
const spans = [...answer.children];

function bar(element, from, to, scale = LONGEST) {
  element.firstElementChild.style.transform = `translateX(${(from / scale) * 100}%) scaleX(${Math.max(0, to - from) / scale})`;
  element.lastElementChild.textContent = to > 0 ? `${number(from)} – ${number(to)} s` : '';
}

function play() {
  let began = performance.now();
  const seconds = () => (performance.now() - began) / 1000;
  const spoken = [];
  let first = 0, last = 0, sound = 0, arrived = 0, over = false;

  /** Only when the voice is there does the answer begin to arrive. Until then it stays, and the line under it says what is loaded. */
  async function* stream() {
    if (over) return;
    began = performance.now();
    answer.dataset.state = 'busy';
    times.dataset.state = 'shown';
    for (const span of spans) span.className = '';
    bar(textBar, 0, 0);
    bar(soundBar, 0, 0);
    button.textContent = button.dataset.busy;
    const pieces = text.match(/\S+\s*/g);
    await new Promise((r) => setTimeout(r, WAIT));
    for (const piece of pieces) {
      if (over) return;
      first ||= seconds();
      last = seconds();
      if (!piece.startsWith('[')) spans[arrived++].className = 'there';
      yield piece;
      await new Promise((r) => setTimeout(r, EACH * (0.4 + 1.2 * Math.random())));
    }
  }

  times.dataset.state = 'message';
  speech = sayAloud(stream(), { voice: 'mai-anh' }, { button, line: result }, {
    first: () => (sound = seconds()),
    chunk: (samples) => spoken.push(...(samples.words ?? [])),
    frame(now) {
      spoken.forEach(({ start }, i) => now >= start && spans[i] && (spans[i].className = 'there said'));
      const elapsed = seconds(), scale = Math.max(LONGEST, elapsed);
      bar(textBar, first, last, scale);
      bar(soundBar, sound, elapsed, scale);
    },
    end({ stopped, blocked, failed }) {
      over = true;
      speech = null;
      button.textContent = button.dataset.idle;
      delete answer.dataset.state;
      if (stopped || blocked || failed) return;
      result.textContent = result.dataset.text.replace('{sound}', number(sound)).replace('{text}', number(last));
    },
  });
  button.textContent = button.dataset[state.ready ? 'busy' : 'loading'];
}

button.addEventListener('click', () => (speech ? speech.stop() : play()));
