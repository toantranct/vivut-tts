/** An answer that arrives word by word, like that of a language model, while the voice reads it already. */
import { say } from './voice.js';

const answer = document.querySelector('#answer'), button = document.querySelector('#write'), result = document.querySelector('#times-result');
const [textBar, soundBar] = document.querySelectorAll('#times dd');
const text = answer.textContent, number = (x) => x.toLocaleString(document.documentElement.lang, { maximumFractionDigits: 1, minimumFractionDigits: 1 });
const WAIT = 400, EACH = 85; // milliseconds to the first word, and from one to the next
const LONGEST = 13; // initial time scale in seconds, extended for slow loads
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
  const began = performance.now(), seconds = () => (performance.now() - began) / 1000;
  const spoken = [];
  let first = 0, last = 0, sound = 0, arrived = 0, over = false;
  answer.dataset.state = 'busy';
  document.querySelector('#times').dataset.state = 'shown';
  for (const span of spans) span.className = '';
  result.textContent = '';
  bar(textBar, 0, 0);
  bar(soundBar, 0, 0);

  async function* stream() {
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

  speech = say(stream(), { voice: 'mai-anh' }, {
    first: () => (sound = seconds()),
    chunk: (samples) => spoken.push(...(samples.words ?? [])),
    frame(now) {
      spoken.forEach(({ start }, i) => now >= start && spans[i] && (spans[i].className = 'there said'));
      const elapsed = seconds(), scale = Math.max(LONGEST, elapsed);
      bar(textBar, first, last, scale);
      bar(soundBar, sound, elapsed, scale);
    },
    silent: (why) => (result.textContent = document.querySelector('#readout').dataset[why]),
    end({ stopped, blocked, failed }) {
      over = true;
      speech = null;
      button.textContent = button.dataset.idle;
      delete answer.dataset.state;
      if (stopped || blocked || failed) return;
      result.textContent = result.dataset.text.replace('{sound}', number(sound)).replace('{text}', number(last));
    },
  });
  button.textContent = button.dataset.busy;
}

button.addEventListener('click', () => (speech ? speech.stop() : play()));
