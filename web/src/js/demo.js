/** The first screen: a sentence, a voice, one button, and the melody of the voice while it speaks. */
import { Score } from './score.js';
import * as speeds from './speed.js';
import { load, loadWhenIdle, onState, say, state, tooOld, wav } from './voice.js';

const $ = (selector) => document.querySelector(selector);
const form = $('#demo'), text = $('#text'), button = $('#speak'), readout = $('#readout'), save = $('#save');
const score = new Score($('#score'));
const number = (x, digits = 0) => x.toLocaleString(document.documentElement.lang, { maximumFractionDigits: digits, minimumFractionDigits: digits });
const long = (ms) => (ms < 995 ? `${number(ms)} ms` : `${number(ms / 1000, 1)} ${readout.dataset.seconds}`);
const fill = (name, values) => readout.dataset[name].replace(/\{(\w+)\}/g, (_, key) => values[key]);

let speech = null, sound = [], spoken = '';

score.load(JSON.parse($('#first-melody').textContent));

/** The text in letters as large as there is room for. */
function fit() {
  const { length } = text.value;
  form.dataset.size = length <= 90 ? 'l' : length <= 240 ? 'm' : 's';
  text.parentNode.dataset.value = `${text.value} `; // its copy gives the field its height
}

function options() {
  const data = new FormData(form);
  return { voice: data.get('voice'), mood: data.get('mood') || undefined, speed: Number(data.get('speed')) };
}

function show() {
  const busy = Boolean(speech), waiting = busy && !state.ready;
  button.dataset.state = waiting ? 'loading' : busy ? 'speaking' : 'idle';
  button.querySelector('span').textContent = button.dataset[button.dataset.state];
  button.style.setProperty('--loaded', state.total ? state.loaded / state.total : 0);
  if (waiting) readout.textContent = fill('load', { loaded: number(state.loaded / 1e6, 1), total: number(state.total / 1e6, 1) });
}

function speak() {
  speeds.cancel();
  speech?.stop();
  const value = text.value.trim();
  if (!value) return text.focus();
  score.reset();
  sound = [];
  spoken = value;
  save.hidden = true;
  let begin = '';
  const mine = (speech = say(value, options(), {
    first(numbers) {
      begin = numbers.waited ? fill('loaded', { load: long(numbers.load), first: long(numbers.first) }) : fill('first', { first: long(numbers.first) });
      readout.textContent = begin;
      show();
    },
    chunk(samples) {
      sound.push(samples);
      score.add(samples, samples.words);
      if (score.now < 0) score.show(0);
    },
    frame: (now) => score.show(now),
    silent: (why) => (readout.textContent = readout.dataset[why]),
    end(numbers) {
      if (speech === mine) speech = null;
      show();
      if (numbers.failed) {
        console.error(numbers.failed);
        const old = tooOld(numbers.failed);
        readout.textContent = old ? '' : readout.dataset.failed;
        $('#too-old').hidden = !old;
        return;
      }
      if (numbers.blocked) return; // `silent` has said it
      if (!numbers.stopped) score.show(score.seconds);
      if (!numbers.seconds && !numbers.stopped) readout.textContent = readout.dataset.empty;
      if (!numbers.compute) return;
      const times = number((numbers.seconds * 1000) / numbers.compute);
      readout.textContent = `${begin} ${fill('done', { seconds: number(numbers.seconds, 1), compute: long(numbers.compute), times })}`;
      save.hidden = false;
      if (!speech) speeds.measure(text.defaultValue);
    },
  }));
  score.now = -1;
  show();
}

form.addEventListener('submit', (event) => {
  event.preventDefault();
  if (speech) speech.stop();
  else speak();
});
// Its own sentence, whatever stands in the field: so the numbers can be compared.
speeds.start(text.defaultValue);
text.addEventListener('input', () => {
  fit();
  const translation = $('#translation');
  if (translation) translation.hidden = true;
  if (text.value.trim() !== spoken) document.body.removeAttribute('data-example');
});
text.addEventListener('keydown', (event) => {
  if (event.key === 'Enter' && (event.ctrlKey || event.metaKey)) form.requestSubmit();
});
document.addEventListener('keydown', (event) => {
  if (event.key === 'Escape') speech?.stop();
});

// Another voice or mood is heard at once when it is pressed; with the keys it is only chosen.
let pointer = false;
form.addEventListener('pointerdown', () => (pointer = true));
form.addEventListener('keydown', () => (pointer = false));
form.addEventListener('change', ({ target }) => {
  if ((target.name === 'voice' || target.name === 'mood') && pointer && spoken) speak();
});
const speed = form.elements.speed, shown = $('#speed-value');
speed.addEventListener('input', () => (shown.textContent = `${number(Number(speed.value), 1)}×`));

for (const example of form.querySelectorAll('[data-text]')) {
  example.addEventListener('click', () => {
    text.value = example.dataset.text;
    const translation = $('#translation');
    if (translation) {
      translation.hidden = false;
      translation.textContent = example.dataset.translation ?? '';
    }
    const mood = form.querySelector('[name=mood][value=""]');
    if (mood) mood.checked = true;
    fit();
    speak();
  });
}

save.addEventListener('click', () => {
  const link = Object.assign(document.createElement('a'), { href: URL.createObjectURL(wav(sound)), download: 'giong-doc.wav' });
  link.click();
  setTimeout(() => URL.revokeObjectURL(link.href), 60000);
});

fit();
onState(show);
// The voice is fetched at the first sign of interest, or when the page has nothing else to do.
for (const event of ['pointerenter', 'focus', 'touchstart']) button.addEventListener(event, () => load().catch(() => {}), { once: true, passive: true });
text.addEventListener('focus', () => load().catch(() => {}), { once: true });
loadWhenIdle();
document.documentElement.dataset.alive = ''; // see old.js
