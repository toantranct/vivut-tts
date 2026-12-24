/** The player: a text, a voice, one button, and the melody of the voice while it speaks. */
import { Score } from './score.js';
import * as speeds from './speed.js';
import { file, load, loadWhenIdle, onState, say, state, tooOld, wav } from './voice.js';

const $ = (selector) => document.querySelector(selector);
const form = $('#demo'), text = $('#text'), button = $('#speak'), readout = $('#readout'), save = $('#save'), count = $('#count'), clear = $('#clear');
const score = new Score($('#score'));
const examples = form.querySelectorAll('.examples button');
const number = (x, digits = 0) => x.toLocaleString(document.documentElement.lang, { maximumFractionDigits: digits, minimumFractionDigits: digits });
const long = (ms) => (ms < 995 ? `${number(ms)} ms` : `${number(ms / 1000, 1)} ${readout.dataset.seconds}`);
const fill = (name, values) => readout.dataset[name].replace(/\{(\w+)\}/g, (_, key) => values[key]);

let speech = null, sound = [], spoken = '', heard = '', saving = false; // `heard`: what `sound` is, once it is complete

const preview = JSON.parse($('#first-melody').textContent);
score.load(preview);

// Never leave the previous sentence's words under a newly edited text.
function syncScore() {
  if (speech) return;
  const value = text.value.trim();
  if (score.rest ? value === text.defaultValue : value === spoken) return;
  if (value === text.defaultValue) score.load(preview);
  else if (score.words.length) {
    score.reset();
    score.draw();
  }
}

/** The text in letters as large as there is room for, and how long it is. */
function fit() {
  const { value: { length }, maxLength } = text;
  form.dataset.size = length <= 180 ? 'l' : length <= 420 ? 'm' : 's';
  text.parentNode.dataset.value = `${text.value} `; // its copy gives the field its height
  count.textContent = `${number(length)} / ${number(maxLength)}`;
  count.toggleAttribute('data-near', length > maxLength * 0.9);
  clear.hidden = !length;
}

function options() {
  const data = new FormData(form);
  return { voice: data.get('voice'), mood: data.get('mood') || undefined, speed: Number(data.get('speed')) };
}
const key = (value, chosen) => JSON.stringify([value, chosen]);

function show() {
  const busy = Boolean(speech), waiting = (busy || saving) && !state.ready;
  for (const example of examples) example.setAttribute('aria-pressed', busy && spoken === example.dataset.text);
  button.dataset.state = busy && waiting ? 'loading' : busy ? 'speaking' : 'idle';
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
  heard = '';
  let begin = '';
  const chosen = options(), mine = (speech = say(value, chosen, {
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
      syncScore();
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
      if (!numbers.stopped) heard = key(value, chosen);
      if (!speech && !saving) speeds.measure(text.defaultValue);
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
  syncScore();
  const translation = $('#translation');
  if (translation) translation.hidden = true;
  if (text.value.length < text.maxLength && readout.textContent === kept) readout.textContent = promise;
});
// The browser cuts what is too long without a word.
const promise = readout.textContent, kept = fill('kept', { most: number(text.maxLength) });
function added(piece = '') {
  const { value, selectionStart, selectionEnd, maxLength } = text;
  if (value.length - (selectionEnd - selectionStart) + piece.replace(/\r\n/g, '\n').length > maxLength) readout.textContent = kept;
}
text.addEventListener('paste', ({ clipboardData }) => added(clipboardData?.getData('text/plain')));
text.addEventListener('drop', ({ dataTransfer }) => added(dataTransfer?.getData('text/plain')));
form.addEventListener('keydown', (event) => {
  if (event.key !== 'Enter' || !(event.ctrlKey || event.metaKey) || event.isComposing) return;
  event.preventDefault();
  form.requestSubmit();
});

// Another voice, mood or speed is heard at once when it is pressed or the slider is let go; with the keys it is only chosen.
let pointer = false;
form.addEventListener('pointerdown', () => (pointer = true));
form.addEventListener('keydown', () => (pointer = false));
form.addEventListener('change', ({ target }) => {
  if ((target.name === 'voice' || target.name === 'mood' || target.name === 'speed') && pointer && spoken) speak();
});
const speed = form.elements.speed, shown = $('#speed-value');
speed.addEventListener('input', () => (shown.textContent = `${number(Number(speed.value), 1)}×`));

for (const example of examples) {
  example.addEventListener('click', () => {
    if (speech && spoken === example.dataset.text) return speech.stop();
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

clear.addEventListener('click', () => {
  speech?.stop();
  text.value = '';
  text.dispatchEvent(new Event('input'));
  text.focus();
});

/** "Xin chào, mình là ViVút. Hẹn bạn" -> "xin-chao-minh-la-vivut-hen.wav" */
const nameOf = (value) => `${value.replace(/\[[^\]]*\]/g, ' ').normalize('NFD').replace(/\p{M}/gu, '').replace(/đ/gi, 'd').toLowerCase().match(/[a-z0-9]+/g)?.slice(0, 6).join('-').slice(0, 48) ?? 'vivut'}.wav`;

save.addEventListener('click', async () => {
  const value = text.value.trim(), chosen = options();
  if (saving) return;
  if (!value) return text.focus();
  const busy = (now) => {
    saving = now;
    save.toggleAttribute('aria-disabled', now);
    save.querySelector('span').textContent = now ? save.dataset.busy : save.dataset.idle;
    show();
  };
  speeds.cancel();
  busy(true);
  try {
    // What has just been heard is the file already.
    const href = URL.createObjectURL(heard === key(value, chosen) ? wav(sound) : await file(value, chosen));
    Object.assign(document.createElement('a'), { href, download: nameOf(value) }).click();
    setTimeout(() => URL.revokeObjectURL(href), 60000);
    if (!speech) readout.textContent = fill('saved', { name: nameOf(value) });
  } catch (error) {
    console.error(error);
    readout.textContent = readout.dataset.failed;
  }
  busy(false);
});

fit();
onState(show);
// The voice is fetched at the first sign of interest, or when the page has nothing else to do.
for (const event of ['pointerenter', 'focus', 'touchstart']) button.addEventListener(event, () => load().catch(() => {}), { once: true, passive: true });
text.addEventListener('focus', () => load().catch(() => {}), { once: true });
loadWhenIdle();
document.documentElement.dataset.alive = ''; // see old.js
