/** The player: a text, a voice, one button, and the melody of the voice while it speaks. */
import { Score } from './score.js';
import * as speeds from './speed.js';
import { file, load, loadWhenIdle, onState, say, states, tooOld, wav } from './voice.js';

const $ = (selector) => document.querySelector(selector);
const form = $('#demo'), text = $('#text'), button = $('#speak'), readout = $('#readout'), save = $('#save'), count = $('#count'), clear = $('#clear');
const score = new Score($('#score'));
const examples = form.querySelectorAll('.examples button');
const edition = form.elements.edition, choice = $('#edition'), note = $('#edition-note'), voices = $('#voices');
const number = (x, digits = 0) => x.toLocaleString(document.documentElement.lang, { maximumFractionDigits: digits, minimumFractionDigits: digits });
const long = (ms) => (ms < 995 ? `${number(ms)} ms` : `${number(ms / 1000, 1)} ${readout.dataset.seconds}`);
const fill = (name, values) => readout.dataset[name].replace(/\{(\w+)\}/g, (_, key) => values[key]);

let speech = null, sound = [], spoken = '', heard = '', saving = ''; // `heard`: what `sound` is, once it is complete; `saving`: in which edition
let used = 'light', seed = 0; // the edition of `speech`, and how ViVút Pro reads: another number whenever the button is pressed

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

// The voices of an edition as they stand on the page, always a woman and a man of the North, then of the South. Those of ViVút Pro come with it.
const tiles = { light: [...voices.children] }, checked = ({ control }) => control.checked;
function options(wanted) {
  const data = new FormData(form);
  return { voice: tiles[wanted].find(checked)?.control.value, mood: data.get('mood') || undefined, speed: Number(data.get('speed')), ...(wanted === 'pro' && { seed }) };
}
const key = (value, chosen) => JSON.stringify([value, chosen]);
const megabytes = ({ loaded, total }) => ({ loaded: number(loaded / 1e6, 1), total: number(total / 1e6, 1) });

const offer = note.textContent, { placeholder } = text;
/** What belongs to the edition: its voices, its sample, and the line that says what there is to know. */
function showEdition() {
  const { pro } = states, { ready, failed } = pro;
  if (failed) edition.value = 'light';
  if (ready) tiles.pro ??= pro.voices.map(({ id, name, gender, region }) => {
    const tile = tiles.light[0].cloneNode(true), [words, about] = tile.lastElementChild.childNodes;
    Object.assign(tile.control, { value: id, checked: false });
    words.data = `${name} `;
    about.textContent = `${voices.dataset[gender]}, ${voices.dataset[region]}`;
    return tile;
  });
  const { value } = edition, isPro = value === 'pro', own = tiles[value], late = !own; // it is on its way
  if (own && !own[0].isConnected) {
    const at = [...voices.children].findIndex(checked);
    voices.replaceChildren(...own);
    (own[at] ?? own[0]).control.checked = true;
  }
  voices.disabled = late;
  for (const part of form.querySelectorAll('[data-edition]')) part.hidden = part.dataset.edition !== value;
  text.placeholder = isPro ? text.dataset.pro : placeholder;
  const words = note.dataset[late ? 'loading' : isPro ? 'pro' : failed ? (failed.code === 'NO_SIMD' ? 'simd' : 'failed') : ready && 'light'] ?? offer;
  if (note.textContent !== words) note.textContent = words; // it is read aloud when it changes, unlike the numbers behind it
  const { loaded, total } = megabytes(pro);
  $('#edition-loaded').textContent = late && pro.total ? `${loaded} / ${total} MB` : '';
  choice.dataset.state = late ? 'loading' : '';
  choice.style.setProperty('--loaded', pro.loaded / pro.total || 0);
}

function show() {
  showEdition();
  const busy = Boolean(speech), state = states[busy ? used : saving || used], waiting = (busy || saving) && !state.ready;
  for (const example of examples) example.setAttribute('aria-pressed', busy && spoken === example.dataset.text);
  button.dataset.state = busy && waiting ? 'loading' : busy ? 'speaking' : 'idle';
  button.querySelector('span').textContent = button.dataset[button.dataset.state];
  button.style.setProperty('--loaded', state.total ? state.loaded / state.total : 0);
  if (waiting) readout.textContent = state === states.light ? fill('load', megabytes(state)) : ''; // that of ViVút Pro is beside the choice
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
  used = edition.value;
  seed = Math.floor(Math.random() * 2 ** 32);
  let begin = '', chosen;
  const mine = (speech = say(value, () => (chosen = options(used)), {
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
      if (numbers.waited && !numbers.load) readout.textContent = ''; // nothing is being loaded for it any more
      if (numbers.failed) {
        console.error(numbers.failed);
        if (numbers.failed === states.pro.failed) return; // this is said beside the choice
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
      if (!speech && !saving && used === 'light') speeds.measure(text.defaultValue);
    },
  }, used));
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
form.addEventListener('change', ({ target: { name } }) => {
  if (name === 'edition') {
    if (edition.value === 'pro') load('pro').catch(() => {}); // `show` tells what went wrong
    if (!states[used].ready) speech?.stop(); // it waits for the other one
    show();
  }
  if (['edition', 'voice', 'mood', 'speed'].includes(name) && pointer && spoken) speak();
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
  const value = text.value.trim(), wanted = edition.value;
  if (saving) return;
  if (!value) return text.focus();
  const busy = (now) => {
    saving = now;
    save.toggleAttribute('aria-disabled', now);
    save.querySelector('span').textContent = now ? save.dataset.busy : save.dataset.idle;
    show();
  };
  speeds.cancel();
  busy(wanted);
  try {
    // What has just been heard is the file already.
    const href = URL.createObjectURL(tiles[wanted] && heard === key(value, options(wanted)) ? wav(sound) : await file(value, () => options(wanted), wanted));
    Object.assign(document.createElement('a'), { href, download: nameOf(value) }).click();
    setTimeout(() => URL.revokeObjectURL(href), 60000);
    if (!speech) readout.textContent = fill('saved', { name: nameOf(value) });
  } catch (error) {
    console.error(error);
    readout.textContent = error === states.pro.failed ? '' : readout.dataset.failed;
  }
  busy('');
});

fit();
onState(show);
// The voice is fetched at the first sign of interest, or when the page has nothing else to do.
for (const event of ['pointerenter', 'focus', 'touchstart']) button.addEventListener(event, () => load(edition.value).catch(() => {}), { once: true, passive: true });
text.addEventListener('focus', () => load().catch(() => {}), { once: true });
loadWhenIdle();
document.documentElement.dataset.alive = ''; // see old.js
