/** Six words that differ only in their tone, with the pitch of the voice drawn as a stroke. */
import { sayAloud } from './aloud.js';
import { outline, strokes } from './score.js';

const root = document.querySelector('#tones'), choice = document.querySelector('#tone-voice'), note = document.querySelector('#tone-note');
const line = document.querySelector('#tone-state');
const melodies = JSON.parse(document.querySelector('#tone-melodies').textContent);
const WIDE = 150, HIGH = 155, SECOND = 300, THICK = 17; // of the drawing
const TOP = 11, BOTTOM = -8; // semitones above and below the level tone

const middle = (a) => [...a].sort((x, y) => x - y)[a.length >> 1];
const voice = () => choice.querySelector('input:checked').value;
const svg = (name, attributes) => {
  const element = document.createElementNS('http://www.w3.org/2000/svg', name);
  for (const [key, value] of Object.entries(attributes)) element.setAttribute(key, value);
  return element;
};

function draw() {
  const words = melodies[voice()], level = strokes(words.ma.pitch, words.ma.level), usual = middle(level.flatMap(({ y }) => y));
  const toY = (y) => 10 + ((TOP - Math.max(BOTTOM, Math.min(TOP, y - usual))) / (TOP - BOTTOM)) * (HIGH - 20);
  for (const button of root.children) {
    const { pitch, level } = words[button.dataset.word], found = strokes(pitch, level);
    const begin = found[0].from * 0.01, end = (found.at(-1).from + found.at(-1).y.length) * 0.01, left = (WIDE - (end - begin) * SECOND) / 2;
    const d = found.map((stroke) => outline(stroke, { x: (s) => left + (s - begin - 0.0144) * SECOND, toY, thick: THICK })).join('');
    const drawing = button.querySelector('svg');
    drawing.setAttribute('viewBox', `0 0 ${WIDE} ${HIGH}`);
    button.disabled = false;
    drawing.replaceChildren(svg('path', { class: 'usual', d: `M0 ${toY(usual)}H${WIDE}` }), svg('path', { class: 'later', d }), svg('path', { class: 'now', d }));
    button.place = (seconds) => ((left + (seconds - begin) * SECOND) / WIDE) * 100;
  }
  note.firstElementChild.textContent = note.dataset[/mai-anh|duc-tri/.test(voice()) ? 'north' : 'south'];
}

root.addEventListener('click', ({ target }) => {
  const button = target.closest('button');
  if (!button) return;
  const show = (percent) => (button.querySelector('.now').style.clipPath = percent > 100 ? '' : `inset(-10% ${100 - Math.max(0, percent)}% -10% -10%)`);
  sayAloud(`${button.dataset.word}.`, { voice: voice() }, { button, line }, {
    first() {
      button.setAttribute('data-playing', '');
      show(0);
    },
    frame: (seconds) => show(button.place(seconds)),
    end() {
      button.removeAttribute('data-playing');
      show(101);
    },
  });
});
choice.addEventListener('change', draw);
draw();
