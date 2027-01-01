/**
 * The melody of a voice as brush strokes with the words under them, like lyrics under notes.
 * The preview is inked. During playback, what has been spoken gets its colour, and a dot as large
 * as the voice is loud goes along its line.
 *
 *     const score = new Score(canvas);
 *     score.add(samples, words);    // sound at 24 kHz, and [{ text, start, end }] in seconds if known
 *     score.show(seconds);          // draw it with the voice at this place
 */
import { BEFORE, Melody, STEP } from './pitch.js';

const HIGH = 11, LOW = -8; // semitones around the usual pitch of the voice that fit into the picture
const SLICE = 4; // milliseconds of measuring in one frame, so that the page stays smooth

const mean = (a) => a.reduce((x, y) => x + y, 0) / a.length;
const median = (a) => [...a].sort((x, y) => x - y)[a.length >> 1] ?? 0;
const between = (x, low, high) => Math.max(low, Math.min(high, x));

/**
 * One stroke for each stretch of voice: [{ from, y: semitones above 100 Hz, level }], cut where words
 * begin (`cuts`), without the quiet ends and without single errors of the measurement.
 */
export function strokes(pitch, level, from = 0, to = pitch.length, cuts = []) {
  const out = [];
  for (let i = from; i < to; i++) {
    if (!pitch[i]) continue;
    let stop = i + 1, end = i + 1;
    while (stop < to && (pitch[stop] || (stop + 1 < to && pitch[stop + 1]))) stop++;
    // A word begins while the voice goes on; but the last sound of the word before is no stroke of its own.
    while (end < stop && !(cuts.includes(end) && stop - end > 7 && end - i > 3)) end++;
    const next = end, enough = 0.25 * Math.max(...level.slice(i, end));
    while (level[i] < enough) i++;
    while (level[end - 1] < enough) end--;
    const n = end - i;
    if (n >= 4) {
      const hz = pitch.slice(i, end), near = n < 14 ? 1 : 2;
      const around = (a, k, by) => a.slice(Math.max(0, k - by), k + by + 1);
      const y = hz.map((x, k) => {
        const usual = median(around(hz, k, 3).filter(Boolean)), octaves = x ? Math.round(Math.log2(x / usual)) : 0;
        return 12 * (Math.log2((x || usual) / 100) - octaves); // an octave off is a mistake
      });
      const calm = y.map((_, k) => median(around(y, k, near)));
      out.push({ from: i, y: calm.map((_, k) => mean(around(calm, k, near))), level: level.slice(i, end) });
    }
    i = next - 1;
  }
  return out;
}

/** The outline of a stroke as an SVG path: thick where the voice is loud, thin at both ends. */
export function outline({ from, y, level }, { x, toY, thick }) {
  const n = y.length, up = [], down = [], step = x(STEP) - x(0);
  for (let k = 0; k < n; k++) {
    const ends = Math.min(1, (Math.min(k, n - 1 - k) + 0.3) / Math.min(5, n / 3));
    const half = Math.max(0.4, (thick / 2) * ends * Math.min(1, level[k] * 1.7) ** 0.6);
    const at = x((from + k) * STEP + BEFORE), a = Math.max(k - 1, 0), b = Math.min(k + 1, n - 1);
    const slope = (toY(y[b]) - toY(y[a])) / ((b - a) * step), long = Math.hypot(1, slope);
    up.push([at + (half * slope) / long, toY(y[k]) - half / long]);
    down.push([at - (half * slope) / long, toY(y[k]) + half / long]);
  }
  const all = [...up, ...down.reverse()], middle = ([a, b], [c, d]) => `${((a + c) / 2).toFixed(1)} ${((b + d) / 2).toFixed(1)}`;
  return `M${middle(all.at(-1), all[0])}${all.map((p, i) => `Q${p[0].toFixed(1)} ${p[1].toFixed(1)} ${middle(p, all[(i + 1) % all.length])}`).join('')}Z`;
}

/** The first of a sorted list for which `test` is true, or its length. */
function firstOf(list, test) {
  let low = 0, high = list.length;
  while (low < high) {
    const middle = (low + high) >> 1;
    if (test(list[middle])) high = middle;
    else low = middle + 1;
  }
  return low;
}

export class Score {
  constructor(canvas) {
    this.canvas = canvas;
    this.context = canvas.getContext('2d');
    this.still = matchMedia('(prefers-reduced-motion: reduce)');
    this.now = -1;
    this.reset();
    new ResizeObserver(() => this.resize()).observe(canvas);
    new MutationObserver(() => this.resize()).observe(document.documentElement, { attributeFilter: ['data-theme'] }); // other colours
    document.fonts?.ready.then(() => this.resize());
  }

  reset() {
    this.melody = new Melody();
    this.waiting = []; // sound that has not been measured
    this.words = []; // { text, start }, and where they stand: { at, wide } in pixels from the beginning
    this.seconds = 0;
    this.strokes = [];
    this.done = 0; // values that are part of finished strokes
    this.rest = false; // whether nobody has pressed the button yet
    this.usual = null; // the middle of the picture, in semitones above 100 Hz
  }

  add(samples, words = []) {
    this.waiting.push(samples);
    this.seconds += samples.length / 24000;
    for (const { text, start } of words) this.stand({ text, start });
  }

  /** The opening sentence, measured before the page was built. */
  load({ pitch, level, words, seconds }) {
    this.reset();
    // Use the measured start of the next word as a natural break. The dot in
    // an abbreviation, or the comma inside a number, is not a break.
    this.breaks = words.slice(1).filter((_, i) => /[.!?,]$/.test(words[i].text)).map(({ start }) => start);
    this.breaks.push(seconds);
    Object.assign(this.melody, { pitch: [...pitch], level: [...level] });
    this.seconds = seconds;
    for (const word of words) this.stand({ ...word });
    this.group(true);
    this.rest = true;
    this.draw();
  }

  /** Gives a word its place: where it begins in time, or behind the word before it. */
  stand(word) {
    const before = this.words.at(-1), at = word.start * (this.speed ?? 0);
    this.context.font = this.font ?? '';
    word.wide = this.context.measureText(word.text).width;
    word.at = before ? Math.max(at, before.at + before.wide + this.size * 0.32) : at;
    this.words.push(word);
  }

  measure() {
    const start = performance.now();
    while (this.waiting.length && performance.now() - start < SLICE) {
      const next = this.waiting[0];
      this.melody.add(next.subarray(0, 2400));
      if (next.length <= 2400) this.waiting.shift();
      else this.waiting[0] = next.subarray(2400);
    }
    this.group(!this.waiting.length);
  }

  /** Strokes of what has been measured, up to the last silence. */
  group(all) {
    const { pitch, level } = this.melody;
    let to = pitch.length;
    if (!all) while (to > this.done && pitch[to - 1]) to--;
    if (to <= this.done) return;
    const cuts = [], place = ({ start }) => Math.round((start - BEFORE) / STEP);
    for (let i = firstOf(this.words, (word) => place(word) >= this.done); i < this.words.length && place(this.words[i]) < to; i++) cuts.push(place(this.words[i]));
    const found = strokes(pitch, level, this.done, to, cuts);
    this.done = to;
    if (this.strokes.length < 40) { // after some sentences the usual pitch is known
      const usual = median([...this.strokes, ...found].flatMap(({ y }) => y));
      if (this.usual === null || Math.abs(usual - this.usual) > 1.5) {
        this.usual = usual;
        for (const stroke of this.strokes) stroke.path = null;
      }
    }
    // What is more than an octave above all others is a mistake of the measurement.
    this.strokes.push(...found.filter(({ y }) => median(y) - this.usual < 14));
  }

  resize() {
    const { canvas } = this, scale = Math.min(devicePixelRatio || 1, 3), style = getComputedStyle(canvas);
    const value = (name) => style.getPropertyValue(name).trim();
    this.width = canvas.clientWidth;
    this.height = canvas.clientHeight;
    canvas.width = Math.round(this.width * scale);
    canvas.height = Math.round(this.height * scale);
    this.context.setTransform(scale, 0, 0, scale, 0, 0);
    this.colours = { voice: value('--voice-ink'), ink: value('--ink'), said: value('--ink-soft'), soft: value('--ink-faint'), line: value('--line') };
    this.size = parseFloat(style.fontSize);
    this.font = `${this.size}px ${style.fontFamily}`;
    // Fit as many complete phrases as can be read at 100 px/s. Use that same
    // scale in playback so the strokes don't jump when the first sound arrives.
    const length = this.breaks?.filter((seconds) => seconds * 100 <= this.width).at(-1);
    this.speed = between(this.width / (length || 5), 100, 225);
    for (const stroke of this.strokes) stroke.path = null;
    for (const word of this.words.splice(0)) this.stand(word);
    this.draw();
  }

  show(now) {
    this.now = now;
    if (this.waiting.length) this.measure();
    this.draw();
  }

  /** How far the picture is moved, so that the voice stays in it. */
  place() {
    // In a fast sentence the words fall behind their strokes: at the end there has to be room for the last ones, too.
    const last = this.words.at(-1), room = this.width, at = Math.max(this.now, 0) * this.speed;
    const all = Math.max(this.seconds * this.speed, last ? last.at + last.wide + this.size : 0);
    if (all <= room + this.size || this.rest) return 0;
    if (this.still.matches) return Math.min(all - room, Math.floor(at / (room * 0.85)) * room * 0.85);
    return between(at - room * 0.45, 0, all - room);
  }

  draw() {
    const { context: c, width, height, speed, size, colours, now } = this;
    if (!width) return;
    const x = (seconds) => seconds * speed, top = size * 0.6, bottom = height - size * 2.4;
    const toY = (y) => top + ((HIGH - between(y - this.usual, LOW, HIGH)) / (HIGH - LOW)) * (bottom - top);
    const left = -this.place(), voice = this.rest || now < 0 ? 0 : left + x(now);
    c.clearRect(0, 0, width, height);
    // The same reference line as on the six tone keys.
    c.fillStyle = colours.line;
    c.fillRect(0, Math.round(toY(this.usual)), width, 1);

    const ends = ({ from, y }) => left + x((from + y.length) * STEP + 0.05);
    // Neither a stroke nor a word is ever cut: it is gone before it reaches an edge behind which there is more.
    const seen = (from, to, more) => between(Math.min(left < 0 ? from : width, more ? width - to : width) / size, 0, 1);
    const more = left + x(this.seconds) > width + 1;
    const paint = (from, to, colour, alpha) => {
      if (to <= from) return;
      c.save();
      c.beginPath();
      c.rect(from, 0, to - from, height);
      c.clip();
      c.translate(left, 0);
      c.fillStyle = colour;
      for (let i = firstOf(this.strokes, (stroke) => ends(stroke) >= from); i < this.strokes.length; i++) {
        const stroke = this.strokes[i], begin = left + x(stroke.from * STEP);
        if (begin > to) break;
        c.globalAlpha = alpha * seen(begin, ends(stroke), more);
        c.fill((stroke.path ??= new Path2D(outline(stroke, { x, toY, thick: size * 0.6 }))));
      }
      c.restore();
    };
    paint(0, Math.min(voice, width), colours.voice, 1);
    paint(Math.max(voice, 0), width, colours.voice, this.rest ? 1 : 0.34);
    if (!this.rest && now > 0 && now < this.seconds && !this.still.matches) {
      const at = Math.round((now - BEFORE) / STEP), stroke = this.strokes[firstOf(this.strokes, ({ from, y }) => from + y.length > at)];
      if (stroke && at >= stroke.from) {
        c.fillStyle = colours.ink;
        c.beginPath();
        c.arc(voice, toY(stroke.y[at - stroke.from]), size * (0.16 + 0.3 * stroke.level[at - stroke.from]), 0, 7);
        c.fill();
      }
    }

    c.font = this.font;
    for (let i = firstOf(this.words, (word) => left + word.at + word.wide > 0); i < this.words.length; i++) {
      const { text, start, wide } = this.words[i], at = left + this.words[i].at, next = this.words[i + 1]?.start ?? Infinity;
      if (at > width) break;
      c.globalAlpha = seen(at, at + wide, true);
      if (!c.globalAlpha) continue;
      c.fillStyle = now < start ? colours.soft : now < next && now < this.seconds ? colours.ink : colours.said;
      c.fillText(text, at, height - size * 0.5);
    }
    c.globalAlpha = 1;
  }
}
