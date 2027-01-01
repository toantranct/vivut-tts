/**
 * ViVút Pro without any library: a reader that decides how a sentence is read (reader.js), and a mouth that says it.
 *
 *     const engine = await loadPro(bytes), alphabet = engine.alphabet(vocab), voice = engine.voices[0]; // of model.bin
 *     const reading = new Reading(alphabet, voice, { wish: engine.wish(voice, { mood: 'vui' }), luck: new Luck(7) });
 *     reading.know(engine, ids, words);
 *     for (let audio; (audio = engine.mouth.take(40)).length; ) play(audio); // 40 frames are 0.5 s
 *
 * The mouth is the engine of the light edition. It is told how long every token lasts and where the pitch goes; the pitch of
 * the sound is its own, follows that and adds the small movements of a voice. The reader draws no more than the next piece of
 * sound needs, so the first one is there soon. tools/build_pro_model.py makes the file; all sizes come from it.
 */
import { Engine, Plan } from '../engine.js';
import { openFile } from '../file.js';
import { findProKernels } from './kernels.js';
import { Reader } from './reader.js';
import { Alphabet, BOUNDARY, LEAST_PAUSE, LONGEST, Score, toUnits, wordRows } from './units.js';

const FRAMES = 32, TOKENS = 16; // that go through the layers together, as in ../engine.js
const MOST = 3; // standard deviations of the voice by which the reader can be asked for more or less than usual
// Steps of `pace`: their teacher reads 10 to 20% slower than the two voices of the North, and a listener liked them faster.
const HURRY = { 'kim-oanh': 2.5, 'gia-huy': 1.5 };

const clamp = (x, low, high) => (x < low ? low : x > high ? high : x);

class ProPlan extends Plan {
  /** `quads`: whether small layers take four inputs at a time, see kernels.js. */
  constructor(tensor, short, quads) {
    super(tensor, short);
    this.quads = quads;
  }

  /** Some numbers that never change. */
  numbers(data) {
    const at = this.room(data.length);
    this.fill.push((F) => F.set(data, at));
    return at;
  }

  /** A linear layer for up to `rows` rows at once, in 8 bits if the file has its weights so. */
  layer(rows, name) {
    const { steps, scale: scales } = this.tensor(`${name}.weight`);
    if (!(steps instanceof Int8Array)) return this.linear(name);
    const layer = this.sizes([name], steps.length), { inputs, outputs } = layer, scale = this.numbers(scales);
    const at = this.room((((outputs + 7) & -8) * inputs) / 4), sums = this.quads && this.room(outputs);
    this.spare = Math.max(this.spare, rows + 4 + (rows * inputs) / 2);
    Object.assign(layer, { w: 4 * at, scale, most: 1, sums });
    if (sums) {
      this.fill.push((F) => {
        const B = new Int8Array(F.buffer), I = new Int32Array(F.buffer);
        for (let o = 0, from = 0; o < outputs; o++) {
          let sum = 0;
          for (let i = 0, to = 4 * at + (o & -8) * inputs + (o & 7) * 4; i < inputs; i += 4, to += 32) {
            for (let k = 0; k < 4; k++) sum += B[to + k] = steps[from++];
          }
          I[sums + o] = 8192 * sum;
        }
      });
      return layer;
    }
    this.fill.push((F) => {
      const B = new Int8Array(F.buffer);
      let largest = 0; // sum of the steps of an output
      for (let o = 0, i = 0; o < outputs; o++) {
        let sum = 0;
        for (let to = 4 * at + (o & -8) * inputs + (o & 7) * 2, end = i + inputs; i < end; i += 2, to += 16) {
          const a = steps[i], b = steps[i + 1];
          B[to] = a;
          B[to + 1] = b;
          sum += (a < 0 ? -a : a) + (b < 0 ? -b : b);
        }
        if (sum > largest) largest = sum;
      }
      layer.most = Math.min(32767, Math.floor((2 ** 31 - 1) / largest)); // of the inputs: no sum of products leaves 32 bits
    });
    return layer;
  }
}

/** The engine of the light edition, which gets its tokens, their lengths and the pitch from a score. */
class Mouth extends Engine {
  constructor(plan, info) {
    super(plan, info);
    this.lead = plan.panels(plan.tensor('pred.f0_in.weight').data, 3);
    this.melody = plan.room(FRAMES * 8);
  }

  /** `more()` makes the score longer, and tells whether it could. */
  sing({ vector, colour }, score, more) {
    super.begin({ vector, colour });
    this.follow(score, more);
  }

  follow(score, more) {
    Object.assign(this, { score, more, lasts: score.lengths, starts: score.starts });
  }

  /** The tokens that are certain by now: those of the score, and what follows them whatever is drawn. */
  listen() {
    const { ids, score } = this, { tokens } = score, next = score.next();
    while (ids.length < tokens.length + next.length) ids.push(tokens[ids.length] ?? next[ids.length - tokens.length]);
    this.ended = score.complete;
  }

  encode() {
    const { F, k, encoder, decoder, encDim, into, token } = this, step = (encDim + 7) & -8;
    const n = Math.min(TOKENS, this.ids.length - this.read), end = this.ended && this.read + n === this.ids.length;
    if (!n && !(end && encoder.behind)) return false;
    for (let r = 0; r < n; r++) {
      const to = encoder.x + r * encoder.step, from = this.emb + Math.min(this.ids[this.read++], this.pad) * step;
      for (let i = 0; i < encDim; i++) F[to + i] = F[from + i] + F[this.voice[0] + i];
    }
    encoder.keep = this.rows.length; // `pause` may take back what is behind them
    const m = encoder.push(n, end);
    k.dense(token, decoder.step, encoder.x, encoder.step, into.w, 8 * into.inputs, this.base, 0, m, encDim, into.outputs);
    for (let r = 0; r < m; r++) this.rows.push(F.slice(token + r * decoder.step, token + r * decoder.step + decoder.dim));
    return true;
  }

  /** Up to `n` frames for the decoder. */
  expand(n) {
    const { F, k, score, decoder: { x, step, dim }, into, position, melody } = this;
    let r = 0;
    while (r < n) {
      const { certain } = score;
      if (this.now >= this.lasts.length || this.expanded >= certain) {
        if (!this.more()) break;
        continue;
      }
      if (this.now >= this.rows.length) {
        if (!this.encode() && !this.more()) break;
        continue;
      }
      const lasts = this.lasts[this.now], row = this.rows[this.now];
      for (; r < n && this.within < lasts && this.expanded < certain; r++, this.within++, this.expanded++) {
        this.place(position + r * 8, this.within, lasts, this.expanded);
        F.set(row, x + r * step);
        score.melody(F, melody + r * 8, this.expanded);
      }
      if (this.within === lasts) {
        this.now++;
        this.within = 0;
      }
    }
    if (r) {
      k.dense(x, step, position, 8, into.w + this.encDim * 8, 8 * into.inputs, x, step, r, 6, dim);
      k.dense(x, step, melody, 8, this.lead, 24, x, step, r, 3, dim);
    }
    return r;
  }

  /** So many frames have their final sound by now, although nobody may have computed it yet. */
  get ready() {
    const { score, encoder, decoder, vocoder, starts } = this, seen = this.ids.length - encoder.halo; // tokens whose rows are final
    return this.ended ? score.frames : Math.min(score.certain, starts[Math.max(seen, 0)] ?? Infinity) - decoder.halo - vocoder.ahead;
  }

  /** The voice falls silent behind the last frame: what has been drawn can be heard, whatever comes later. */
  pause() {
    const { ids, encoder, rows, score, score: { tokens } } = this, { length } = tokens;
    ids.length = Math.min(ids.length, length);
    while (ids.length < length) ids.push(tokens[ids.length]);
    if (this.read > length) { // it has looked behind the pause already
      rows.length = Math.min(rows.length, length);
      encoder.takeBack(rows.length);
      this.read = rows.length;
    }
    this.settle(length);
    this.ended = score.paused = true;
  }

  /** It goes on after `pause`, when all has been heard. */
  goOn() {
    this.takeBack(this.score.tokens.length);
    this.settle(Infinity);
    this.score.paused = false;
    this.listen();
  }

  /** Six numbers that tell the decoder where in its token a frame is, and where in the sentence. */
  place(at, j, lasts, frame) {
    const { F } = this, part = lasts > 1 ? j / (lasts - 1) : 0.5;
    F[at] = part;
    F[at + 1] = part * part;
    F[at + 2] = Math.min(j, 10) / 10;
    F[at + 3] = Math.min(lasts - 1 - j, 10) / 10;
    F[at + 4] = Math.log(lasts);
    F[at + 5] = Math.tanh(frame / 300);
  }
}

/** Both networks with their memory, and the voices. */
export class ProEngine {
  constructor(plan, info) {
    this.mouth = new Mouth(plan, info);
    this.reader = new Reader(plan, info.reader, LONGEST + 2);
    this.info = info;
    const { shape: [, size], data } = plan.tensor('vectors');
    this.voices = info.voices.map((about, row) => ({ ...about, row, vector: data.slice(row * size, (row + 1) * size) }));
    this.turn = null; // who is speaking, if it is not only one
    this.reading = null; // whose sentence the memory has
  }

  alphabet(vocab) {
    return new Alphabet(vocab, this.info);
  }

  /**
   * In which manner a sentence is to be said: the `knobs` of the reader; how much `faster`, `higher` (in semitones) and `wider`
   * than what it has read; and the `colour` of the sound. `pace` and `liveliness` are standard deviations of the voice, `pitch`
   * semitones, `strength` 1 is what actors did for this mood. The reader does as much of a mood as its knobs can, and the rest is
   * done evenly to what it has read. What one step of a knob really changes, in the units of the moods, is the `effect` of the voice.
   */
  wish({ id, effect }, { pace = 0, liveliness = 0, pitch = 0, mood = '', strength = 1 } = {}) {
    const { moods, reader: { knobs } } = this.info, want = { pace, lively: liveliness }, left = { pace: 0, lively: 0, height: 0 };
    let colour = null;
    if (moods[mood]) {
      for (const [name, x] of Object.entries(moods[mood])) if (name !== 'colour') left[name] = strength * x;
      knobs.forEach((knob, i) => {
        const steps = clamp(left[knob] / effect[i], -MOST, MOST);
        want[knob] = (want[knob] ?? 0) + steps;
        left[knob] -= steps * effect[i];
      });
      colour = moods[mood].colour.map((x) => strength * x);
    }
    const values = knobs.map((knob) => clamp(want[knob] ?? 0, -MOST, MOST)), at = knobs.indexOf('pace'), steps = values[at] + (HURRY[id] ?? 0);
    values[at] = Math.min(steps, MOST);
    left.pace += Math.max(steps - MOST, 0) * effect[at]; // what its knob cannot do is done evenly to what it has read
    return { knobs: values, faster: Math.exp(left.pace), higher: pitch + left.height, wider: Math.exp(left.lively), colour };
  }

  save() {
    const { reading } = this;
    return { reading, mouth: this.mouth.save(), reader: this.reader.save(reading?.known ?? 0) };
  }

  restore({ reading, mouth, reader }) {
    this.mouth.restore(mouth);
    this.reader.restore(reader);
    this.reading = reading;
    if (reading) this.mouth.follow(reading.score, reading.more);
  }
}

/**
 * A sentence, or a part of a long one, on its way from text to sound, as in src/vivut/engine/reader.py. `know` tells what is
 * known of its text, which can be more every time; what has been drawn is never changed. `take` gives its sound.
 */
export class Reading {
  /**
   * `voice` and `wish` are of the engine, `luck` brings the random numbers. `share`: of the pauses that the text does not show,
   * how many are made. `speed` only stretches what is read.
   */
  constructor(alphabet, voice, { wish, luck, share = 1, speed = 1 }) {
    Object.assign(this, { alphabet, voice, luck, share, speed });
    this.score = new Score(alphabet);
    this.ask(wish);
    this.numbers = []; // that have been drawn from luck
    this.known = 0; // units
    this.until = 0; // the unit before which the reader has to stop for now
    this.pauseAt = -1; // the unit that has to be a pause, a boundary,
    this.most = Infinity; // of so many frames or fewer
  }

  /** For another manner from here on, which is only well done while the voice is silent, and before `know`. */
  ask(wish, engine = null) {
    this.wish = wish;
    Object.assign(this.score, { speed: this.speed * wish.faster, higher: wish.higher, wider: wish.wider });
    if (engine?.reading === this) engine.mouth.shade = engine.mouth.shades(wish.colour);
  }

  /** Words that have been read, with the pause after them. */
  get wordsDrawn() {
    const { words } = this.score;
    return words.length - (words.at(-1)?.length === 1 ? 1 : 0);
  }

  /** Whether the voice pauses after the last word that has been read. */
  get pauses() {
    const { words, tokens, lengths } = this.score;
    return words.at(-1)?.[2] === tokens.length && lengths.at(-1) >= LEAST_PAUSE;
  }

  /** The first unit after so many words and the boundary behind the last of them. */
  unitAfter(words) {
    const at = this.score.units.word.findIndex((word, i) => i && (word >= words || word < 0));
    return at < 0 ? this.known : at;
  }

  /**
   * Read no further than before the unit `until` for now. The one before that has to be a pause of up to `pause` frames, if that is
   * given: the voice falls silent there, until `goOn` of the mouth.
   */
  allow(until, pause) {
    this.until = until;
    [this.pauseAt, this.most] = pause === undefined ? [-1, Infinity] : [until - 1, pause];
  }

  /**
   * The tokens from its beginning to the last word that is known, how these words are spelled (an empty list if nobody knows),
   * and whether they are all.
   */
  know(engine, ids, words, closed = true) {
    const { reader, mouth } = engine, units = toUnits(ids, this.alphabet, closed);
    if (engine.reading !== this) {
      engine.reading = this;
      reader.begin();
      this.more = () => this.draw(engine);
      mouth.sing({ vector: this.voice.vector, colour: this.wish.colour }, this.score, this.more);
    }
    reader.encode(units, (w) => (words[w] ? wordRows(words[w], reader.buckets) : [0, 0]), this.voice.row, this.wish.knobs);
    this.known = this.until = units.token.length;
    this.score.know(units, closed);
    mouth.listen();
  }

  /** Read the next unit. Whether there was one. */
  draw({ reader, mouth }) {
    const { score, score: { done, units }, numbers, alphabet } = this, { noise } = reader;
    if (done >= this.until) return false;
    if (numbers.length < (done + 1) * noise) this.luck.next(noise, numbers);
    const kind = units.kind[done], isForced = done === this.pauseAt;
    // Of the pauses without a mark only a share is made.
    const isQuiet = kind === BOUNDARY && units.token[done] === alphabet.space && numbers[done * noise + 1] >= this.share;
    const { length, points } = reader.draw(kind, numbers, done * noise, isForced || (isQuiet ? false : undefined));
    score.add(length, points, isForced ? this.most : Infinity);
    if (isForced) mouth.pause(); // at once, so that the sound before it is always the same
    else mouth.listen();
    return true;
  }

  /** Read on until `frames` more frames have their final sound, or as far as that is allowed. Returns how many of them have it. */
  reach(engine, frames) {
    const { mouth } = engine;
    while (mouth.ready - mouth.heard < frames && this.draw(engine));
    return clamp(mouth.ready - mouth.heard, 0, frames);
  }
}

/** The engine for the bytes of the model file, unpacked. `kernels`: what findProKernels gives, or a wish for it. */
export async function loadPro(bytes, kernels = '') {
  const isWhole = ArrayBuffer.isView(bytes) && bytes.byteLength === bytes.buffer.byteLength; // openFile makes a copy of all others
  const { info, tensor } = openFile(isWhole ? bytes.buffer : bytes), { kind, short, quads, make } = await (typeof kernels === 'string' ? findProKernels(kernels) : kernels);
  const plan = new ProPlan(tensor, short, quads), engine = new ProEngine(plan, info), spare = plan.room(plan.spare);
  const { F, kernels: k } = await make(plan.size);
  for (const fill of plan.fill) fill(F, k);
  engine.mouth.bind(F, k, spare);
  engine.reader.bind(F, k, spare);
  return Object.assign(engine, { kind, bits: short ? 16 : 32, quads, F });
}
