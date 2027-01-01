/**
 * From the tokens of a sentence to what the networks of ViVút Pro work on, as in src/vivut/engine/reader.py.
 *
 * The reader goes through units: the sounds of a sentence, and after every word a boundary, whose length is the pause there.
 * What it draws for them becomes a score for the mouth: tokens, their lengths in frames, and a pitch that goes in straight
 * lines from point to point.
 */
import { round } from '../kernels.js';

export const VOICED = 0, VOICELESS = 1, BOUNDARY = 2; // kinds of units
export const LONGEST = 300; // units of a sentence that is read in one go
export const LEAST_PAUSE = 12; // frames of a pause that has to be there: 0.15 s
const SHORT_STOP = 7; // frames; a shorter stop at a boundary without a mark is a long space and not a pause
const SPELLING = /[^\s,.;:!?…—"“”()‿-]+/g;

/** What the tokens of a vocabulary are to the reader. */
export class Alphabet {
  /** `info` is the header of the model file. */
  constructor(vocab, { reader: { voiceless, codas, english }, tones }) {
    const id = (c) => vocab[c], known = (marks) => [...marks].map(id).filter((i) => i !== undefined);
    [this.space, this.comma, this.glide] = [' ', ',', 'w'].map(id);
    this.voiceless = new Set(voiceless);
    this.codas = new Set(codas);
    this.english = english; // is added to the tokens of words without a tone
    this.marks = new Set(known(';:,.!?—…'));
    this.between = new Set([...this.marks, this.space, 0]); // 0: both ends of a sentence
    this.tones = new Map([...tones].sort((a, b) => a - b).map((tone, i) => [tone, i + 1]));
  }

  /** Where each word begins and ends. What is too long for a word is taken for several. */
  words(ids) {
    const out = [];
    let begin = -1;
    for (let i = 0; i < ids.length; i++) {
      const isBetween = this.between.has(ids[i]);
      if (begin >= 0 && (isBetween || i - begin === LONGEST >> 1)) {
        out.push([begin, i]);
        begin = -1;
      }
      if (begin < 0 && !isBetween) begin = i;
    }
    return out;
  }
}

/**
 * The units of a sentence, whose `ids` begin and end with 0, in lists that are as long as there are units:
 *
 *     token
 *     tone    of the syllable: 1 to 8, 0 for none
 *     role    0 no sound, 1 onset, 2 glide, 3 nucleus, 4 coda, 5 sound of a word without a tone
 *     first   1 for the first unit of a word and for all without sound
 *     word    which word it is in, -1 for the silence at both ends
 *     kind
 *     tones   the tone tokens before the sound, which the mouth gets for one frame each
 *
 * If more words may follow, it is not `closed`: then it has no silence at its end.
 */
export function toUnits(ids, alphabet, closed = true) {
  const units = { token: [], tone: [], role: [], first: [], word: [], kind: [], tones: [] }, words = alphabet.words(ids);
  const add = (token, tone, role, first, word, kind, tones = []) => {
    units.token.push(token); units.tone.push(tone); units.role.push(role); units.first.push(first);
    units.word.push(word); units.kind.push(kind); units.tones.push(tones);
  };
  add(0, 0, 0, 1, -1, VOICELESS);
  words.forEach(([begin, end], w) => {
    let marked = begin, first = 1, waiting = [];
    while (marked < end && !alphabet.tones.has(ids[marked])) marked++;
    const tone = alphabet.tones.get(ids[marked]) ?? 0; // of its end if it has none, and there is none
    for (let i = begin; i < end; i++) {
      const token = ids[i];
      if (alphabet.tones.has(token)) {
        waiting.push(token);
        continue;
      }
      const role = marked === end ? 5 : i > marked ? (alphabet.codas.has(token) ? 4 : 3) : token === alphabet.glide && i > begin ? 2 : 1;
      add(token, role === 5 ? 0 : tone, role, first, w, alphabet.voiceless.has(token) ? VOICELESS : VOICED, waiting);
      first = 0;
      waiting = [];
    }
    let mark = alphabet.space;
    for (let i = end; i < (words[w + 1]?.[0] ?? ids.length); i++) {
      if (!alphabet.marks.has(ids[i])) continue;
      mark = ids[i];
      break;
    }
    add(mark, 0, 0, 1, w, BOUNDARY);
  });
  if (closed) add(0, 0, 0, 1, -1, VOICELESS);
  return units;
}

/**
 * With which word the next part of a sentence begins, if one begins with the word `first`: a part has at most LONGEST
 * units. It ends at a mark if there is one in its second half, but not before the word `least`. The number of all words
 * if the rest is one part.
 */
export function partOf(ids, alphabet, first = 0, least = 0) {
  const words = alphabet.words(ids);
  let stop = first, total = 0, good = 0;
  while (stop < words.length) {
    const [begin, end] = words[stop];
    let size = 1;
    for (let i = begin; i < end; i++) if (!alphabet.tones.has(ids[i])) size++;
    if (total + size > LONGEST && stop > first) return good || stop;
    total += size;
    stop++;
    if (total > LONGEST >> 1 && stop >= least && alphabet.marks.has(ids[end])) good = stop;
  }
  return stop;
}

const utf8 = new TextEncoder();
/** The two rows of a word in the table of the reader: hashes of its spelling. Row 0 is no word. */
export function wordRows(word, buckets) {
  let a = 0x811c9dc5, b = 0x050c5d1f;
  for (const byte of utf8.encode(word)) {
    a = Math.imul(a ^ byte, 0x01000193) >>> 0;
    b = Math.imul(b ^ byte, 0x01000193) >>> 0;
  }
  return [1 + (a % (buckets - 1)), 1 + (((b ^ (b >>> 15)) >>> 0) % (buckets - 1))];
}

/** The words of a sentence as the table of the reader knows them. */
export const spelled = (words) => words.flatMap((word) => word.toLowerCase().match(SPELLING) ?? []);

const clamp = (x, low, high) => (x < low ? low : x > high ? high : x);

/**
 * What the mouth says: `tokens`, their `lengths` in frames, and the pitch. It grows unit by unit, while its beginning is
 * already spoken.
 */
export class Score {
  constructor(alphabet) {
    Object.assign(this, { alphabet, units: null, closed: false, last: -2 });
    Object.assign(this, { speed: 1, higher: 0, wider: 1 }); // what is done to what comes: pitch * wider + higher, in semitones
    this.done = 0; // units that have been drawn
    this.tokens = [];
    this.lengths = [];
    this.starts = [0]; // the first frame of each of them and of the next one
    this.words = []; // for every word its first token, the one behind its last sound, and the one behind the pause after it
    this.at = []; // the points of the pitch, in frames
    this.points = []; // and in semitones from the middle of the voice
    this.near = 0; // the last point before the frame that was asked for last
    this.paused = false; // whether the voice falls silent behind what has been drawn, although more will come
  }

  /** All units that are known by now; the first of them may have been added already. */
  know(units, closed = true) {
    Object.assign(this, { units, closed, last: closed ? Math.max(...units.word) : -2 });
  }

  /** Whether all that there will ever be has been drawn. */
  get complete() {
    return this.closed && this.done === this.units.token.length;
  }

  /** Of all that has been drawn. */
  get frames() {
    return this.starts.at(-1);
  }

  sound(i) {
    return this.units.token[i] + (this.units.role[i] === 5 ? this.alphabet.english : 0);
  }

  say(token, length) {
    this.tokens.push(token);
    this.lengths.push(length);
    this.starts.push(this.frames + length);
  }

  /** The next unit with what the reader has drawn for it. If it is a pause, no more than `most` frames of it are left. */
  add(length, points, most = Infinity) {
    const { units, alphabet: { space, comma } } = this, i = this.done, token = units.token[i], isLast = units.word[i] === this.last;
    const frames = Math.max(Math.min(Math.max(round(length / this.speed), 1), most), 1), first = this.tokens.length;
    if (units.kind[i] !== BOUNDARY) {
      if (units.word[i] === this.words.length) this.words.push([first]);
      for (const tone of units.tones[i]) this.say(tone, 1);
      points.forEach((x, j) => {
        this.at.push(this.frames + (frames * (j + 0.5)) / points.length);
        this.points.push(x * this.wider + this.higher);
      });
      this.say(this.sound(i), frames);
    } else {
      if (token !== space && (length || isLast)) this.say(token, frames);
      else if (token === space && (length >= SHORT_STOP || (isLast && length))) this.say(comma, frames); // a pause needs a mark
      else if (!isLast) this.say(space, frames);
      this.words.at(-1).push(first, this.tokens.length);
    }
    this.done++;
  }

  /** The tokens that follow, whatever will be drawn: up to the next boundary, which may be a pause. */
  next() {
    const { units } = this, out = [];
    for (let i = this.done; i < units.token.length && units.kind[i] !== BOUNDARY; i++) out.push(...units.tones[i], this.sound(i));
    return out;
  }

  /** Whether nothing comes after the last frame. */
  get whole() {
    return this.paused || this.complete;
  }

  /** So many frames have a pitch that nothing changes any more: up to its last point, and two less for how it moves. */
  get certain() {
    return this.whole ? this.frames : this.at.length ? Math.floor(this.at.at(-1) + 0.5) - 2 : 0;
  }

  /** The pitch in the middle of a frame, in sixths of a semitone. */
  height(frame) {
    const { at, points } = this, x = frame + 0.5;
    if (!at.length) return clamp(Math.fround(this.higher / 6), -3, 3);
    while (this.near > 0 && at[this.near] > x) this.near--;
    while (this.near + 1 < at.length && at[this.near + 1] <= x) this.near++;
    const i = this.near, share = i + 1 < at.length && x > at[i] ? (x - at[i]) / (at[i + 1] - at[i]) : 0;
    return clamp(Math.fround(Math.fround(points[i] + share * ((points[i + 1] ?? 0) - points[i])) / 6), -3, 3);
  }

  /** What the mouth is told of the pitch in a frame, at F[place]: how high it is, that squared, and how it moves. */
  melody(F, place, frame) {
    const z = this.height(frame), isInside = frame >= 2 && !(this.whole && frame + 2 >= this.frames);
    F[place] = z;
    F[place + 1] = z * z * 0.5;
    F[place + 2] = isInside ? clamp((this.height(frame + 2) - this.height(frame - 2)) * 1.5, -3, 3) : 0;
  }
}
