/**
 * `LiveSpeech` with ViVút Pro: a text of any length, also while it is still being written. The same as
 * src/vivut/engine/live_reader.py.
 *
 * Every sentence is a `Reading`. It begins as soon as some words are there: the reader sees all words that are certain, and
 * reads up to two words before the last of them, or to the end if the sentence is complete. When more words have come, it sees
 * the sentence again as far as it goes now, and reads on from where it is. It knows what it has said, and nothing of that is ever
 * changed. Two words more are enough: with them the reader finds lengths and pitch nearly as well as with the whole sentence
 * (0.04 nats a sound less likely, of 8.2). When there is plenty to hear, it waits for more of them.
 *
 * A mood is for whole sentences: a voice that is in the middle of one only changes after a pause.
 */
import { HOP, RATE } from '../engine.js';
import { round } from '../kernels.js';
import { Language, LiveSpeech } from '../live.js';
import { AROUND, NEUTRAL, secondsOf } from '../tags.js';
import { Reading } from './engine.js';
import { Luck } from './random.js';
import { partOf } from './units.js';

// Seconds between two sentences and two paragraphs. The silence at the ends of both adds 0.17, of which the second one begins
// with LEAD. The reader can also read a paragraph in one go, but listeners liked single sentences better.
const NEXT_SENTENCE = 0.1, NEXT_PARAGRAPH = 0.4, LEAD = 0.08;
// Words that the reader sees beyond the one that it reads: when the listener has little left to hear, usually, and when he has plenty.
const HURRY = 1, USUAL = 2, PLENTY = 6;
const STEP = 3; // words that are worth to look at the sentence again, if nobody knows how much there is left to hear
const FIRST_PIECE = 12, LAST_PIECE = 40; // frames, as in ../live.js
const LEAST = 24; // frames that are worth a piece when the text comes no faster
const ENOUGH_TOKENS = 42; // as in ../live.js
const FRAME = HOP / RATE; // seconds
const GUESS = 5; // frames of a sound that has not been read yet

/** What ../live.js asks about a language, for both of them in one text. */
export class ProLanguage extends Language {
  constructor(text, alphabet) {
    super(text);
    this.alphabet = alphabet;
    const tokens = new Map();
    /** The ids of a sentence, where in them every word ends together with the mark after it, and how the words are spelled. */
    this.tokens = (sentence) => {
      let found = tokens.get(sentence);
      if (!found) {
        const { ids, words } = text.read(sentence), begins = alphabet.words(ids).map(([begin]) => begin);
        found = { ids, words, ends: begins.length ? [...begins.slice(1), ids.length] : [] };
        if (tokens.size >= 1000) tokens.clear();
        tokens.set(sentence, found);
      }
      return found;
    };
  }

  /** How many words the voice says for a text. */
  count(text) {
    return this.tokens(text).ends.length;
  }

  certain(text) {
    return this.text.certain(text);
  }
}

/** One text, spoken by ViVút Pro. It is used like `LiveSpeech`. */
export class LiveReader extends LiveSpeech {
  /**
   * `turn` is one of the engine in engine.js, and `manner` a voice of core.js, which also has `voice`, what the engine knows of it.
   * `phrasing`: the share of the pauses without a mark that is made, null for all. `pace` and `liveliness` are what the reader is
   * asked for, in standard deviations of the voice; 0 leaves them to it. `seed` decides how the text is read.
   */
  constructor(turn, language, manner, { phrasing = null, pace = 0, liveliness = 0, strength = 1, seed = 0, ...options } = {}) {
    super(turn, language, strength ? manner : { ...manner, moods: [] }, { ...options, phrasing: 0 });
    this.pauses = [NEXT_SENTENCE, NEXT_PARAGRAPH];
    Object.assign(this, { voice: manner.voice, seed, strength, asked: { pace, liveliness, pitch: this.pitch }, share: phrasing ?? 1 });
    this.recorder.used = seed; // another seed begins with another laugh
    this.wishes = new Map(); // for every mood
    this.readings = 0; // so far
    this.reading = this.last = null; // what is being read, and what has been read last
    this.first = -1; // the number of the first word of the sentence that is being read
    this.from = 0; // and with which of its words the reading began
    this.told = ''; // what the reader has seen of it
    this.forced = new Set(); // words of it after which the voice pauses although there is no mark
    this.before = null; // silence before the next words, in seconds, if there is to be some
    this.given = this.begun = 0; // words of the reading that have been heard to their end, and that have begun
    this.followed = false; // whether somebody tells how much there is left to hear
  }

  async *follow(...args) {
    this.followed = true;
    yield* super.follow(...args);
  }

  // How a text is read

  /** What is asked of the reader for a mood, always the same object for the same mood. */
  wish(mood) {
    const known = mood !== NEUTRAL && this.tags.moods.includes(mood) ? mood : '';
    if (!this.wishes.has(known)) this.wishes.set(known, this.engine.wish(this.voice, { ...this.asked, mood: known, strength: this.strength }));
    return this.wishes.get(known);
  }

  /** So many words have been read. Where the voice has paused already, it can also stay silent. */
  get known() {
    const { reading } = this;
    return reading ? this.first + this.from + reading.wordsDrawn - Number(reading.pauses) : this.spoken;
  }

  // From words to sound

  /** The sentence with a pause after `n` words. Those behind them stay, so that the reader sees them. */
  until(s, n) {
    return s.complete && n === s.ends.length ? s : { ...s, stop: n };
  }

  /** The rest of a sentence of which so many words have been spoken, as far as it is certain. */
  *say(s, said) {
    const { alphabet, commas } = this.language, first = this.spoken - said, rest = s.ids.slice(said ? s.ends[said - 1] : 0);
    if (this.stopped && !(s.complete || s.stop || rest.length >= ENOUGH_TOKENS || rest.some((id) => commas.has(id)))) return;
    const afterSound = this.soundEnd === this.made;
    if (this.first !== first) {
      Object.assign(this, { first, from: 0, reading: null, before: afterSound ? this.rest - LEAD : s.pause });
      this.forced.clear();
    } else if (afterSound && this.before === null) this.before = this.rest - (said ? 0 : LEAD);
    if (this.reading && this.reading.wish !== this.wish(s.mood)) {
      if (!this.from && !this.engine.mouth.heard) { // nobody has heard it, so it begins again
        this.reading = null;
        this.readings--;
      } else if (this.stopped || afterSound) {
        this.reading.ask(this.wish(s.mood), this.engine);
        this.told = '';
      }
    }
    this.stopped = false;
    const ids = s.complete ? [...s.ids] : [...s.ids, alphabet.space], spans = alphabet.words(ids);
    if (s.stop) this.forced.add(s.stop - 1);
    for (const k of this.forced) if (ids[spans[k]?.[1]] === alphabet.space) ids[spans[k][1]] = alphabet.comma;
    while (this.from < (s.stop || spans.length)) if (!(yield* this.goOn(s, ids, spans))) return;
  }

  /** Read on, up to the end of a part of at most LONGEST units. Whether that has come. */
  *goOn(s, ids, spans) {
    const { alphabet } = this.language, begin = this.from, known = spans.length, drawn = this.reading?.wordsDrawn ?? 0;
    const end = partOf(ids, alphabet, begin, begin + drawn), closed = end < known || s.complete;
    const stop = Boolean(s.stop) && (s.stop < end || (s.stop === end && !closed));
    const until = stop ? s.stop - begin : closed ? end - begin : end - begin - (this.hurry ? HURRY : this.plenty ? PLENTY : USUAL);
    const step = stop || closed || this.hurry || !this.made || (this.followed && !this.plenty) ? 1 : STEP;
    if (!this.reading) {
      if (until < step) return false;
      const luck = new Luck(this.seed, this.readings++), { share, speed } = this;
      this.reading = this.last = new Reading(alphabet, this.voice, { wish: this.wish(s.mood), luck, share, speed });
      Object.assign(this, { given: 0, begun: 0, told: '' });
    }
    const { reading, engine } = this;
    if (until >= drawn + step || (closed && !reading.score.complete)) {
      const news = `${end} ${closed} ${this.forced.size}`;
      if (news !== this.told) {
        const own = ids.slice(spans[begin][0], end < known ? spans[end][0] : ids.length - Number(s.complete)), { words } = this.language.tokens(s.text);
        reading.know(engine, [0, ...own, ...(closed ? [0] : [])], words.length === known ? words.slice(begin, end) : [], closed);
        this.told = news;
      }
      reading.allow(stop || !closed ? reading.unitAfter(until) : reading.known, stop ? this.most(s) : undefined);
    }
    yield* this.sound(s, stop || closed || this.plenty ? Infinity : this.made ? LEAST : FIRST_PIECE);
    if (stop) {
      if (!reading.score.paused) this.engine.mouth.pause(); // the reader has chosen this pause by itself, and before it was wanted
      yield* this.sound(s, 0);
      this.engine.mouth.goOn();
    }
    if (!reading.score.complete) return false;
    Object.assign(this, { reading: null, from: end });
    return true;
  }

  /** The frames of a pause that the text asks for, Infinity if it is up to the reader. */
  most({ sounds, stop }) {
    const asked = sounds.filter(([k]) => k === stop).map(([, name]) => secondsOf(name));
    return asked.length && !asked.includes(undefined) ? round(asked.reduce((sum, x) => sum + x, 0) / FRAME) : Infinity;
  }

  /** The sound of what may be read by now, piece by piece. A piece can be smaller if nothing follows it or if it has `least` frames. */
  *sound(s, least) {
    for (;;) {
      const { mouth } = this.engine, frames = this.reading.reach(this.engine, this.piece);
      if (!frames || (frames < this.piece && frames < least && !mouth.ended)) return;
      const from = mouth.heard, audio = mouth.take(frames);
      if (!audio.length) throw new Error(`There is no sound for frame ${from} of ${this.reading.score.frames}.`); // rather than to wait for it forever
      yield this.give(s, from, audio);
    }
  }

  /** A piece of sound from this frame on, with the words that begin in it. */
  give(s, from, audio) {
    const { reading: { score, wish }, engine: { mouth: { heard } } } = this, words = [];
    if (this.before !== null) this.wait(this.before / wish.faster);
    this.before = null;
    this.piece = Math.min(Math.ceil(this.piece * 1.5), LAST_PIECE);
    const start = this.made + this.silence(), place = (frame) => start + (frame - from) * HOP;
    for (let at; (at = score.starts[score.words[this.given]?.[2]]) <= heard; this.given++) {
      this.spoken++;
      this.log.push(place(at));
    }
    const isLast = (i) => s.written[i]?.[1] ?? true; // of the spoken words that belong to a written one
    for (let at; (at = score.starts[score.words[this.begun]?.[0]]) < heard; this.begun++) {
      const i = this.from + this.begun;
      if (!s.written[i] || !(i ? isLast(i - 1) : !s.inside)) continue;
      let last = i;
      while (last < s.written.length - 1 && !isLast(last)) last++;
      words.push({ text: s.written[i][0], start: place(at) / RATE, end: place(this.endOf(last - this.from)) / RATE });
    }
    this.recorder.hear(audio);
    return this.out(audio, words);
  }

  /** The frame in which a word of the reading ends. If it may not be read yet, it is a guess. */
  endOf(word) {
    const { reading, reading: { score }, engine } = this;
    while (!(score.words[word]?.length > 1) && reading.draw(engine));
    const end = score.words[word]?.[1];
    if (end !== undefined) return score.starts[end];
    const units = score.units.word.filter((w, i) => i >= score.done && w >= 0 && w <= word).length;
    return score.frames + Math.round((GUESS * units) / score.speed);
  }

  /** Seconds of silence at the end of what has been said. */
  get tail() {
    const { score: { tokens, lengths } } = this.last, { between } = this.language.alphabet;
    let frames = 0;
    for (let i = tokens.length - 1; i >= 0 && between.has(tokens[i]); i--) frames += lengths[i];
    return frames * FRAME;
  }

  /**
   * A sound or a pause after `k` words of a sentence. A pause is as long as it says: with the silence that is there already, and
   * with that at the beginning of the next sentence.
   */
  play(name, s, k) {
    const inside = k && !(s.complete && k === s.ends.length), again = this.soundEnd === this.made, silent = again || !this.made ? 0 : this.tail;
    let seconds = secondsOf(name), sound;
    if (seconds !== undefined) {
      const isCounted = again && this.rest <= LEAD; // the silence of the next beginning, by the pause before this one
      seconds -= silent + (inside || isCounted ? 0 : LEAD);
      sound = new Float32Array(Math.round(Math.max(seconds, 0) * RATE));
      this.wait(0);
      this.rest = inside ? 0 : LEAD; // nothing comes on top of it
    } else {
      const [, before, rest] = AROUND.find(([kind]) => name.startsWith(kind));
      sound = this.recorder.play(this.manner.recordings(), name);
      this.wait(before - silent);
      this.rest = rest;
    }
    this.played++;
    this.before = null;
    const audio = this.out(sound);
    this.soundEnd = this.made;
    this.paused = this.spoken;
    return audio;
  }
}
