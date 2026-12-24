/**
 * Speech for a text that may still be in the making, such as the answer of a language model. The same
 * as src/vivut/engine/live.py: every word is spoken as soon as nothing that may follow can change its
 * reading or its sound, so the audio is that of the whole text, whenever its pieces come.
 */
import { HOP, RATE } from './engine.js';
import { Recorder } from './sounds.js';
import { dropMarks, NEUTRAL, plain, secondsOf, Tags } from './tags.js';
import { syllable } from './text/text.js';

const SENTENCE_PAUSE = 0.35, PARAGRAPH_PAUSE = 0.55, MAX_CHARS = 500, MAX_TOKENS = 150, LOOKAHEAD_TOKENS = 25; // as in textnorm.py
const FIRST_PIECE = 12, LAST_PIECE = 40; // frames in a piece of audio: they grow, so that the first one comes soon

// Where the speakers of the training data pause without a comma: before a word of the first group in 33% of
// the cases, before one of the second in 9%, before all others in 1%, and after one of the last in 0.2%.
const words = (text) => text.split(' ');
const BEFORE = new Set(words('nhưng nếu và hoặc thì mà vì để nên khiến bởi hay là đều'));
const MAYBE_BEFORE = new Set(words('cũng khi do vẫn sẽ rồi như đã với tại sau đang trong có ở từ về'));
const NOT_AFTER = new Set([...BEFORE, ...words('cũng khi vẫn sẽ như đã với đang trong có ở từ về của các những một mỗi còn rất không ' +
  'bị được phải cho cần muốn mười mươi trăm nghìn')]);
// After a pause the voice goes on when it has a whole phrase or this many tokens (ten syllables), so that
// slow text gives few long phrases and not many short ones.
const ENOUGH_TOKENS = 42;
// When the text stops, in seconds: the first words are spoken after START_WAIT even if they are few, a pause
// is made RESERVE before all has been heard, and it lasts for PAUSE_WAIT if there is something to say then.
const START_WAIT = 0.4, RESERVE = 0.15, PAUSE_WAIT = 1;
const PLENTY = 1; // with so many seconds left to hear, there is no hurry
const SETTLE = 600; // after so many new characters, what has been spoken is put aside
// Seconds of silence before and after a sound, and how much of that a sentence has at its own start and end.
const AROUND = [['cuoi', 0.25, 0.2], ['tho_dai', 0.35, 0.12], ['', 0.3, 0.28]], EDGE = 0.1;
const OWN_PAUSE = 0.2; // what the voice is silent for by itself where a phrase ends and the next one begins

const MARKS = /^["'“”‘’()[\]{}«».,;:!?…]+|["'“”‘’()[\]{}«».,;:!?…]+$/g;
const bare = (word) => word.replace(MARKS, '');
// Where a text may be cut in two that are read on their own: after a line or after a sentence. How the second half
// has to begin: with a word that is known, or inside a line with what can never be Markdown or belong to a line break.
const CUT = /(?:\n|[.!?…]["'”’)»*_]*[^\S\n])\s*(?=\S)/g;
const BEGINS = /^[ \ue000-\uf8ff]*[\p{L}\p{N}_]{2}/u, GOES_ON = /^[^\s\d#>*+•–|:_=~`-][^\n]{40}/, TAGGED = /[\ue000-\uf8ff]/;
const SENTENCE_END = /^["'”’)»\]]*(?:[.!?…]+["'”’)»\]]*(?:\s|$)|\n)/;

/** Remembers the last results of a function with a string. */
function remember(f, most = 1000) {
  const known = new Map();
  return (key) => {
    if (!known.has(key)) {
      if (known.size >= most) known.clear();
      known.set(key, f(key));
    }
    return known.get(key);
  };
}

/** A Vietnamese syllable in small letters: nothing that follows changes how it is read. */
const isOrdinary = remember((word) => /^\p{L}+$/u.test(word) && word.slice(1) === word.slice(1).toLowerCase() &&
  (word.length > 1 || !/^[\x00-\x7f]*$/.test(word)) && syllable(word.toLowerCase().normalize('NFC')) !== null, 20000);

/**
 * How much of an unfinished text is read in the same way whatever comes next. That part ends with an
 * ordinary word. Numbers, abbreviations, signs and foreign words are only certain when two more words
 * follow; for a foreign word one that is clearly Vietnamese will do. Words without diacritics, such as
 * "do" and "bay", need a clearly Vietnamese one in their sentence. The mark after the last word is not
 * certain: a short sentence can still be joined to the next one, and "." may become "...".
 */
export function certain(text) {
  const found = [...text.matchAll(/\S+/g)], ascii = (word) => /^[\x00-\x7f]*$/.test(word);
  if (found.length && !/[\s,;:!?.…)”»][^\p{L}\p{N}_]*$/u.test(text)) found.pop(); // there may be more letters
  let end = 0, wait = 0, foreign = false, vietnamese = false;
  for (const { 0: all, index } of found) {
    const word = bare(all);
    if (isOrdinary(word)) {
      vietnamese ||= !ascii(word);
      wait -= foreign && !ascii(word) ? 2 : 1;
      if (wait <= 0 && vietnamese) end = index + all.replace(/["'“”‘’()[\]{}«».,;:!?…]+$/, '').length;
    } else {
      wait = 2;
      foreign = word.length > 1 && /^\p{L}+$/u.test(word) && word !== word.toUpperCase();
    }
    vietnamese &&= !/[.!?…][^\p{L}\p{N}_]*$/u.test(all);
  }
  return end;
}

/** The text with its open brackets closed: only a pair of them is read as two pauses. */
function closed(text) {
  let ends = '';
  for (const c of text) {
    if (c === '(' || c === '[') ends = (c === '(' ? ')' : ']') + ends;
    else if (ends && c === ends[0]) ends = ends.slice(1);
  }
  return text + ends;
}

/** A line in pieces of at most MAX_CHARS, cut between sentences or else between words. */
function* linePieces(line) {
  while (line.length > MAX_CHARS) {
    const head = line.slice(0, MAX_CHARS), ends = [...head.matchAll(/([a-zà-ỹđ]{2})[.!?…]+\s+/g)].map((m) => m.index + m[0].length);
    const cut = ends.at(-1) ?? (head.lastIndexOf(' ') + 1 || MAX_CHARS);
    yield line.slice(0, cut);
    line = line.slice(cut);
  }
  yield line;
}

/**
 * Which written words the spoken ones stand for: "ngày 15/3" is read as "ngày mười lăm tháng ba". For every
 * spoken word [text, whether it is the last one of that text]. Words that are the same in both are found
 * first (the longest common sequence); what is between them belongs together.
 */
function written(text, spoken) {
  const from = text.split(/\s+/).filter((word) => /[^\p{P}\s]/u.test(word)), key = (word) => bare(word).toLowerCase();
  const a = from.map(key), b = spoken.map(key), n = a.length, m = b.length;
  const same = Array.from({ length: n + 1 }, () => new Uint16Array(m + 1));
  for (let i = n - 1; i >= 0; i--) {
    for (let j = m - 1; j >= 0; j--) same[i][j] = a[i] === b[j] ? same[i + 1][j + 1] + 1 : Math.max(same[i + 1][j], same[i][j + 1]);
  }
  const out = [];
  for (let i = 0, j = 0; j < m;) {
    let k = i, l = j; // up to the next word that is in both
    while (k < n && l < m && a[k] !== b[l]) {
      if (same[k + 1][l] >= same[k][l + 1]) k++;
      else l++;
    }
    if (k === n || l === m) [k, l] = [n, m];
    const pairs = k - i === l - j; // as many written as spoken words
    for (let at = j; at < l; at++) {
      if (pairs) out.push([from[i + at - j], true]);
      else out.push([from.slice(i, k).join(' ') || spoken[at], at === l - 1 || i === k]);
    }
    if (l < m) out.push([from[k], true]);
    [i, j] = [k + 1, l + 1];
  }
  return out;
}

/** What the language needs, with the results that are asked for again and again. */
export class Language {
  constructor(text) {
    this.text = text;
    const id = (c) => text.vocab[c];
    this.space = id(' ');
    this.comma = id(',');
    this.light = id('‿'); // a comma without a pause, if the model has learnt it
    this.commas = new Set([...',;:—…'].map(id).filter((i) => i !== undefined));
    this.marks = new Set([...' ;:,.!?—…‿'].map(id).filter((i) => i !== undefined));
    /** The sentences of a text, in words. */
    this.split = remember((part) => text.sentences(part).map((s) => s.text));
    /** The ids of a sentence, and where in them every word ends, together with the mark after it. */
    this.tokens = remember((sentence) => {
      const ids = Array.from(text.ids(sentence)), ends = []; // one that is cut off ends with a full stop, too
      for (let i = 2; i < ids.length; i++) if (this.marks.has(ids[i - 1]) && !this.marks.has(ids[i])) ends.push(i);
      return { ids, ends: [...ends.slice(0, -1), ids.length] };
    });
  }

  /** The sentence with the pauses that a voice makes on its own; unfinished, only what is settled of it. */
  addPauses(sentence, voice, phrasing, final = true) {
    if (final || phrasing !== 0) return this.text.addPauses(sentence, voice, phrasing, final);
    return sentence.replace(/[,.;:!?…—\s]+$/, '');
  }

  /** The ids of a sentence without the pauses that a voice does not make at its commas, and up to which of them that is settled. */
  lightCommas(ids, voice, final = true) {
    return this.text.lightCommas(ids, voice, final);
  }

  belongTogether(first, second) {
    return this.text.belongTogether(first, second);
  }
}

/**
 * One text, spoken while it is being written:
 *
 *     const live = new LiveSpeech(voice, options);
 *     for (const piece of pieces) for (const audio of live.feed(piece)) play(audio);
 *     for (const audio of live.finish()) play(audio);
 *
 * `follow` takes the text from an asynchronous source and also makes pauses when that is slow.
 */
export class LiveSpeech {
  /**
   * `turn` is a Turn of the engine, and `manner` a voice of core.js: `{ name, mix(mood) -> { vector, colour },
   * moods, sounds, recordings() }`. `sounds` are the names of its sounds; `recordings` gives them once they
   * have been loaded.
   */
  constructor(turn, language, manner, { mood = '', speed = 1, pitch = 0, phrasing = null, markdown = true, pause = SENTENCE_PAUSE, settle = SETTLE } = {}) {
    Object.assign(this, { turn, language, manner, mood, speed, pitch, phrasing, markdown, settleAfter: settle });
    this.tags = new Tags(manner.moods.length ? [NEUTRAL, ...manner.moods] : [], manner.sounds);
    this.pauses = [pause, pause + PARAGRAPH_PAUSE - SENTENCE_PAUSE];
    this.recorder = new Recorder();
    this.text = '';
    this.aside = 0; // so much of it has been spoken and need not be read again,
    this.behind = [0, 0]; // with so many words and sounds
    this.within = null; // the mood that goes on after it, if that is inside a paragraph
    this.settleAt = settle; // the length of the rest at which more of it is put aside
    this.open = ['', '']; // the last piece of the text: what is certain, and the rest
    this.made = 0; // samples
    this.spoken = 0; // words
    this.played = 0; // sounds
    this.soundEnd = -1; // samples after the last of them
    this.rest = 0; // seconds of silence that it needs
    this.log = []; // samples after each word
    this.run = null; // the token of the sentence with which this run of the engine began
    this.piece = FIRST_PIECE;
    this.stopped = false; // by pause(), after this many words:
    this.paused = 0;
    this.gap = 0; // silence before the next piece, in seconds
    this.late = false; // the listener already waits in silence
    this.looking = 0; // seconds that it takes to go through the text
    this.hurry = this.plenty = false; // how much the next words are needed
    this.patience = 0; // how long the listener may wait for the next words, in seconds
  }

  /** As this speech has left it, whoever else has used it in the meantime. */
  get engine() {
    return this.turn.engine;
  }

  /** Whether there is a tag for a recording in the end of the text together with this. */
  wantsSounds(text) {
    if (!text.includes(']')) return false;
    const tags = (this.text.slice(-32) + text).matchAll(/\[([^[\]\n]{1,30})\](?!\()/g);
    return [...tags].some(([, tag]) => this.manner.sounds.includes(this.tags.known(tag)));
  }

  /** The audio that can be made now that this text has been added. */
  *feed(text) {
    this.text += text;
    this.settle();
    yield* this.speak(this.sentences());
  }

  /** The rest of the audio: no more text than this will come. */
  *finish(text = '') {
    this.text += text;
    yield* this.speak(this.sentences(true));
  }

  /**
   * Say what is certain and end it like a phrase, so that silence can follow. The voice stops at the end
   * of the sentence if that has come, else where a sound is wanted, else after the last comma, else
   * before the last word that often opens a phrase, else after the last word that can end one.
   */
  *pause() {
    const before = [...this.sentences()], last = before.pop();
    if (!last || last.complete) return;
    const first = before.reduce((n, s) => n + s.ends.length, this.behind[0]), [text, rest] = this.open, end = SENTENCE_END.exec(rest);
    let phrase;
    if (end) {
      const spoken = this.addPauses(this.language.split(closed(text + rest.slice(0, end[0].length))).at(-1)), { ids, ends } = this.language.tokens(spoken);
      phrase = { ...last, text: spoken, ids: this.lightCommas(ids)[0], ends, complete: true };
    } else phrase = this.phrase(last, this.spoken - first, Math.max(this.paused - first, 0), rest);
    if (!phrase) return;
    yield* this.speak([...before, phrase]);
    this.stopped = true;
    this.paused = this.spoken;
    this.patience = PAUSE_WAIT;
    if (end) this.run = null;
  }

  /**
   * Speak the text of a source until it ends: `get(seconds)` gives (a promise of) the next piece, null at
   * the end and undefined if none came in time. An empty text means that no more will come for a while:
   * what is there is spoken at once. `heard` tells how many samples the listener has heard so far. When
   * that shows that the text is late, a pause is made; START_WAIT, RESERVE and PAUSE_WAIT say when.
   */
  async *follow(get, heard, clock) {
    const left = () => (this.made - heard()) / RATE;
    let made = 0, due = 0, idle = true; // idle: nothing can be said before more text comes
    let looked = 0, cost = 0, unseen = 0; // when the text was last looked at, how long that took, how much has come since
    for (;;) {
      const text = await get(idle ? Infinity : Math.max(due - clock(), 0));
      // To look at a long text takes a while. If there is no hurry, that is not done for every letter.
      if (text && left() > PLENTY && clock() < looked + 20 * cost && unseen < 10000) {
        this.text += text;
        [due, idle, unseen] = [looked + 20 * cost, false, unseen + text.length];
        continue;
      }
      if (text === undefined && !unseen) {
        // It may be played later than it was made. `heard` may be a little behind.
        if (left() + Math.min(this.patience, 0) > 0.05) {
          due = clock() + left() + this.patience;
          continue;
        }
        // First the words that only lack what the decoder looks ahead: their pitch changes by 0.1
        // semitone at most, and the text may come before the voice has to stop.
        Object.assign(this, { late: left() <= 0, hurry: true, plenty: false });
        yield* this.speak(this.sentences());
        this.hurry = false;
        if (this.made === made) yield* this.pause();
        idle = this.made === made;
      } else {
        Object.assign(this, { late: left() <= 0, plenty: left() > PLENTY });
        if (text === null) {
          yield* this.finish();
          return;
        }
        looked = clock();
        yield* text === '' ? this.pause() : this.feed(text ?? '');
        [cost, idle, unseen] = [this.looking, false, 0];
        if (!made) due = clock() + START_WAIT;
      }
      if (this.made > made) {
        made = this.made;
        due = clock() + left() + this.patience;
      }
    }
  }

  /** The text that has been spoken after so many samples, without Markdown; with the tags that had an effect if wanted. */
  heard(samples, tags = false) {
    let n = 0;
    while (n < this.log.length && this.log[n] <= samples) n++;
    const text = this.marked(), ends = [...text.matchAll(/[^\s\ue000-\uf8ff]+/g)].map((m) => m.index + m[0].length);
    let low = 0, high = ends.length; // how many written words are not more than the spoken ones
    while (low < high) {
      const middle = (low + high) >> 1;
      if (this.count(text.slice(0, ends[middle])) <= n) low = middle + 1;
      else high = middle;
    }
    const said = low ? text.slice(0, ends[low - 1]) : '';
    return tags ? this.tags.spell(said) : dropMarks(said);
  }

  // Text

  /** The plain text, with marks for the tags. */
  marked(text = this.text) {
    return plain(this.tags.mark(text), this.markdown);
  }

  /**
   * Put aside what has been spoken, so that a long text need not be read from its start for every piece that
   * comes. It is cut only where both halves on their own are read like the whole, now and later.
   */
  settle() {
    const text = this.text.slice(this.aside);
    if (text.length < this.settleAt) return;
    this.settleAt = text.length + this.settleAfter / 2;
    const parts = [...this.parts(this.marked(text), this.within)], spoken = [this.behind]; // words and sounds after each part
    for (const part of parts.slice(0, -1)) { // the last of them is still being written
      const [n, k] = spoken.at(-1), next = [n + this.length(part.text), k + part.sounds.length];
      if (next[0] > this.spoken || next[1] > this.played) break;
      spoken.push(next);
    }
    const cuts = Array.from(text.trimEnd().matchAll(CUT), (m) => m.index + m[0].length), same = (a, b) => JSON.stringify(a) === JSON.stringify(b);
    const until = (cut) => {
      const marked = this.marked(text.slice(0, cut)).replace(/\n+$/, '');
      return { marked, before: [...this.parts(marked, this.within)] };
    };
    let low = 0, high = cuts.length; // the first cut with more before it than has been spoken
    while (low < high) {
      const middle = (low + high) >> 1;
      if (until(cuts[middle]).before.length < spoken.length) low = middle + 1;
      else high = middle;
    }
    for (const cut of cuts.slice(Math.max(low - 8, 0), low).reverse()) {
      const head = text.slice(0, cut), rest = text.slice(cut), { marked, before } = until(cut), after = this.marked(rest), n = before.length;
      if (!same(before, parts.slice(0, n))) continue;
      let within = null;
      if (head.slice(head.trimEnd().length).includes('\n')) {
        if (!BEGINS.test(after)) continue; // it may still turn out to go on with the line before
      } else {
        if (!GOES_ON.test(rest) || TAGGED.test(marked.split('\n\n').at(-1))) continue;
        within = parts[n].mood;
      }
      if (!same([...this.parts(after, within)], parts.slice(n))) continue;
      Object.assign(this, { aside: this.aside + cut, behind: spoken[n], within, settleAt: rest.length + this.settleAfter });
      return;
    }
  }

  addPauses(sentence, final) {
    return this.language.addPauses(sentence, this.manner.name, this.phrasing, final);
  }

  lightCommas(ids, final) {
    return this.language.lightCommas(ids, this.manner.name, final);
  }

  /**
   * The parts of a marked text that are normalized one by one: `{ text, pause, mood, sounds }`. `within` is the mood
   * that goes on if the text begins inside a paragraph.
   */
  *parts(text, within = null) {
    const [between, before] = this.pauses;
    let pause = within === null ? before : between, mood = within ?? this.mood;
    for (const paragraph of text.split('\n\n')) {
      for (const segment of this.tags.segments(paragraph, mood)) {
        let start = 0;
        for (const piece of linePieces(segment.text)) {
          const stop = start + piece.length, last = segment.text.length;
          const sounds = segment.sounds.filter(([at]) => (start <= at && at < stop) || (at === stop && stop === last));
          yield { text: piece, pause, mood: segment.mood, sounds: sounds.map(([at, name]) => [at - start, name]) };
          start = stop;
          pause = between;
        }
      }
      [pause, mood] = [before, this.mood];
    }
  }

  /** How many words are spoken for a part. */
  length(text) {
    return this.language.split(closed(text)).reduce((n, sentence) => n + this.language.tokens(sentence).ends.length, 0);
  }

  /** How many words are spoken for a marked text. */
  count(text) {
    let n = 0;
    for (const part of this.parts(text)) n += this.length(part.text);
    return n;
  }

  /**
   * All that is certain, sentence by sentence: `{ text, ids, ends, pause, complete, mood, sounds, written, inside }`.
   * The last word of one that is not complete has no mark and no end yet. `inside`: whether it begins in the
   * middle of a written word.
   */
  *sentences(final = false) {
    const begin = performance.now(), rest = this.text.slice(this.aside);
    // A tag at the very end is the text of a link if "(" follows.
    const text = this.marked(final ? rest : rest.replace(/\[[^[\]\n]{1,30}\]$/, '')).replace(/\n+$/, '\n');
    const parts = final ? this.parts(text, this.within) : [...this.parts(text, this.within)];
    this.looking = (performance.now() - begin) / 1000;
    let i = 0;
    for (const { text: part, pause: before, mood, sounds } of parts) {
      const complete = final || ++i < parts.length;
      const end = complete ? part.length : certain(part);
      if (!complete) this.open = [part.slice(0, end), part.slice(end)];
      const places = sounds.filter(([at]) => at <= end)
        .map(([at, name]) => [Math.min(this.length(part.slice(0, at)), this.length(part.slice(0, end))), name]);
      const all = this.language.split(complete ? part : closed(part.slice(0, end)));
      let first = 0, pause = before, seen = 0;
      const spelled = this.spelled(part, all);
      for (const [j, sentence] of all.entries()) {
        const known = complete || j < all.length - 1, settled = this.addPauses(sentence, known), count = words(settled).length;
        // The words after the settled ones are only there because they can change a reading.
        const spoken = known ? settled : [settled, ...words(sentence).slice(count)].join(' ');
        let { ids, ends } = this.language.tokens(spoken);
        const last = first + ends.length;
        // A sound between two sentences of a part belongs to the first of them.
        const here = places.filter(([k]) => (first < k && k <= last) || (k === 0 && first === 0)).map(([k, name]) => [k - first, name]);
        if (!known) { // without the mark after the last word, which is not certain
          const n = this.language.tokens(settled).ends.length;
          ids = ids.slice(0, ends[n - 1] - (n === ends.length ? 2 : 1));
          ends = ends.slice(0, n - 1);
        }
        const [light, certainly] = this.lightCommas(ids, known);
        ids = light;
        if (certainly < ids.length) [ids, ends] = [ids.slice(0, certainly), ends.filter((at) => at <= certainly)];
        const inside = !(spelled[seen - 1]?.[1] ?? true), own = spelled.slice(seen, (seen += words(sentence).length));
        yield { text: spoken, ids, ends, pause, complete: known, mood, sounds: here, written: own, inside };
        pause = this.pauses[0];
        first = last;
      }
      if (places.length && !first) { // nothing but sounds
        yield { text: '', ids: [], ends: [], pause, complete: true, mood, sounds: places, written: [] };
      }
    }
  }

  /** For every word of these sentences what it stands for in the text. */
  spelled(part, sentences) {
    const spoken = sentences.join(' '), last = this.lastSpelled; // the same part has more words once its end is certain
    if (last?.part !== part || last.spoken !== spoken) this.lastSpelled = { part, spoken, words: written(part, sentences.flatMap(words)) };
    return this.lastSpelled.words;
  }

  /**
   * The sentence up to the best place for a pause, or null if it is too early for one. `said` words have
   * been spoken, and the phrase began with the word `begin`.
   */
  phrase(s, said, begin, rest) {
    const { language } = this, { comma, space } = language;
    const { ids: all, ends: allEnds } = language.tokens(s.text); // also what is not settled
    s = { ...s, ids: this.lightCommas(all.slice(0, -2), false)[0], ends: allEnds.slice(0, -1) };
    const ids = [...s.ids, /^[^\p{L}\p{N}_]*[,;:–—-]/u.test(rest) ? comma : space], ends = [...s.ends, ids.length];
    const sounds = new Set(s.sounds.map(([k]) => k));
    const text = [...words(s.text).map(bare), ...(rest.match(/[\p{L}\p{N}_]+/u) ?? [])]; // a foreign word can be read as several
    const worth = (i) => {
      const [word = '', following = ''] = text.slice(i, i + 2);
      if (sounds.has(i + 1)) return 5;
      if (ids[ends[i] - 1] !== space) return 4;
      if (i < begin + 2 || language.belongTogether(word, following)) return 0; // two words are no phrase
      if (BEFORE.has(following)) return 3;
      return MAYBE_BEFORE.has(following) ? 2 : Number(!NOT_AFTER.has(word));
    };
    let best = -1, most = 0;
    for (let i = said; i < ends.length; i++) if (worth(i) >= most && worth(i)) [best, most] = [i, worth(i)];
    return best < 0 ? null : this.until({ ...s, ids, ends }, best + 1);
  }

  /** The first `n` words of a sentence, ending like a phrase: with their mark or a comma. */
  until(s, n) {
    if (s.complete && n === s.ends.length) return s;
    const { space, light, comma } = this.language, ids = s.ids.slice(0, s.ends[n - 1]);
    if ([space, light].includes(ids.at(-1))) ids[ids.length - 1] = comma;
    return { ...s, ids, ends: s.ends.slice(0, n), complete: true, sounds: s.sounds.filter(([k]) => k <= n) };
  }

  // Audio

  /** The audio of the words that have not been spoken yet, as far as it is certain. */
  *speak(sentences) {
    let [count, sounds] = this.behind;
    for (const s of sentences) {
      const first = count;
      count += s.ends.length;
      for (const [k, name] of s.sounds) {
        if (++sounds <= this.played) continue;
        if (this.spoken < first + k) {
          if (k > s.ends.length) return; // the mark before the sound is not certain
          yield* this.say(this.until(s, k), this.spoken - first);
          if (this.spoken < first + k) return;
        }
        if (secondsOf(name) === undefined && !this.manner.recordings()) {
          this.played++;
          continue;
        }
        const sound = this.play(name, s, k);
        if (sound.length) yield sound; // a short pause is there already
      }
      if (this.spoken < count) {
        yield* this.say(s, this.spoken - first);
        if (this.spoken < count) return;
      }
    }
  }

  /** Silence before the next piece, unless it is the first or the listener has waited already. */
  wait(seconds) {
    this.gap = this.made && !this.late ? Math.max(seconds, 0) : 0;
  }

  /** A sound or a pause after `k` words of a sentence. */
  play(name, s, k) {
    const inside = k && !(s.complete && k === s.ends.length); // then the phrase has ended with a pause
    let seconds = secondsOf(name), sound;
    if (seconds !== undefined) {
      if (this.made && this.soundEnd !== this.made) seconds -= OWN_PAUSE;
      sound = new Float32Array(Math.round(Math.max(seconds, 0) * RATE));
      this.wait(0);
      this.rest = inside ? 0 : EDGE; // nothing comes on top of it
    } else {
      const [, before, rest] = AROUND.find(([kind]) => name.startsWith(kind));
      sound = this.recorder.play(this.manner.recordings(), name);
      this.wait(inside ? 0 : Math.max(before - EDGE, (k ? this.pauses[0] : s.pause) / 2));
      this.rest = rest;
    }
    this.played++;
    const audio = this.out(sound);
    this.soundEnd = this.made;
    this.paused = this.spoken; // the sentence may go on, but with a new phrase
    return audio;
  }

  /** A sentence of which so many words have been spoken. */
  *say(s, said) {
    const at = said ? s.ends[said - 1] : 0, rest = s.ids.slice(at), afterSound = this.soundEnd === this.made;
    const enough = s.complete || rest.length >= ENOUGH_TOKENS || rest.some((id) => this.language.commas.has(id));
    if (this.stopped && !enough) return;
    this.stopped = false;
    if (said) this.wait(afterSound ? this.rest : 0);
    else {
      this.wait(afterSound ? this.rest - EDGE : s.pause);
      this.run = null;
    }
    yield* this.read(s, at);
  }

  /** The audio of a sentence from its token `at` on. One that is too long for the model is read in parts. */
  *read(s, at) {
    const { commas, marks, text } = this.language;
    let begin = 0;
    for (const { ids, start, stop } of text.cut(s.ids)) {
      const shift = begin - start, cut = stop + shift; // from a token of the part to one of the sentence
      let limit = cut;
      if (!s.complete && cut === s.ids.length) { // a comma in the second half may end the part
        const half = Math.max((MAX_TOKENS >> 1) + 1, start) + shift;
        while (limit > half && !commas.has(s.ids[limit - 1])) limit--;
      }
      if (at < cut) {
        if (this.run !== begin) {
          if (at > shift && !s.complete && ids.length - (at - shift) < LOOKAHEAD_TOKENS) return;
          const { speed, pitch } = this, start = at - shift;
          this.engine.begin({ ...this.manner.mix(s.mood), speed, pitch, start, goOn: this.run !== null && start > 0 });
          this.run = begin;
        }
        const ended = s.complete && shift + ids.length >= s.ids.length; // no more tokens will come
        this.give(ids, at - shift, ended);
        const places = [], bareEnd = (i) => { // without the mark after the word
          let end = s.ends[i];
          while (end > 1 && (marks.has(s.ids[end - 1]) || !s.ids[end - 1])) end--;
          return end - shift;
        };
        s.ends.forEach((end, i) => {
          if (end <= at || end > limit) return;
          let last = i; // of the spoken words that belong to the same written one
          while (last < s.ends.length - 1 && !(s.written[last]?.[1] ?? true)) last++;
          const isFirst = i ? s.written[i - 1]?.[1] ?? true : !s.inside;
          const word = isFirst && s.written[i] && { text: s.written[i][0], first: Math.max((i ? s.ends[i - 1] : 1) - shift, 0), end: bareEnd(last) };
          places.push({ token: end - shift, spoken: 1, word });
        });
        if (limit === cut && places.at(-1)?.token !== cut - shift) places.push({ token: cut - shift, spoken: 0 }); // in a very long word
        at = shift + (yield* this.words(places, at - shift, ended));
        if (at < cut) return;
      }
      begin = cut;
    }
  }

  /** Bring the tokens of the engine up to date. Those from `at` on have not been heard and may have changed. */
  give(ids, at, ended) {
    const { engine } = this, same = Math.min(ids.length, engine.ids.length);
    let i = at;
    while (i < same && ids[i] === engine.ids[i]) i++;
    if (i < same || (ended && engine.ids.length > ids.length)) engine.takeBack(at);
    if (engine.ids.length < ids.length) engine.add(ids.slice(engine.ids.length));
    if (ended) engine.end();
  }

  /**
   * The audio from the token `at` up to the last of these places that can be said now. A place is `{ token,
   * spoken, word }`: whether a spoken word ends before the token, and which written one, if any, begins
   * with it: `{ text, first, end }`, the last two again tokens. Returns how far that was.
   */
  *words(places, at, ended) {
    const { hurry } = this, frame = (n) => this.engine.starts[places[n].token];
    let ready = 0, done = 0, begun = 0;
    const next = () => { // whether one more is ready
      const { token } = places[ready];
      return (!this.plenty || ended || this.engine.ids.length - token >= LOOKAHEAD_TOKENS) && this.engine.reaches(token);
    };
    if (hurry) {
      const nearly = this.engine.hurry();
      while (ready < places.length && places[ready].token <= nearly) ready++;
    }
    for (;;) {
      if (!hurry) while (ready < places.length && (!ready || frame(ready - 1) - this.engine.heard < this.piece) && next()) ready++;
      if (!ready || frame(ready - 1) <= this.engine.heard) break;
      this.engine.stop = places[ready - 1].token;
      const from = this.engine.heard, audio = this.engine.take(this.piece), start = this.made + this.silence(), words = [];
      const place = (row) => start + (row - from) * HOP;
      this.piece = Math.min(Math.ceil(this.piece * 1.5), LAST_PIECE);
      for (; done < ready && frame(done) <= this.engine.heard; done++) {
        if (!places[done].spoken) continue;
        this.spoken++;
        this.log.push(place(frame(done)));
      }
      for (; begun < ready && (!begun || frame(begun - 1) < this.engine.heard); begun++) {
        const { word } = places[begun];
        if (word) words.push({ text: word.text, start: place(this.engine.startOf(word.first)) / RATE, end: place(this.engine.startOf(word.end)) / RATE });
      }
      this.recorder.hear(audio);
      yield this.out(audio, words);
    }
    if (ready) at = places[ready - 1].token;
    if (hurry) {
      const rest = this.engine.ids.slice(at);
      this.engine.takeBack(at);
      this.engine.add(rest);
    }
    this.engine.settle(at);
    return at;
  }

  /** The samples of silence before the next piece. */
  silence() {
    return Math.round((this.gap / this.speed) * RATE);
  }

  /** A piece with the silence before it, and with the words that begin in it. */
  out(audio, words = []) {
    const silence = this.silence();
    this.gap = 0;
    this.late = false;
    this.patience = -RESERVE;
    this.made += silence + audio.length;
    let all = audio;
    if (silence) {
      all = new Float32Array(silence + audio.length);
      all.set(audio, silence);
    }
    return Object.assign(all, { words });
  }
}
