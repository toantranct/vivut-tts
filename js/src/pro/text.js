/**
 * Vietnamese and English in one text: a language and sounds for every word. The same as src/vivut/text/bilingual.py.
 *
 * The light edition reads a word that could be Vietnamese as Vietnamese, also "the", "a" and "I am" in the middle of an
 * English sentence. Here the whole sentence decides: how a word is spelled, how common it is in either language, and that few
 * sentences change between them after every word. English words get English sounds, and numbers in English clauses are said in
 * English. The rules and the words of the light edition are used as well; text.bin has what is only for this one, made by
 * tools/build_pro_text.py.
 */
import { get, isalnum, r, search, sub } from '../text/python.js';
import { TextFrontend, unpack } from '../text/text.js';
import { Words } from '../text/words.js';
import { normalize_en } from './english.js';
import { spelled } from './units.js';

const WORD = r("(?:(?![\\d_])[\ue000])+(?:['’][a-z]+)?"), LETTERS = r("(?:(?![\\d_])[\ue000])+(?:['’](?:(?![\\d_])[\ue000])+)?");
const CLAUSE_END = /[.!?…:;]+["'”’)\]]*$/, BREAK = r('[,.;:!?][^\ue000]*$'), GOES_ON = r('[,;:][^\ue000]*$'), MARKED = r('[,.!?…][^\ue000]*$');
const ABBREVIATION = r('(?:^|[^\ue000])(?:mr|mrs|ms|dr|prof|st|vs|no|dec|jan|feb|mar|apr|jun|jul|aug|sept?|oct|nov|p\\.?m|a\\.?m|[a-z])\\.$', 'gi');
// What has to be written out before it can be read; a clause of plain words stays as it is.
const WRITTEN = r('[\\d&@#%$€£+=/]|(?<![\ue000])(?:Mr|Mrs|Ms|Dr|Prof|St|vs|etc|approx|Inc|Ltd|Co|dept|[Nn]o|[a-z]\\.[a-z])\\.'
  + '|(?<![\ue000])[A-Z]{2,5}s?(?![\ue000])|(?<![\ue000])(?:[A-Z]\\.){2}');
const HYPHEN = r('(?<=(?![\\d_])[\ue000])-(?=(?![\\d_])[\ue000])'), OUTSIDE = r('[^\ue000)\\]]+$');
const SETTLED = r('[\\s,;:!?.…)”»][^\ue000]*$'), SENTENCE_END = /[.!?…]["'”’)»\]]*$/;
const AROUND = /^["'“”‘’()[\]{}«».,;:!?…]+|["'“”‘’()[\]{}«».,;:!?…]+$/g, BEHIND = /["'“”‘’()[\]{}«».,;:!?…]+$/;
const MARKS = { '.': '.', '…': '.', '!': '!', '?': '?', ',': ',', ':': ',', ';': ',' }; // what they become
const isAscii = (text) => !/[^\x00-\x7f]/.test(text), isDigit = (text) => /\p{Nd}/u.test(text);
const NO_SYLLABLE = 4; // of the kinds of words in text.bin, see tools/build_pro_text.py
const REMEMBERED = 4000; // words
// The sounds of a Vietnamese syllable as those of a foreign word.
const FOREIGN = { '<ngang>': '', '<sac>': 'ɜ', '<sac_nhap>': 'ɜ', 't̪': 't', 'aː': 'a', 'əː': 'ə', ĕ: 'ɛ', iə: 'i ə', iɛ: 'i ɛ', uə: 'u ə', yə: 'y ə' };

/** The frontend. `light` and `own` are the contents of the text.bin of the light edition and of this one. */
export const loadProText = (light, own) => new ProText(unpack(light), unpack(own));

export class ProText extends TextFrontend {
  constructor(light, own) {
    super(light);
    const { price, start, unseen, counts, grammar, moved } = own;
    Object.assign(this, { price, start, grammar: new Set(grammar), moved: new Set(moved.split(' ')) });
    const share = (table, all) => { // how common a word is, as a logarithm
      const found = new Map(Object.entries(table).map(([word, n]) => [word, Math.log(n / all + unseen)])), rare = Math.log(unseen);
      return (word) => found.get(word) ?? rare;
    };
    [this.inVietnamese, this.inEnglish] = [share(counts.vi, counts.nvi), share(counts.en, counts.nen)];
    this.own = new Words({ ...light, ...own }); // the words that this edition reads in another way
    this.known = new Map();
    this.names = Object.fromEntries(Object.entries(this.vocab).map(([token, id]) => [id, token]));
  }

  // Words

  /** How a word in small letters sounds, `{ vi, en }`, and whether it can be a Vietnamese `syllable`. */
  sound(word) {
    let found = this.known.get(word);
    if (found) return found;
    if (this.known.size >= REMEMBERED) this.known.clear();
    const [kind, vi, en] = this.own.find(word) ?? [0], { vi: one, en: other } = !en && word.endsWith("'s") && !this.words.find(word)
      ? { en: this.owned(this.sound(word.slice(0, -2)).en) } : this.words.lookup(word);
    found = {
      vi: vi ? [...vi] : this.together(one ?? other ?? []), en: en ? [...en] : this.together(other ?? one ?? []),
      syllable: /^[a-z]+$/.test(word) && this.words.isVietnamese(word) !== Boolean(kind & NO_SYLLABLE),
    };
    this.known.set(word, found);
    return found;
  }

  /** "neighbor" -> "neighbor's". */
  owned(ids) {
    const last = this.names[ids.at(-1)];
    return [...ids, ...(/^[szʃʒʧʤ]$/.test(last) ? 'iz' : /^[ptkfθ]$/.test(last) ? 's' : 'z')].map((x) => this.vocab[x] ?? x);
  }

  /** A word that is read as several: here they are one word, with the sounds of a foreign one. */
  together(ids) {
    const { vocab, names } = this, space = vocab[' '];
    if (!ids.includes(space)) return ids;
    const parts = [[]];
    for (const id of ids) if (id === space) parts.push([]); else parts.at(-1).push(names[id]);
    return this.words.clear(parts.flatMap((part) => {
      const tone = part.find((t) => /^<.+>$/.test(t)), rest = part.filter((t) => t !== tone), out = [];
      const at = rest.findIndex((t) => /^[aăeəɛioɔuyĕ]/.test(t)); // the vowel
      rest.forEach((t, i) => {
        if (tone && i === at) out.push('ˈ');
        out.push(...(FOREIGN[t] ?? t.replace(/^-/, '')).split(' '));
        if (tone && i === at) out.push(FOREIGN[tone] ?? tone);
      });
      return out.filter(Boolean).map((t) => vocab[t]);
    }).filter((id) => id !== undefined));
  }

  /** How likely a word is in Vietnamese and in English, as logarithms. */
  scores(word) {
    if (!isAscii(word)) return [0, -30];
    if (word.includes("'")) return [-30, 0];
    if (word.length === 1 && !'ai'.includes(word)) return [-6, -6]; // a letter
    if (!this.sound(word.toLowerCase()).syllable) return [-14, -6];
    return [this.inVietnamese(word), this.inEnglish(word)];
  }

  /**
   * All ways to change between the languages at once: for every word after the first, the language of the one before it if its
   * own is Vietnamese (0) and if it is English (1); and how good the best way to either end is.
   */
  paths(words) {
    const before = [];
    let best = this.scores(words[0]).map((x, k) => x + this.start[k]);
    for (const word of words.slice(1)) {
      const row = [], now = this.scores(word).map((x, k) => {
        const ways = best.map((y, j) => y - (j === k ? 0 : this.price));
        row.push(Number(ways[1] > ways[0]));
        return ways[row[k]] + x;
      });
      before.push(row);
      best = now;
    }
    return { before, best };
  }

  /** Which words of a sentence are English: the likeliest of all ways to change between the languages. */
  areEnglish(words) {
    if (!words.length) return [];
    const { before, best } = this.paths(words), out = [Number(best[1] > best[0])];
    for (const row of before.reverse()) out.push(row[out.at(-1)]);
    return out.reverse().map(Boolean);
  }

  // Sentences

  /** Also "họa" -> "hoạ": it sounds the same, but the reader knows the word so. */
  repairTone(word) {
    return this.moved.has(word) ? word.normalize('NFD').replace(/([\u0300\u0301\u0303\u0309\u0323])([aey])$/, '$2$1').normalize('NFC') : super.repairTone(word);
  }

  /** The numbers and abbreviations of one line in words. English clauses that have some stand in <en>...</en>. */
  spell(text) {
    const parts = [];
    let done = 0;
    for (const [begin, end] of this.englishClauses(text)) {
      const raw = text.slice(begin, end);
      if (!search(WRITTEN, raw)) continue;
      const before = text.slice(done, begin).trimEnd();
      if (before.trim()) {
        let said = super.spell(text.slice(done, begin));
        if (said.endsWith('.') && !/[.!?…]$/.test(before)) said = said.slice(0, -1) + (/[:;,]$/.test(before) ? ',' : ''); // here the sentence goes on
        parts.push(said);
      }
      let said = sub(HYPHEN, ' ', normalize_en(raw));
      if (text.slice(end).trim() && search(GOES_ON, raw) && !search(MARKED, said)) said += ',';
      const words = sub(OUTSIDE, '', said);
      if ([...words].some(isalnum)) parts.push(`<en>${words}</en>${said.slice(words.length).trimEnd()}`); // the marks behind it end the sentence, not only the English
      done = end;
    }
    if (text.slice(done).trim()) parts.push(super.spell(text.slice(done)));
    return parts.filter(Boolean).join(' ');
  }

  /**
   * Where the English clauses of a line begin and end. A clause has three English words in a row, one of them of English
   * grammar, or no Vietnamese word at all. The numbers in it belong to it, and those at its end if no Vietnamese word follows.
   * "Gửi file PDF lúc 3pm" has none: Vietnamese people say such numbers in Vietnamese.
   */
  englishClauses(text) {
    const tokens = [...text.matchAll(/\S+/g)].map((m) => ({ text: m[0], begin: m.index, end: m.index + m[0].length })), out = [];
    for (const token of tokens) { // not for numbers, signs and single letters: they go with the words around them
      const word = (token.text.match(LETTERS.for(token.text)) ?? []).reduce((a, b) => (b.length > a.length ? b : a), '').toLowerCase().replaceAll('’', "'");
      if (word && !isDigit(token.text) && (word.length > 1 || 'ai'.includes(word))) token.word = word;
    }
    const known = tokens.filter(({ word }) => word);
    this.areEnglish(known.map(({ word }) => word)).forEach((is, i) => (known[i].english = is));
    let first = 0;
    for (let end = 1; end <= tokens.length; end++) {
      const { text: last } = tokens[end - 1];
      if (end < tokens.length && (!CLAUSE_END.test(last) || search(ABBREVIATION, last))) continue;
      const only = tokens.slice(first, end).every(({ english }) => english ?? true);
      for (let i = first; i < end; i++) {
        if (!tokens[i].english) continue;
        let stop = i;
        while (stop < end && (tokens[stop].english ?? true)) stop++;
        const begin = tokens.slice(first, i).some(({ word }) => word) ? i : first;
        let until = stop;
        while (until < end && !tokens[until - 1].word && !search(BREAK, tokens[until - 1].text)) until--; // a number before a Vietnamese word is said in Vietnamese
        const own = tokens.slice(begin, until).filter(({ word }) => word), grammar = own.some(({ word }) => this.grammar.has(word));
        if ((grammar && own.length >= 3) || (only && (own.length >= 2 || grammar))) out.push([tokens[begin].begin, tokens[until - 1].end]);
        i = stop - 1;
      }
      first = end;
    }
    return out;
  }

  /** The words of a normalized sentence, `{ text, english, lead, ids, tail }`: how each sounds, with the marks before and after it. */
  phonemize(sentence) {
    let inside = false;
    const words = sentence.split(/\s+/).filter(Boolean).map((text) => {
      inside ||= text.includes('<en>'); // letters that are spelled: the normalizer has put these tags around them
      const word = { text: text.replace(/<\/?en>/g, ''), tagged: inside };
      inside &&= !text.includes('</en>');
      word.bare = search(WORD, word.text)?.[0].replaceAll('’', "'") ?? '';
      return word;
    }).filter(({ text }) => text);
    const known = words.filter(({ bare }) => bare);
    this.areEnglish(known.map(({ bare }) => bare)).forEach((is, i) => (known[i].english = is || known[i].tagged));
    for (const word of words) {
      const marks = [[], []], ids = [];
      let mark = null;
      for (const { text, known: isWord } of this.words.split(word.text).flatMap(({ tokens }) => tokens)) {
        if (isWord) {
          ids.push(...this.sound(text.replaceAll('’', "'"))[word.english ? 'en' : 'vi']);
          mark = null;
        } else if (get(MARKS, text) && MARKS[text] !== mark) {
          mark = MARKS[text];
          marks[ids.length ? 1 : 0].push(this.vocab[mark]);
        }
      }
      Object.assign(word, { lead: marks[0], ids, tail: marks[1] });
    }
    return words;
  }

  /** The token ids of a sentence, with BOS and EOS. It is closed with a full stop if it has no mark of its own. */
  ids(sentence) {
    return this.read(sentence).ids;
  }

  /** The same, and how its words are spelled. */
  read(sentence) {
    let text = sentence.replace(/[\s,;:…—]+$/, '');
    if (text.lastIndexOf('<en>') > text.lastIndexOf('</en>')) text += '</en>'; // it goes on, perhaps in the middle of English words
    if (text && !/[.!?]$/.test(text)) text += '.';
    const said = this.phonemize(text), ids = [0], isMark = (id) => id === 0 || this.marks.has(id), space = this.vocab[' '];
    this.marks ??= new Set([...';:,.!?—…'].map((c) => this.vocab[c]));
    for (const { lead, ids: own, tail } of said) {
      if (own.length && !lead.length && !isMark(ids.at(-1))) ids.push(space); // "path ,that": the comma goes to the word before it
      ids.push(...lead, ...own, ...tail);
    }
    return { ids: [...ids, 0], words: spelled(said.map((word) => word.text)) };
  }

  /** This edition decides by itself where it pauses. */
  addPauses(sentence, voice, strength, final = true) {
    return final ? sentence : sentence.replace(/[,.;:!?…—\s]+$/, '');
  }

  lightCommas(ids) {
    return [ids, ids.length];
  }

  // For a text that is still being written

  /**
   * How many words from the first one on have their language, whatever follows them: the best ways through the sentence are the
   * same up to there, whether it goes on in Vietnamese or in English.
   */
  settled(words) {
    if (!words.length) return 0;
    const { before, best } = this.paths(words);
    if (Math.abs(best[1] - best[0]) > this.price + 1e-6) return words.length; // one of them leads to both
    let ways = [0, 1], n = words.length;
    while (ways[0] !== ways[1] && n > 1) {
      n--;
      ways = ways.map((k) => before[n - 1][k]);
    }
    return ways[0] === ways[1] ? n : 0;
  }

  /**
   * How much of an unfinished text is read in the same way whatever comes next. That part ends with a plain word whose language
   * is settled. Numbers, abbreviations and signs are only certain when two more words follow, or one that is clearly Vietnamese
   * after a foreign name. Beside English words it also has to be clear whether these are an English clause, since then the
   * number is said in English, too. The mark after the last word is not certain.
   */
  certain(text) {
    const found = [...text.matchAll(/\S+/g)];
    if (found.length && !search(SETTLED, text)) found.pop(); // there may be more letters
    let begin = 0; // of the last sentence
    for (let i = found.length - 1; i > 0 && !begin; i--) if (SENTENCE_END.test(found[i - 1][0])) begin = i;
    const words = [], open = [], ready = [];
    let wait = 0, foreign = false;
    found.forEach(([all], i) => {
      const word = all.replace(AROUND, ''), plain = isPlain(word);
      if (plain) wait = word === 'a' || word === 'i' ? 1 : wait - (foreign && !isAscii(word) ? 2 : 1); // in a chat "a" is "anh"
      else if (word) [wait, foreign] = [2, word.length > 1 && /^\p{L}+$/u.test(word) && word !== word.toUpperCase()];
      if (i >= begin) {
        if (plain) words.push(word.toLowerCase().replaceAll('’', "'"));
        else open.push([i, words.length]); // so many words before it
      }
      ready.push([wait <= 0 && plain, words.length]);
    });
    const known = this.settled(words), english = this.areEnglish(words);
    let last = found.length;
    for (const [i, n] of open) {
      let low = n, high = n; // the words around it that may be one clause with it
      while (low && english[low - 1]) low--;
      while (high < words.length && english[high]) high++;
      if (low === high || (high < known && high < words.length)) continue; // there is no English beside it, or a Vietnamese word has ended it
      if (high - low >= 3 && high >= n + 1 && words.slice(low, high).some((word) => this.grammar.has(word))) continue;
      last = Math.min(last, i);
    }
    for (let i = last - 1; i >= 0; i--) {
      const [good, n] = ready[i];
      // That part is read on its own, so its last words must not need those behind them.
      if (good && (i < begin || (n <= known && this.areEnglish(words.slice(0, n)).every((is, k) => is === english[k])))) {
        return found[i].index + found[i][0].replace(BEHIND, '').length;
      }
    }
    return 0;
  }
}

const PLAIN = r("^(?:(?:(?![\\d_])[\ue000])+(?:['’][a-z]+)?)$");
/** A word in small letters of either language, and no short form such as "Tp" and "Ms": it is read as it stands there. */
function isPlain(word) {
  return Boolean(search(PLAIN, word)) && word.slice(1) === word.slice(1).toLowerCase() && /[aeiouyà-ỹ]/.test(word.toLowerCase())
    && (word.length > 1 || !isAscii(word) || 'ai'.includes(word));
}
