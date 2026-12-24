/**
 * Tags in a text, such as [vui] and [cười], and the text around them: what src/vivut/engine/style.py
 * and the text part of live.py do. A tag asks for a mood or a sound. A mood holds from its sentence to
 * the next mood or to the end of the paragraph, and [bình thường] ends it. [nghỉ 2s], [nghỉ 300ms] and
 * [nghỉ] are silence at just this place, and so is [pause 2s].
 */

export const NEUTRAL = 'binh_thuong';
const SPELLED = ['vui', 'ân cần', 'buồn', 'ngạc nhiên', 'gấp', 'bực', 'bình thường', 'cười', 'cười nhẹ', 'cười to',
  'thở dài', 'hắng giọng', 'hít thở', 'ừm', 'à', 'ờ'];
const LABELS = Object.fromEntries(SPELLED.map((tag) => [slug(tag), tag]));

// While a text is prepared, a private character stands for each tag. That of a pause tells how long it is.
const FIRST = 0xe000, FIRST_PAUSE = 0xe100, MARK = /([\ue000-\uf8ff])/;
const USUAL_PAUSE = 0.8, LONGEST_PAUSE = 10; // seconds; what is longer is cut

/** The seconds of a tag such as "nghỉ 2s", "nghỉ 1,5 giây" or "pause 300ms", undefined for all others. */
function pauseOf(tag) {
  const [, number, unit] = /^(?:nghi|pause)(?:_(\d{1,5}(?:_\d{1,3})?)_?(ms|s|giay)?)?$/.exec(slug(tag)) ?? [null];
  if (number === undefined) return /^(?:nghi|pause)$/.test(slug(tag)) ? USUAL_PAUSE : undefined;
  return Math.min(Number(number.replace('_', '.')) * (unit === 'ms' ? 0.001 : 1), LONGEST_PAUSE);
}

/** The seconds of a pause by its name among the sounds, undefined for a recording. */
export const secondsOf = (name) => (name.startsWith('pause ') ? Number(name.slice(6)) : undefined);

/** The name that a tag has in files: "ngạc nhiên" -> "ngac_nhien". */
export function slug(tag) {
  const bare = String(tag).toLowerCase().replaceAll('đ', 'd').normalize('NFD').replace(/\p{M}/gu, '');
  return (bare.match(/[a-z0-9]+/g) ?? []).join('_');
}

/** Where sentences end in a text, but not at the full stop of an abbreviation ("TS. Lan", "v.v. và"). */
function stops(text, from = 0) {
  const marks = /[.!?…]+/g, behind = /["'”’)»]*\s+/y, ends = []; // two steps: one pattern would be slow for "......"
  marks.lastIndex = from;
  for (let m; (m = marks.exec(text));) {
    behind.lastIndex = m.index + m[0].length;
    if (!behind.test(text)) continue;
    const before = text.slice(Math.max(m.index - 2, 0), m.index);
    const isShort = m[0][0] === '.' && (!/[a-zà-ỹđ]$/.test(before) || /^\.[\p{L}\p{N}_]$/u.test(before));
    if (!isShort || /[!?…]/.test(m[0])) ends.push(behind.lastIndex);
  }
  return ends;
}

/** Two pieces of a text without the mark that was between them. */
function join(before, after) {
  const rest = after.replace(/^ +/, '');
  if (/^[,.!?;:…]/.test(rest)) return before.replace(/ +$/, '') + rest;
  if (!before || /\s$/.test(before)) return before + rest;
  return !after || /^\s/.test(after) ? before + after : `${before} ${after}`;
}

/** The text without the marks of tags. */
export function dropMarks(text) {
  return text.split('\n\n').map((paragraph) => paragraph.split(MARK).filter((_, i) => i % 2 === 0).reduce(join, '')).join('\n\n');
}

/** The tags that have an effect. All others are taken out of the text and forgotten. */
export class Tags {
  constructor(moods, sounds) {
    this.moods = moods;
    this.sounds = sounds;
    this.names = [...moods, ...sounds];
  }

  /** The name that is meant by a tag: "vui vẻ" is "vui", and [/vui] ends the mood. */
  known(tag) {
    const name = tag.trim().startsWith('/') ? NEUTRAL : slug(tag);
    return this.names.filter((n) => name === n || name.startsWith(`${n}_`)).sort((a, b) => b.length - a.length)[0];
  }

  /** The text with a private character for every tag. One that is not finished is left out. */
  mark(text) {
    return text.replace(/[\ue000-\uf8ff\u{f0000}-\u{10ffff}]/gu, '')
      .replace(/\[([^[\]\n]{1,30})\](?!\()/g, (_, tag) => {
        const seconds = pauseOf(tag), name = this.known(tag);
        if (seconds !== undefined) return String.fromCharCode(FIRST_PAUSE + Math.round(100 * seconds));
        return name ? String.fromCharCode(FIRST + this.names.indexOf(name)) : ' ';
      })
      .replace(/\[(?:[^[\]\n.,;:!?\ue000-\uf8ff]{0,30}|[\p{L}\p{N}_]{4,5} +\d+[.,][\p{L}\p{N}_ ]{0,8})$/u, ''); // also "[nghỉ 1.5"
  }

  name(mark) {
    const pause = mark.charCodeAt(0) - FIRST_PAUSE;
    return pause >= 0 ? `pause ${pause / 100}` : this.names[mark.charCodeAt(0) - FIRST];
  }

  /** The tags again instead of their marks. */
  spell(text) {
    return text.replace(/[\ue000-\uf8ff]/g, (mark) => {
      const name = this.name(mark), seconds = secondsOf(name);
      return seconds === undefined ? `[${LABELS[name] ?? name}]` : `[nghỉ ${seconds}s]`;
    });
  }

  /**
   * A paragraph with marks as `{ text, mood, sounds: [[characters before it, name]] }`, cut where the
   * mood changes and where a sound follows a sentence. A mood is for whole sentences: after the first
   * few words it is that of the next one.
   */
  segments(paragraph, mood) {
    let text = '', sounds = [], later = null;
    const out = [];
    const cut = (at, next) => {
      if (at) {
        out.push({ text: text.slice(0, at), mood, sounds: sounds.filter(([i]) => i < at) });
        sounds = sounds.filter(([i]) => i >= at).map(([i, name]) => [i - at, name]);
        text = text.slice(at);
      }
      mood = next;
      later = null;
    };
    paragraph.split(MARK).forEach((piece, i) => {
      if (i % 2 === 0) {
        const seen = text.trimEnd().length;
        text = join(text, piece);
        if (later !== null && stops(text, seen).length) cut(stops(text, seen)[0], later);
        return;
      }
      const name = this.name(piece);
      const start = /[.!?…]["'”’)»]*\s*$/.test(text) ? text.length : stops(text).at(-1) ?? 0;
      if (this.sounds.includes(name) || secondsOf(name) !== undefined) {
        if (start === text.length) cut(start, later ?? mood);
        sounds.push([text.trimEnd().length, name]);
      } else if (text.slice(start).split(/\s+/).filter(Boolean).length <= 3) cut(start, name);
      else later = name;
    });
    return [...out, { text, mood, sounds }];
  }
}

const LETTER = '[\\p{L}\\p{N}_]';
const ITEM = '(?:#{1,6}\\s+|>\\s*|[-*+•–]\\s+|\\d{1,3}[.)]\\s+|\\d\\ufe0f?\\u20e3\\s*)+'; // how one of a list begins
const TAGS = ' *[\\ue000-\\uf8ff][\\ue000-\\uf8ff ]*';
const MARKDOWN = [
  [`^(${TAGS})(${ITEM})`, 'gmu', '$2$1'], // a tag before an item is for the item
  ['^[ \\t]*(```|~~~)[^\\n`]*$[^]*?(?:^[ \\t]*\\1[^\\n]*$|(?![^]))', 'gmu', ''], // code, also before it ends
  ['^[ \\t|:*_=\\-]+$', 'gmu', ''], // rules, also those of tables
  ['\\]\\([^)\\s]*\\)?|!?\\[|\\]', 'gu', ''],
  ['(?:https?://|www\\.)\\S*[^\\s.,;:!?)]', 'gu', ''],
  [`^[^\\S\\n]*${ITEM}`, 'gmu', '\n'],
  ['(\\d) ?\\* ?(?=\\d)', 'gu', '$1 x '],
  ['\\*+|`+|~~|~(?!\\d)', 'gu', ''],
  [`(^|[^\\p{L}\\p{N}_])_+|(?<!_)_+(?!${LETTER})`, 'gmu', '$1'],
  ['\\|', 'gu', ','],
].map(([pattern, flags, by]) => [new RegExp(pattern, flags), by]);
const ONLY_TAGS = new RegExp(`^(${TAGS})\\n+`, 'gm');

/**
 * A text with marks, without emoji, needless spaces and, if wanted, Markdown, code blocks and links. An
 * empty line separates paragraphs, and every item of a list is a paragraph.
 */
export function plain(text, markdown) {
  text = text.normalize('NFC').replace(/\n[^\S\n]*(?:\n[^\S\n]*)+/g, '\n\n'); // many empty lines would be slow
  if (markdown) for (const [pattern, by] of MARKDOWN) text = text.replace(pattern, by);
  return text
    .replace(/[^\x00-\u024f\u1e00-\u1eff]/gu, (c) => (/[\p{So}\p{Sk}\p{Me}\p{Cf}\p{Cs}\ufe00-\ufe0f]/u.test(c) ? '' : c))
    .replace(/[^\S\n]+/g, ' ')
    .replace(/ (?=[,.!?;:…\n])/g, '')
    .replace(/\n /g, '\n')
    // a line break inside a sentence, as in text from an e-mail
    .replace(/([^\n]{40})\n(?=([\p{L}\p{N}_]))/gu, (_, line, next) => line + (next !== next.toUpperCase() ? ' ' : '\n'))
    .replace(ONLY_TAGS, '$1 ') // they are for what follows
    .replace(/\n+/g, '\n\n')
    .trimStart();
}
