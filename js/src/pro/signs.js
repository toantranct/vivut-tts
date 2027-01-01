/** What english.js needs besides ../text/python.js: its first step, and some more functions of Python. */

const LONGEST = 64; // characters without a space: that keeps every pattern linear in the length of a text
const SAME = { '’': "'", '‘': "'", 'ʼ': "'", '−': '-', '‐': '-', '‑': '-', '½': ' 1/2', '¼': ' 1/4', '¾': ' 3/4', '²': '2', '³': '3', '℃': '°C', '℉': '°F', º: '°', '≤': ' at most ', '≥': ' at least ' };
const KEPT = ',.?!;:…—–"“”\'-$£€₫¥%°&+=/@#~*×÷<>()[]_';

/** One form for quotes, digits and spaces; emoji and unknown signs out. */
export function _clean(text) {
  text = text.normalize('NFC').replace(/[’‘ʼ−‐‑½¼¾²³℃℉º≤≥]/g, (c) => SAME[c]);
  let out = '';
  for (const c of text) {
    if (/[\s\x1c-\x1f\x85]/.test(c)) out += ' ';
    else if (/[\p{L}\p{M}]/u.test(c)) out += /[\ufe00-\ufe0f]/.test(c) ? '' : c;
    else if (/\p{Nd}/u.test(c)) out += digit(c);
    else if (KEPT.includes(c)) out += c;
    else if (!/\p{Cf}/u.test(c)) out += ' ';
  }
  out = out.split(' ').filter(Boolean).join(' ');
  return out.replace(new RegExp(`\\S{${LONGEST}}(?=\\S)`, 'gu'), '$& ');
}

/** The value of a digit of any script: they stand side by side from 0 to 9. */
function digit(c) {
  const code = c.codePointAt(0);
  if (code < 128) return c;
  let n = 0;
  while (n < 9 && /\p{Nd}/u.test(String.fromCodePoint(code - n - 1))) n++;
  return String(n % 10);
}

export function partition(text, by) {
  const at = text.indexOf(by);
  return at < 0 ? [text, '', ''] : [text.slice(0, at), by, text.slice(at + by.length)];
}

export function rpartition(text, by) {
  const at = text.lastIndexOf(by);
  return at < 0 ? ['', '', text] : [text.slice(0, at), by, text.slice(at + by.length)];
}

export const range = (from, to, step = 1) => {
  if (to === undefined) [from, to] = [0, from];
  return Array.from({ length: Math.max(0, Math.ceil((to - from) / step)) }, (_, i) => from + i * step);
};
export const divmod = (a, b) => [Math.floor(a / b), a % b];
