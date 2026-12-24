// What rules.js uses of Python: regular expressions that know the letters of all alphabets, and a few functions.

// The characters of \w in Python, as ranges for [...]. Patterns write \ue000 for them, and \ue001 for a \b.
const LETTERS = '0-9A-Z_a-z\xaa\xb2\xb3\xb5\xb9\xba\xbc-\xbe\xc0-\xd6\xd8-\xf6\xf8-\u02c1\u02c6-\u02d1\u02e0-\u02e4\u02ec\u02ee'
  + '\u0370-\u0374\u0376-\u037d\u037f\u0386\u0388-\u03f5\u03f7-\u0481\u048a-\u0559\u0560-\u0588\u05d0-\u05f2\u0620-\u064a\u0660-\u0669'
  + '\u066e-\u1dbf\u1e00-\u1fbc\u1fbe\u1fc2-\u1fcc\u1fd0-\u1fdb\u1fe0-\u1fec\u1ff2-\u1ffc\u2070-\u2079\u207f-\u2089\u2090-\u209c'
  + '\u2102\u2107\u210a-\u2113\u2115\u2119-\u211d\u2124\u2126\u2128\u212a-\u2139\u213c-\u213f\u2145-\u2149\u214e\u2150-\u2189'
  + '\u2460-\u249b\u24ea-\u24ff\u2776-\u2793\u2c00-\u2dff\u3041-\ud7ff\uf900-\ufdff\uff10-\uff19\uff21-\uff3a\uff41-\uff5a\uff66-\uffdc';
// The same in Rust, for normalizer.js: without signs like "²". \< and \> are the beginning and the end of a word.
export const WORD = '0-9A-Z_a-z\xaa\xb5\xba\xc0-\xd6\xd8-\xf6\xf8-\u02d1\u02e0-\u02ee\u0300-\u1fff\u200c\u200d\u203f\u2040\u2054'
  + '\u2071\u207f\u2090-\u209c\u20d0-\u20f0\u2102\u2107\u210a-\u2115\u2119-\u211d\u2124-\u2139\u2145-\u2188\u24b6-\u24e9'
  + '\u2c00-\u2dff\u3041-\ud7ff\uf900-\ufdff';
const EDGE = `(?:(?<=[${LETTERS}])(?![${LETTERS}])|(?<![${LETTERS}])(?=[${LETTERS}]))`;

const compiled = new Map();
export function r(source, flags = 'g') {
  const key = flags + source;
  let found = compiled.get(key);
  if (!found) {
    if (compiled.size > 3000) compiled.clear(); // some patterns contain words of the text
    found = new RegExp(source.replaceAll('\ue000', LETTERS).replaceAll('\ue001', EDGE)
      .replaceAll('\\<', `(?<![${WORD}])`).replaceAll('\\>', `(?![${WORD}])`), flags);
    compiled.set(key, found);
  }
  found.lastIndex = 0;
  return found;
}

/** re.sub: `to` is a function of the match, or a text with $1, $2. A group that took no part is empty. */
export function sub(pattern, to, text) {
  const make = typeof to === 'function' ? to : to.includes('$') ? (m) => to.replace(/\$(\d)/g, (_, i) => m[i] ?? '') : () => to;
  let out = '', from = 0;
  pattern.lastIndex = 0;
  for (let m; (m = pattern.exec(text)); ) {
    out += text.slice(from, m.index) + make(m);
    from = m.index + m[0].length;
    if (!m[0]) pattern.lastIndex++;
  }
  return from || out ? out + text.slice(from) : text;
}
export function search(pattern, text) {
  pattern.lastIndex = 0;
  return pattern.exec(text);
}
export const match = (pattern, text) => r(`^(?:${pattern.source})`, pattern.flags).exec(text);
export const fullmatch = (pattern, text) => r(`^(?:${pattern.source})$`, pattern.flags).exec(text);
/** The matches; if the pattern has a group, what is in it, and lists if it has several. */
export function findall(pattern, text) {
  pattern.lastIndex = 0;
  const found = [...text.matchAll(pattern)], groups = found[0]?.length - 1;
  return found.map((m) => (groups > 1 ? m.slice(1).map((g) => g ?? '') : m[groups || 0] ?? ''));
}
export const splitAt = (pattern, text) => text.split(pattern);

/**
 * The rules one after the other: [need, source, flags, replacement]. `need` has groups of characters, and every match
 * has one of each group; so for most texts most rules need not be tried, nor their patterns compiled. `signs` gives the
 * characters of a text, and some that stand for more ("a known short form").
 */
export function apply(rules, text, signs = (t) => new Set(t)) {
  let found = signs(text);
  for (const [need, source, flags, to] of rules) {
    if (need && !groups(need).every((group) => group.some((c) => found.has(c)))) continue;
    const after = sub(r(source, flags), to, text);
    if (after !== text) [text, found] = [after, signs(after)];
  }
  return text;
}
const needed = new Map();
function groups(need) {
  let found = needed.get(need);
  if (!found) needed.set(need, (found = need.split(' ').map((group) => [...group])));
  return found;
}

export const has = (all, x) => (typeof all === 'string' || Array.isArray(all) ? all.includes(x) : all instanceof Set ? all.has(x) : Object.hasOwn(all, x));
export const get = (table, key, otherwise = null) => (Object.hasOwn(table, key) ? table[key] : otherwise);
export const isdisjoint = (all, list) => ![...list].some((x) => all.has(x));
export const sum = (list) => list.reduce((a, b) => a + Number(b), 0);
export const any = (list) => list.some(Boolean);
export const all = (list) => list.every(Boolean);
export const zip = (a, b) => [...a].slice(0, b.length).map((x, i) => [x, b[i]]);
export const enumerate = (list) => [...list].map((x, i) => [i, x]);
export const isascii = (text) => !/[^\x00-\x7f]/.test(text);
export const islower = (text) => text === text.toLowerCase() && text !== text.toUpperCase();
export const isupper = (text) => text === text.toUpperCase() && text !== text.toLowerCase();
export const isdigit = (text) => /^\p{Nd}+$/u.test(text);
export const isalpha = (text) => /^\p{L}+$/u.test(text);
export const isalnum = (text) => /^[\p{L}\p{N}]+$/u.test(text);
export const removeprefix = (text, start) => (text.startsWith(start) ? text.slice(start.length) : text);
export const removesuffix = (text, end) => (end && text.endsWith(end) ? text.slice(0, -end.length) : text);
export const count = (text, part) => text.split(part).length - 1;
export const find = (text, part) => text.indexOf(part);
export const zfill = (text, width) => text.padStart(width, '0');
const SPACE = ' \t\n\r\v\f\x1c\x1d\x1e\x1f\x85\xa0\u1680\u2000\u2001\u2002\u2003\u2004\u2005\u2006\u2007\u2008\u2009\u200a\u2028\u2029\u202f\u205f\u3000';
export const split = (text, by) => (by === undefined ? text.split(new RegExp(`[${SPACE}]+`)).filter(Boolean) : text.split(by));
export function rstrip(text, signs = SPACE) {
  let end = text.length;
  while (end && signs.includes(text[end - 1])) end--;
  return text.slice(0, end);
}
export function lstrip(text, signs = SPACE) {
  let start = 0;
  while (start < text.length && signs.includes(text[start])) start++;
  return text.slice(start);
}
export const strip = (text, signs) => lstrip(rstrip(text, signs), signs);
