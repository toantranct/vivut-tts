/**
 * HTML in a text is not read: "<b>", "<br/>", "<a href=...>". But "<" and ">" are in "x<y và y>z", and so is
 * "<A>", one of several answers. The same patterns as in src/vivut/text/split.py.
 */
const LONGER = 'abbr|article|aside|audio|big|blockquote|body|br|break|button|caption|center|cite|code|col|dd|del|details|dfn|div|dl|dt|em|figcaption|'
  + 'figure|font|footer|form|h[1-6]|head|header|hr|html|iframe|img|input|ins|kbd|label|li|link|main|mark|meta|nav|ol|option|pre|samp|script|section|select|'
  + 'small|source|span|speak|strike|strong|style|sub|summary|sup|svg|table|tbody|td|textarea|tfoot|th|thead|time|title|tr|tt|ul|var|video|wbr';
/** The names of tags as a part of a pattern, in small and large letters. One letter alone only counts in small. */
export const HTML_NAMES = `[abipqsu]|${LONGER.replace(/[a-z]/g, (c) => `[${c}${c.toUpperCase()}]`)}`;
const HTML = `</?(?:${HTML_NAMES})(?:\\s+[a-zA-Z:-]+\\s*=[^<>\\n]*)?\\s*/?>`;
const TAG = new RegExp(HTML, 'g'), NO_TAG = new RegExp(`(?!${HTML})<(?=/?[a-zA-Z])`, 'g');

/** The text with a space for every tag. */
export const withoutHtml = (text) => text.replace(TAG, ' ');

/** The text with a space behind every other "<" before a letter, so that no pattern takes it for the beginning of a tag. */
export const spareSigns = (text) => text.replace(NO_TAG, '< ');
