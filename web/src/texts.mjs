/**
 * How well programs turn numbers, dates and abbreviations into words: a table that is counted from the raw results
 * in benchmarks/text/results, so nobody has to copy a number. A sentence counts only if every word is right.
 */
const NAMES = {
  vivut: { name: 'ViVút' },
  'sea-g2p': { name: 'sea-g2p', about: { vi: 'nền của các quy tắc trong ViVút', en: 'the base of the rules in ViVút' } },
  vifasttts: { name: 'ViFastTts', version: '0.3.5' },
  vietnormalizer: { name: 'vietnormalizer' },
  underthesea: { name: 'underthesea', about: { vi: 'text_normalize, dùng để sửa chính tả', en: 'text_normalize, made to correct spelling' } },
  nothing: { name: { vi: 'Giữ nguyên văn bản', en: 'Text left as it is' } },
};
const WORDS = { vi: { system: 'Chương trình', right: 'Câu đúng' }, en: { system: 'Program', right: 'Correct sentences' } };

/** The 95% interval of a share (Wilson). */
function interval(right, of, z = 1.959964) {
  const p = right / of, middle = p + (z * z) / (2 * of), half = z * Math.sqrt((p * (1 - p)) / of + (z * z) / (4 * of * of)), whole = 1 + (z * z) / of;
  return [(middle - half) / whole, (middle + half) / whole];
}

/** `read(name)` gives the text of benchmarks/text/results/<name>.json. The best one comes first. */
export function counted(read) {
  return Object.entries(NAMES).map(([id, { name, version, about }]) => {
    const file = JSON.parse(read(id)), all = Object.values(file.right), right = all.filter(Boolean).length;
    if (file.part !== 'test') throw new Error(`benchmarks/text/results/${id}.json is not the hidden part`);
    return { id, name, version: file.version || version, about, right, of: all.length, share: right / all.length, interval: interval(right, all.length) };
  }).sort((a, b) => b.share - a.share);
}

const percent = (x, lang) => (100 * x).toLocaleString(lang, { minimumFractionDigits: 1, maximumFractionDigits: 1 });
const named = ({ name, version }, lang) => `${name[lang] ?? name}${version ? ` ${version}` : ''}`;

/** Looks like the tables of clarity: the share, a bar with its interval, and the interval in numbers. */
export function textsTable(list, lang) {
  const t = WORDS[lang], x = (value) => `${(100 * value).toFixed(2)}%`;
  return `<div class="measure"><table class="clarity one" role="table" aria-labelledby="text">
<thead role="rowgroup"><tr role="row"><th role="columnheader" scope="col">${t.system}</th><th role="columnheader" scope="col">${t.right}</th></tr></thead>
<tbody role="rowgroup">${list.map((o) => `<tr role="row"${o.id === 'vivut' ? ' class="ours"' : ''}><th role="rowheader" scope="row">${named(o, lang)}${o.about ? ` <small>${o.about[lang]}</small>` : ''}</th><td role="cell" class="noise"><i aria-hidden="true">${t.right}</i><b>${percent(o.share, lang)}%</b><svg aria-hidden="true"><rect width="${x(o.share)}" height="8" y="50%" rx="2"/><line x1="${x(o.interval[0])}" x2="${x(o.interval[1])}" y1="50%" y2="50%"/></svg><small>${o.interval.map((end) => percent(end, lang)).join('–')}</small></td></tr>`).join('\n')}</tbody>
</table></div>`;
}

export const textsRows = (list, lang) => list.map((o) => [named(o, lang) + (o.about ? ` (${o.about[lang]})` : ''), `${o.right}/${o.of}`, `${percent(o.share, lang)}% (${o.interval.map((end) => percent(end, lang)).join('–')})`]);
