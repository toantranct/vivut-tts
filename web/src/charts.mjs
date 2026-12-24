/**
 * The measurements as pictures that are tables. Every number comes from src/data/*.json, also those in the
 * sentences, and a sentence that new numbers would make wrong is left out.
 *
 * The bars are SVG without a viewBox: positions are per cent of the width, so nothing is distorted, and
 * src/js/speed.js can move everything with `data-x` when the device of the visitor needs a longer scale.
 */
import { processor } from './github.mjs';

const WORDS = {
  vi: {
    system: 'Hệ thống', fast: 'Tốc độ', rtf: 'RTF', first: 'Độ trễ', memory: 'Bộ nhớ', files: 'Model', runtime: 'Môi trường chạy', commercial: 'Dùng thương mại',
    calm: 'Yên tĩnh', noise: 'Tiếng ồn to bằng giọng đọc', here: 'Máy của bạn', browser: 'ViVút trong trình duyệt', seconds: 'giây', none: 'chưa đo', misheard: 'nhận sai',
  },
  en: {
    system: 'System', fast: 'Speed', rtf: 'RTF', first: 'First audio', memory: 'Memory', files: 'Model', runtime: 'Runtime', commercial: 'Commercial use',
    calm: 'Quiet', noise: 'Noise as loud as the voice', here: 'Your device', browser: 'ViVút in this browser', seconds: 's', none: 'not measured', misheard: 'misheard',
  },
};
const say = (x, lang, digits = 0) => x.toLocaleString(lang, { minimumFractionDigits: digits, maximumFractionDigits: digits });
const times = (x, lang) => `×${say(x, lang, x < 9.95 ? 1 : 0)}`;
const long = (ms, lang) => (ms < 995 ? `${say(ms, lang)}\u00a0ms` : `${say(ms / 1000, lang, 1)}\u00a0${WORDS[lang].seconds}`);
const megabytes = (x, lang) => `${say(x, lang, x < 9.95 ? 1 : 0)}\u00a0MB`;
const date = (day, lang) => new Date(`${day}T12:00`).toLocaleDateString(lang === 'vi' ? 'vi' : 'en-GB', lang === 'vi' ? {} : { day: 'numeric', month: 'long', year: 'numeric' });
const local = (x, lang) => (typeof x === 'object' ? x[lang] : x);
/** The name of the model files is plain ("ViVut-1.0-Nano"), that of the voice has its accent. */
export const name = (s) => s.name.replace(/^ViVut-([\d.]+)-?/, 'ViVút $1 ').trim();
/** In a sentence: names are not broken at their hyphens. */
const whole = (s) => `<span class="whole">${name(s)}</span>`;
const text = (x, lang) => (lang === 'vi' ? x.replace(/(\d)\.(\d)/g, '$1,$2') : x);
const main = ({ systems }) => systems.find(({ id }) => id === 'vivut');
const threads = (n) => `${n} CPU thread${n === 1 ? '' : 's'}`;

// Keep the nearest comparisons in view, including the faster and smaller model.
// Both views use one sorted tbody, so the visitor's own row never needs duplicating.
const featured = new Set(['vivut', 'vivut-js', 'sanotts-nano', 'tiny-voca-vi-0.2.1', 'piper', 'vieneu-nano']);
function more(systems, id, lang, explanation, open = false) {
  if (systems.every((o) => featured.has(o.id))) return '';
  const count = say(systems.length, lang);
  const [show, hide] = lang === 'vi' ? [`Xem đủ ${count} hệ thống`, 'Thu gọn bảng'] : [`Show all ${count} systems`, 'Show fewer systems'];
  return `<details class="more"${open ? ' open' : ''}><summary aria-controls="${id}"><span>${show}</span><span>${hide}</span></summary><p>${explanation}</p></details>`;
}

const BROWSERS = { chrome: 'Chrome', firefox: 'Firefox', safari: 'Safari' };
const browser = (o) => `${BROWSERS[o.browser]} ${o.version.split('.')[0]}`;
const list = (parts, lang) => new Intl.ListFormat(lang === 'vi' ? 'vi' : 'en-GB').format(parts);

/** The four numbers below the player, and how they were measured. `inBrowsers` is src/data/browsers.json. */
export function facts(data, inBrowsers, lang) {
  const s = main(data), figures = [times(s.times_real_time, lang), long(s.first_sound_ms, lang), megabytes(s.files_mb, lang), { vi: '0\u00a0đồng', en: 'Free' }[lang]];
  const labels = {
    vi: ['Tốc độ so với thời gian thực', 'Độ trễ đến âm thanh đầu tiên', 'Dung lượng model', 'Miễn phí, kể cả khi dùng thương mại'],
    en: ['Speed relative to real time', 'Until the first audio', 'Model size', 'Also for commercial use'],
  }[lang];
  const clicks = list(inBrowsers.map((o) => `${say(o.click / 1000, lang, 2)} ${{ vi: 'giây', en: 's' }[lang]} (${browser(o)})`), lang);
  const how = {
    vi: `Đo với gói Python, một luồng CPU ${data.cpu} trên máy ảo của GitHub, ${date(data.date, lang)}. Trong trình duyệt, từ lúc bấm đến khi có tiếng mất ${clicks}.`,
    en: `Measured with the Python package on one thread of an ${data.cpu}, a virtual machine of GitHub, ${date(data.date, lang)}. In a browser, it takes ${clicks} from the click to the sound.`,
  }[lang];
  return `<dl class="facts">${figures.map((figure, i) => `<div><dt>${labels[i]}</dt><dd>${figure}</dd></div>`).join('\n')}</dl>
<p class="how">${how} <a href="#measured">${{ vi: 'So sánh với hệ thống khác', en: 'Compare with other systems' }[lang]}</a></p>`;
}

/** How fast the voice is in real browsers, on machines of GitHub (src/data/browsers.json). Nothing, as long as nobody has measured. */
export function browsers(all, lang) {
  if (!all.length) return '';
  const days = [...new Set(all.map((o) => o.run))].map((run) => all.find((o) => o.run === run));
  const title = { vi: 'Tốc độ trong trình duyệt', en: 'Speed in web browsers' }[lang];
  const about = {
    vi: 'Tốc độ so với thời gian thực, trung vị trên một luồng CPU, máy ảo của GitHub.',
    en: 'Speed relative to real time, median on one CPU thread, virtual machines of GitHub.',
  }[lang];
  const log = (o) => `<a href="${o.run}">${{ vi: 'Nhật ký đo ngày', en: 'Log of' }[lang]} ${date(o.date, lang)}</a>`;
  return `<div class="browsers"><h3>${title}</h3>
<dl>${all.map((o) => `<div><dt>${browser(o)}</dt><dd><b>${times(1000 / o.work, lang)}</b>${o.cpu ? ` <small>${processor(o.cpu)}</small>` : ''}</dd></div>`).join('\n')}</dl>
<p class="aside">${about} ${days.map(log).join(', ')}</p></div>`;
}

/** How fast every system is. The hidden row is the device of the visitor (src/js/speed.js); `device: false` leaves it out. `open`: all rows from the start. */
export function speed(data, lang, { labelledby = 'speed-title', device = true, open = false } = {}) {
  const t = WORDS[lang], web = data.systems.find(({ id }) => id === 'vivut-js');
  const max = Math.ceil(Math.max(...data.systems.map((o) => o.times_real_time)) / 10) * 10, step = max > 500 ? 200 : max > 200 ? 100 : 50;
  const x = (value) => `${((value / max) * 100).toFixed(2)}%`;
  const ticks = [1]; for (let at = step; at <= max; at += step) ticks.push(at);
  const line = (at) => `<line class="${at === 1 ? 'one' : 'grid'}" data-x="${at}" x1="${x(at)}" x2="${x(at)}" y2="100%"/>`;
  const bar = (value) => `<svg aria-hidden="true">${ticks.slice(1).map(line).join('')}<rect data-x="${value}" width="${x(value)}" height="12" y="50%" rx="2"/>${line(1)}</svg>`;
  const KEYS = ['rtf', 'first', 'memory', 'files', 'runtime', 'commercial'];
  const row = (o, extra) => `<tr role="row"${extra}><th role="rowheader" scope="row">${o.name}${o.about ? ` <small>${o.about}</small>` : ''}</th>
<td role="cell" class="fast">${o.times}</td><td role="presentation" class="bar">${bar(o.value)}</td>
${KEYS.map((key) => `<td role="cell" class="${key}"><i aria-hidden="true">${t[key]}</i> ${o[key]}</td>`).join('')}</tr>`;
  const rows = [...data.systems].sort((a, b) => b.times_real_time - a.times_real_time).map((o) => row({
    name: name(o), about: o.about?.[lang], value: o.times_real_time, times: times(o.times_real_time, lang), rtf: say(o.rtf, lang, 3), first: long(o.first_sound_ms, lang), memory: megabytes(o.memory_mb, lang), files: megabytes(o.files_mb, lang),
    runtime: o.runtime, commercial: `${o.commercial[lang].split(',')[0]} <small>${local(o.licence, lang)}</small>`,
  }, ` data-times="${o.times_real_time}"${featured.has(o.id) ? '' : ' data-extra'}${o.ours ? ' class="ours"' : ''}`));
  if (device) rows.push(row({ name: t.here, about: t.browser, value: 0, times: '', rtf: '', first: '', memory: t.none, files: megabytes(web.files_mb, lang), runtime: 'JavaScript + WebAssembly', commercial: `${web.commercial[lang]} <small>${web.licence}</small>` }, ' class="ours here" id="here" hidden'));
  // What the table does not say of itself: who is missing.
  const only = data.gpu_only.map((g) => ({
    vi: `${g.name} được đo trên GPU nên không có trong bảng này.`,
    en: `${g.name} was measured on a GPU, so it is not in this table.`,
  }[lang])).join(' ');
  const conditions = {
    vi: `Trung vị của ${data.sentences} câu trên ${data.threads} luồng CPU ${data.cpu}, máy ảo Linux của GitHub. <a href="${data.run}">Nhật ký đo ngày ${date(data.date, lang)}</a>.`,
    en: `Median across ${data.sentences} sentences on ${threads(data.threads)} of an ${data.cpu}, a Linux virtual machine of GitHub. <a href="${data.run}">Log of ${date(data.date, lang)}</a>.`,
  }[lang];
  const note = {
    vi: 'Vạch ×1 là thời gian thực. <strong>RTF</strong> là thời gian xử lý chia cho thời lượng âm thanh. <strong>Độ trễ</strong> là thời gian đến phần âm thanh đầu tiên.',
    en: 'The ×1 line marks real time. <strong>RTF</strong> is processing time divided by audio duration. <strong>First audio</strong> is the time until the first chunk of audio is ready.',
  }[lang];
  const extra = {
    vi: 'Bảng đầy đủ gồm cả môi trường chạy và giấy phép của từng hệ thống.',
    en: 'The full table includes the runtime and licence for each system.',
  }[lang];
  const head = (key) => `<th role="columnheader" scope="col" class="${key}">${t[key]}</th>`;
  return `<p class="about">${conditions}</p>
<div class="measure">${more(data.systems, 'speed-table', lang, extra, open)}<table id="speed-table" class="speeds" role="table" aria-labelledby="${labelledby}" data-max="${max}">
<thead role="rowgroup"><tr role="row">${head('system')}${head('fast')}<td role="presentation" class="bar"><svg aria-hidden="true">${ticks.map((at) => `<text data-x="${at}" x="${x(at)}" y="1em"${at === 1 ? '' : ' text-anchor="middle"'}>×${at}</text>`).join('')}</svg></td>${KEYS.map(head).join('')}</tr></thead>
<tbody role="rowgroup">${rows.join('\n')}</tbody>
</table></div>
<div class="notes"><p>${note}</p><p>${only}</p></div>`;
}

/**
 * Finds a place for the name of every dot of the picture: beside it, or a little higher or lower where another dot or name
 * is in the way. It has to be free at every width that the picture can have, because nothing is moved in the browser.
 * `across` is from 0 to 1, `ticks` are the heights of the lines with their numbers at the right end.
 */
function place(dots, across, down, label, ticks) {
  const WIDTHS = [280, 330, 390, 460, 600, 730].map((width) => ({ width, phone: width < 400, ...(width < 700 ? { letter: 7.1, half: 7 } : { letter: 7.7, half: 8 }) }));
  const taken = WIDTHS.map(({ width }) => [
    ...dots.map((o) => ({ of: o, box: [across(o) * width - 7, across(o) * width + 7, down(o) - 7, down(o) + 7] })),
    ...ticks.map((at) => ({ box: [width - 30, width, at - 16, at - 3] })),
    ...dots.filter(({ id }) => id === 'vivut').map((o) => ({ box: [across(o) * width - 52, across(o) * width + 8, down(o) - 36, down(o) - 12] })),
  ]);
  const box = (o, { width, phone, letter, half }, dy, left) => {
    const words = label(o).replace(phone ? /<tspan[^]*?<\/tspan>/ : /<[^>]+>/g, ''), from = across(o) * width + (left ? -1 : 1) * (Math.abs(dy) > 9 ? 17 : 11), to = from + (left ? -1 : 1) * words.length * letter;
    return [Math.min(from, to), Math.max(from, to), down(o) + dy - half, down(o) + dy + half];
  };
  const tries = Array.from({ length: 80 }, (_, i) => i).flatMap((far) => [[far, false], [-far, false], [far, true], [-far, true]]);
  for (const o of dots.filter(({ id }) => id !== 'vivut').sort((a, b) => down(a) - down(b))) {
    const free = ([dy, left]) => WIDTHS.every((size, i) => {
      const [a, b, top, bottom] = box(o, size, dy, left), others = taken[i].filter(({ of }) => of !== o).map(({ box }) => box);
      // The line to a name that stands higher or lower must not run through anything either.
      const line = Math.abs(dy) > 9 ? [0.3, 0.5, 0.7, 0.9].map((far) => [across(o) * size.width + (left ? -14 : 14) * far, down(o) + dy * far]) : [];
      return a >= -2 && b <= size.width + 2 && others.every(([c, d, high, low]) => (b <= c || a >= d || bottom <= high || top >= low) && line.every(([p, q]) => p < c || p > d || q < high || q > low));
    });
    const [dy, left] = tries.find(free) ?? [0, across(o) > 0.7];
    Object.assign(o, { dy, left });
    WIDTHS.forEach((size, i) => taken[i].push({ box: box(o, size, dy, left) }));
  }
}

/** Speed and clarity in one picture: up is clearer, right is faster. */
export function map(data, lang) {
  const t = WORDS[lang], all = data.systems.filter((o) => o.misheard).map((o) => ({ ...o, wrong: o.misheard.whisper.noise[0] }));
  const wide = Math.max(...all.map((o) => o.times_real_time)) * 1.08, deep = Math.ceil(Math.max(...all.map((o) => o.wrong)) / 10) * 10;
  const TOP = 48, HIGH = 360;
  const x = (value) => `${((value / wide) * 100).toFixed(2)}%`, y = (wrong) => Math.round(TOP + (wrong / deep) * HIGH);
  // Shorten only the plotted labels on phones. Keep the complete name in the title and table.
  const label = (o) => name(o).replace('-TTS', '').replace(/-vi(?= \d)| Turbo(?= int8)/, '<tspan class="detail">$&</tspan>');
  place(all, (o) => o.times_real_time / wide, (o) => y(o.wrong), label, Array.from({ length: Math.floor(deep / 20) + 1 }, (_, i) => y(20 * i)));
  const point = (o) => {
    const { dy = 0, left } = o, side = left ? -1 : 1;
    const words = o.id === 'vivut' ? '<text class="name" x="8" y="-18" text-anchor="end">ViVút</text>'
      : `${Math.abs(dy) > 9 ? `<line x2="${side * 14}" y2="${dy}"/>` : ''}<text x="${side * (Math.abs(dy) > 9 ? 17 : 11)}" y="${dy + 4}"${left ? ' text-anchor="end"' : ''}>${label(o)}</text>`;
    // An SVG of its own at the place of the dot: inside of it everything is in pixels.
    return `<svg x="${x(o.times_real_time)}" y="${y(o.wrong)}"${o.ours ? ' class="ours"' : ''}><g>${words}<circle r="${o.ours ? 7 : 5}"><title>${name(o)}: ${times(o.times_real_time, lang)}, ${t.misheard} ${say(o.wrong, lang, 1)}%</title></circle></g></svg>`;
  };
  const lines = []; for (let at = 0; at <= deep; at += 20) lines.push(`<line class="grid" x2="100%" y1="${y(at)}" y2="${y(at)}"/><text class="tick" x="100%" y="${y(at) - 5}" text-anchor="end">${at}%</text>`);
  const steps = [1]; for (let at = 50; at <= wide; at += wide > 250 ? 100 : 50) steps.push(at);
  const own = main(data), wrong = own.misheard.whisper.noise, others = all.filter((o) => !o.ours);
  const v = (o) => ({ times: times(o.times_real_time, lang), wrong: `${say(o.wrong, lang, 1)}%` }), mine = v({ ...own, wrong: wrong[0] });
  const sentences = [];
  const equal = others.find((o) => o.times_real_time > own.times_real_time * 0.85 && o.files_mb < own.files_mb && o.wrong > wrong[2]), faster = equal?.times_real_time > own.times_real_time * 1.05;
  if (equal) sentences.push({
    vi: `${whole(equal)} nhỏ hơn và ${faster ? 'nhanh hơn' : 'có tốc độ gần'} ViVút (${v(equal).times} so với ${mine.times}). Khi có tiếng ồn, tỷ lệ nhận sai là ${v(equal).wrong} với ${whole(equal)} và ${mine.wrong} với ViVút.`,
    en: `${whole(equal)} is smaller and ${faster ? 'faster than' : 'runs at a similar speed to'} ViVút (${v(equal).times} vs ${mine.times}). In noise, its error rate is ${v(equal).wrong} compared with ${mine.wrong} for ViVút.`,
  }[lang]);
  const near = others.filter((o) => o.misheard.whisper.noise[1] <= wrong[2] && o.misheard.whisper.noise[2] >= wrong[1] && o.times_real_time < own.times_real_time * 0.85).sort((a, b) => b.times_real_time - a.times_real_time)[0];
  if (near) sentences.push({
    vi: `${whole(near)} đạt ${v(near).times} với tỷ lệ nhận sai ${v(near).wrong}. Khoảng tin cậy của hệ thống này và của ViVút trùng nhau một phần.`,
    en: `${whole(near)} runs at ${v(near).times} with a ${v(near).wrong} error rate. Its confidence interval overlaps with ViVút’s.`,
  }[lang]);
  const title = { vi: 'Tốc độ và độ rõ khi có tiếng ồn', en: 'Speed and clarity in noise' }[lang];
  const read = { vi: 'Mỗi chấm là một hệ thống. Càng sang phải, tốc độ càng cao. Càng lên trên, tỷ lệ nhận sai càng thấp.', en: 'Each dot is one system. Further right means faster. Higher means a lower error rate.' }[lang];
  const axis = { vi: ['Tỷ lệ nhận sai khi có tiếng ồn', 'Tốc độ so với thời gian thực'], en: ['Error rate in noise', 'Speed relative to real time'] }[lang];
  return `<div class="both"><div>
<h3>${title}</h3>
<p>${read}</p>
${sentences.map((p) => `<p>${p}</p>`).join('\n')}
</div>
<svg class="map" height="${TOP + HIGH + 48}" role="img" aria-label="${title}. ${read}">
${lines.join('')}
<text class="tick" x="100%" y="14" text-anchor="end">${axis[0]}</text>
${steps.map((at) => `<text class="tick" x="${x(at)}" y="${TOP + HIGH + 20}"${at === 1 ? '' : ' text-anchor="middle"'}>×${at}</text>`).join('')}<text class="tick" y="${TOP + HIGH + 42}">${axis[1]}</text>
${[...others, all.find((o) => o.id === 'vivut')].map(point).join('\n')}
</svg></div>`;
}

/** The two files of data say it differently: { misheard: { whisper } } and { whisper }. */
const heard = (o, machine) => (o.misheard ?? o)[machine];

/** How many syllables were misheard, for each system, the clearest first. `machine`: whisper or pho. */
export function clarity({ systems }, lang, { machine = 'whisper', labelledby } = {}) {
  const t = WORDS[lang], all = systems.filter((o) => heard(o, machine)).sort((a, b) => heard(a, machine).noise[0] - heard(b, machine).noise[0]);
  const max = Math.max(...all.map((o) => heard(o, machine).noise[2])) * 1.02, x = (value) => `${((value / max) * 100).toFixed(2)}%`;
  const cell = ([value, low, high], key) => `<td role="cell" class="${key}"><i aria-hidden="true">${t[key]}</i><b>${say(value, lang, 1)}%</b><svg aria-hidden="true"><rect width="${x(value)}" height="8" y="50%" rx="2"/><line x1="${x(low)}" x2="${x(high)}" y1="50%" y2="50%"/></svg><small>${say(low, lang, 1)}–${say(high, lang, 1)}</small></td>`;
  const extra = lang === 'vi' ? 'Các hàng được xếp theo tỷ lệ nhận sai khi có tiếng ồn, từ thấp đến cao.' : 'Rows are sorted by error rate in noise, lowest first.';
  const toggle = labelledby ? more(all, 'clarity-table', lang, extra) : '';
  return `<div class="measure">${toggle}<table class="clarity"${labelledby ? ' id="clarity-table"' : ''} role="table"${labelledby ? ` aria-labelledby="${labelledby}"` : ''}>
<thead role="rowgroup"><tr role="row">${['system', 'calm', 'noise'].map((key) => `<th role="columnheader" scope="col">${t[key]}</th>`).join('')}</tr></thead>
<tbody role="rowgroup">${all.map((o) => {
    const more = [o.about?.[lang], o.size && text(local(o.size, lang), lang)].filter(Boolean).join(', ');
    return `<tr role="row"${toggle && !featured.has(o.id) ? ' data-extra' : ''}${o.id === 'vivut' ? ' class="ours"' : ''}><th role="rowheader" scope="row">${name(o)}${more ? ` <small>${more}</small>` : ''}</th>${cell(heard(o, machine).quiet, 'calm')}${cell(heard(o, machine).noise, 'noise')}</tr>`;
  }).join('\n')}</tbody>
</table></div>`;
}
