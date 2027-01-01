/**
 * The pages of the documentation as Markdown, for assistants and other programs that read instead of people: numbered
 * like the pages, with the examples and tables put in, and with whole addresses.
 */
import { textsRows } from './texts.mjs';

const READS = /\{\{reads:\n([^]*?)\n\}\}/g;
const cell = (text) => text.replaceAll('|', '\\|');
const table = (head, rows) => [head, head.map(() => '---'), ...rows].map((cells) => `| ${cells.map((one) => cell(String(one))).join(' | ')} |`).join('\n');
export const fence = (code, language = '') => `\`\`\`${language}\n${code}\n\`\`\``;

const WORDS = {
  vi: { program: 'Chương trình', right: 'Câu đúng', share: 'Tỷ lệ (khoảng tin cậy 95%)', from: 'Nguồn', all: 'Mọi trang ở dạng Markdown', written: 'Viết', read: 'Đọc', system: 'Hệ thống', speed: 'Tốc độ so với thời gian thực (lần)', first: 'Độ trễ (ms)', memory: 'Bộ nhớ (MB)', files: 'Tệp model (MB)',
    runtime: 'Môi trường chạy', licence: 'Giấy phép', quiet: 'Yên tĩnh: % âm tiết nghe sai (khoảng tin cậy 95%)', noise: 'Tiếng ồn to bằng giọng đọc: % âm tiết nghe sai (khoảng tin cậy 95%)', measured: 'Đo trên' },
  en: { program: 'Program', right: 'Correct sentences', share: 'Share (95% confidence interval)', from: 'Source', all: 'All pages as Markdown', written: 'Written', read: 'Read', system: 'System', speed: 'Speed relative to real time (times)', first: 'First audio (ms)', memory: 'Memory (MB)', files: 'Model files (MB)',
    runtime: 'Runtime', licence: 'Licence', quiet: 'Quiet: % of syllables misheard (95% confidence interval)', noise: 'Noise as loud as the voice: % of syllables misheard (95% confidence interval)', measured: 'Measured on' },
};

/** The comparison of speed. */
export function speedTable(data, lang) {
  const t = WORDS[lang], n = (x) => x.toLocaleString(lang, { maximumFractionDigits: 3 }), rows = [...data.systems].sort((a, b) => b.times_real_time - a.times_real_time);
  return `${t.measured} ${data.cpu}, ${data.date}: ${data.run}\n\n${table([t.system, t.speed, 'RTF', t.first, t.memory, t.files, t.runtime, t.licence],
    rows.map((o) => [o.name, n(o.times_real_time), n(o.rtf), n(o.first_sound_ms), n(o.memory_mb), n(Number(o.files_mb.toFixed(1))), o.runtime, o.licence[lang] ?? o.licence]))}`;
}

/** How many syllables a recognizer misheard, for each system. */
export function clarityTable({ systems }, machine, lang) {
  const t = WORDS[lang], heard = (o) => (o.misheard ?? o)[machine], n = (x) => x.toLocaleString(lang, { minimumFractionDigits: 1, maximumFractionDigits: 1 }), value = ([middle, low, high]) => `${n(middle)} (${n(low)}–${n(high)})`;
  return table([t.system, t.quiet, t.noise], systems.filter(heard).sort((a, b) => heard(a).noise[0] - heard(b).noise[0]).map((o) => [o.name, value(heard(o).quiet), value(heard(o).noise)]));
}

/** `page` is one of docs(); `example(name)`, `speed()`, `chart(machine)` and `prompt(name)` give Markdown in its language. */
export function markdownOf(page, { url, example, speed, chart, prompt }) {
  const t = WORDS[page.lang], home = url + (page.lang === 'en' ? '/en' : ''), kept = [];
  const keep = (text) => `\u0000${kept.push(text) - 1}\u0000`;
  let section = 0;
  const text = page.source.trim()
    // What is no text of a person stays as it is.
    .replace(/^```[^]*?^```$/gm, keep)
    .replace(READS, (_, lines) => keep(table([t.written, t.read], lines.split('\n').map((line) => [line, page.readings.get(line)]))))
    .replace(/\{\{example:([\w.-]+)\}\}/g, (_, name) => keep(example(name)))
    .replace(/\{\{tabs:([^}]+)\}\}/g, (_, list) => keep(list.split('|').map((one) => one.split('=')).map(([title, name]) => `**${title}**\n\n${example(name)}`).join('\n\n')))
    .replace(/\{\{prompt:([\w-]+)\}\}/g, (_, name) => keep(fence(prompt(name), 'text')))
    .replace('{{speed}}', () => keep(speed()))
    .replace('{{texts}}', () => keep(table([t.program, t.right, t.share], textsRows(page.texts, page.lang))))
    .replace(/\{\{chart:(\w+)\}\}/g, (_, machine) => keep(chart(machine)))
    .replace(/\{\{device\}\}\n*|^\{\{\/?tabs\}\}(\n|$)/gm, '')
    // Numbers, as on the page
    .replace(/^# (.+)$/m, `# ${page.n}. $1\n\n> ${t.from}: ${home}${page.path} · ${t.all}: ${url}/llms.txt`)
    .replace(/^## (.+?) *\{#[\w-]+\}$/gm, (_, title) => `## ${page.n}.${++section} ${title}`)
    .replace(/^(###+ .+?) *\{#[\w-]+\}$/gm, '$1')
    // A sentence to listen to, and links
    .replace(/\[((?:[^[\]]|\[[^\]]*\])*)\]\(say:[^)]*\)/g, '"$1"')
    .replace(/\]\(\/(docs\/|#)/g, `](${home}/$1`)
    .replace(/\]\(#/g, `](${home}${page.path}#`);
  return `${text.replace(/\u0000(\d+)\u0000/g, (_, n) => kept[n])}\n`;
}
