/**
 * The documentation: src/docs/<name>.<language>.md -> pages.
 *
 * Markdown, and besides:
 *     ## Heading {#anchor}                         the same anchor in both languages
 *     [Xin chào!](say:kim-thanh,vui)               a sentence that can be heard, with voice and mood if wanted
 *     [See you!](say:gia-huy,,pro)                 the same with ViVút Pro: say beside it that the first press fetches the model
 *     {{example:stream.py}}                        a file of src/examples
 *     {{tabs:Python=stream.py|JavaScript=stream.js}}
 *     {{tabs}} ... {{/tabs}}                       the same with Markdown in them: every line "#### Codex" begins a tab
 *     {{reads: ... }}                              a sentence in each line -> a table of how the package reads them
 *     {{chart:whisper}} {{speed}} {{texts}}        the tables of measurements
 *     {{github:speed}}                             those of the machines of GitHub: "machines", "speed", "first" or "rank", see github.mjs
 *     {{device}}                                   measures the device of the reader, see src/js/device.js
 *     {{n.python.work}} {{n.pro.work.light:1}}     a number of src/data/numbers.json, the second one always with one digit behind the point
 *     {{date}} {{pro_date}}                        days of the measurements in it
 *     {{web_mb}} {{pro_mb}} {{repository}}         what a browser downloads, and what ViVút Pro adds to that
 *     {{prompt:python}}                            a prompt of src/prompts, to be copied
 *     {{equal:any:quiet}}                          the systems whose clarity cannot be told apart from ours: by "whisper", "pho" or "any" of the two, in "quiet" or "noise"
 *     {{if docker}} ... {{end}}                    only when site.config.mjs says so
 *
 * The pages are numbered chapters, and "6.2" is the second ## heading of the sixth: no number is ever written by hand.
 */
import { Marked } from 'marked';
import { escape } from './highlight.mjs';
import { github } from './github.mjs';
import { counted, textsTable } from './texts.mjs';

/** The menu. A name is part of the address; the first one is /docs/ itself. */
export const GROUPS = [
  { vi: 'Bắt đầu', en: 'Get started', names: ['start', 'ai'] },
  { vi: 'Hướng dẫn', en: 'Guides', names: ['voices', 'pro', 'text', 'streaming'] },
  { vi: 'Máy chủ', en: 'Server', names: ['rest', 'openai', 'server'] },
  { vi: 'Tra cứu', en: 'Reference', names: ['reference', 'devices', 'measurements', 'faq', 'licence'] },
];
export const ORDER = GROUPS.flatMap(({ names }) => names);
export const addressOf = (name) => (name === 'start' ? '/docs/' : `/docs/${name}/`);

/**
 * A table whose rows become blocks on a phone. That takes their meaning from the elements, so it is said with roles.
 * With three columns or more, a cell like "có" needs the heading of its column there; a last column of whole sentences does not, unless
 * the table compares its columns, which has no heading for the first one.
 * Columns that Markdown aligns to the right are numbers.
 */
function stacked(head, rows, { name = '', attribute = '', align = [] } = {}) {
  const last = head.length - 1, sentences = head[0] && rows.some((cells) => plain(cells[last]).length > 24);
  const label = (i) => (last > 1 && i > 0 && !(i === last && sentences) ? ` data-head="${escape(plain(head[i])).replaceAll('"', '&quot;')}"` : '');
  const number = (i) => (align[i] === 'right' ? ' class="number"' : '');
  return `<table class="stacked ${name}" role="table"><thead role="rowgroup"><tr role="row">${head.map((cell, i) => `<th role="columnheader" scope="col"${number(i)}>${cell}</th>`).join('')}</tr></thead>
<tbody role="rowgroup">${rows.map((cells) => `<tr role="row">${cells.map((cell, i) => `<td role="cell"${number(i)}${label(i)}${attribute}>${cell}</td>`).join('')}</tr>`).join('\n')}</tbody></table>\n`;
}

const plain = (html) => html.replace(/<[^>]*>/g, '');
/** A number that is copied along with the words behind it. */
const numbered = (n, words) => `<span class="n">${n}</span> ${words}`;

function reader({ lang, block, sections, chapter }) {
  const markdown = new Marked({ gfm: true });
  markdown.use({
    renderer: {
      heading({ tokens, depth, text }) {
        const [, id] = /\{#([\w-]+)\}\s*$/.exec(text) ?? [];
        const inner = this.parser.parseInline(tokens).replace(/\s*\{#[\w-]+\}\s*$/, '');
        if (depth === 2) {
          if (!id) throw new Error(`The heading "${text}" needs an anchor: ## ${text} {#anchor}`);
          sections.push({ id, n: `${chapter}.${sections.length + 1}`, title: plain(inner) });
        }
        const words = depth === 1 ? numbered(`${chapter}.`, inner) : depth === 2 ? numbered(sections.at(-1).n, inner) : inner;
        return id ? `<h${depth} id="${id}">${words} <a class="anchor" href="#${id}" aria-hidden="true" tabindex="-1">#</a></h${depth}>\n` : `<h${depth}>${words}</h${depth}>\n`;
      },
      code: ({ text, lang: language }) => block(text, language),
      table(token) {
        return stacked(token.header.map((cell) => this.parser.parseInline(cell.tokens)), token.rows.map((cells) => cells.map((cell) => this.parser.parseInline(cell.tokens))), { align: token.align });
      },
      link({ href, tokens }) {
        const inner = this.parser.parseInline(tokens);
        if (href.startsWith('say:')) {
          const [voice, mood, edition] = href.slice(4).split(',');
          return `<button type="button" class="say" lang="vi"${voice ? ` data-voice="${voice}"` : ''}${mood ? ` data-mood="${mood}"` : ''}${edition ? ` data-edition="${edition}"` : ''}>${inner}</button>`;
        }
        const to = /^\/(docs\/|#)/.test(href) && lang === 'en' ? `/en${href}` : href;
        return `<a href="${escape(to)}">${inner}</a>`;
      },
    },
  });
  return markdown;
}

/** The place for src/js/device.js, with all its words. */
function device(lang) {
  const [say, rows] = {
    vi: [{ simd: 'WebAssembly SIMD', plain: 'JavaScript thuần', fast: 'Đủ nhanh để phát trực tiếp: gấp {times} lần thời gian thực.', enough: 'Vừa đủ để phát trực tiếp: gấp {times} lần thời gian thực. Âm thanh có thể đến chậm khi máy bận.',
      slow: 'Chưa đủ nhanh để phát trực tiếp: gấp {times} lần thời gian thực. ViVút đợi có sẵn vài giây âm thanh rồi mới phát.',
      old: 'Trình duyệt này không chạy được ViVút. Cần dùng phiên bản mới hơn.', failed: 'Không đo được. Kiểm tra kết nối mạng rồi thử lại.' },
    ['Cách tính toán', 'Thời gian tải giọng đọc', 'Thời gian tạo một giây âm thanh', 'Tốc độ so với thời gian thực', 'Thời gian xử lý đến âm thanh đầu tiên', 'Độ trễ của loa', 'Số luồng CPU']],
    en: [{ simd: 'WebAssembly SIMD', plain: 'plain JavaScript', fast: 'Fast enough for live playback: {times} times real time.', enough: 'Just fast enough for live playback: {times} times real time. The audio may be late when the device is busy.',
      slow: 'Not fast enough for live playback: {times} times real time. ViVút waits until a few seconds of audio are ready before it plays.',
      old: 'This browser cannot run ViVút. A newer version is needed.', failed: 'The measurement failed. Check your connection and try again.' },
    ['Computation', 'Time to load the voice', 'Time to create one second of audio', 'Speed relative to real time', 'Processing time until the first audio', 'Latency of the audio device', 'CPU threads']],
  }[lang];
  const [idle, busy, again, copy, done] = lang === 'vi' ? ['Đo máy này', 'Đang đo', 'Đo lại', 'Sao chép kết quả', 'Đã sao chép'] : ['Measure this device', 'Measuring', 'Measure again', 'Copy the result', 'Copied'];
  return `<div id="device" class="device" hidden ${Object.entries(say).map(([key, text]) => `data-${key}="${text}"`).join(' ')}>
<button type="button" data-busy="${busy}" data-again="${again}">${idle}</button>
<p role="status"></p>
<table hidden><tbody>${rows.map((row) => `<tr><th scope="row">${row}</th><td></td></tr>`).join('')}</tbody></table>
<button type="button" data-done="${done}" hidden>${copy}</button>
</div>
<noscript><p>${lang === 'vi' ? 'Phép đo cần JavaScript.' : 'The measurement needs JavaScript.'}</p></noscript>`;
}

const READS = /\{\{reads:\n([^]*?)\n\}\}/g, TABS = /\{\{tabs\}\}\n([^]*?)\n\{\{\/tabs\}\}/g;
const WORDS = {
  vi: { menu: 'Mục lục', next: 'Tiếp theo', back: 'Trước đó', written: 'Viết', read: 'Đọc', copy: 'Sao chép trang cho AI', copied: 'Đã sao chép trang dưới dạng Markdown', view: 'Markdown',
    site: 'Tài liệu giọng đọc tiếng Việt ViVút' },
  en: { menu: 'Contents', next: 'Next', back: 'Previous', written: 'Written', read: 'Read', copy: 'Copy page for AI', copied: 'Copied the page as Markdown', view: 'Markdown',
    site: 'Documentation of the Vietnamese voice ViVút' },
};

/** The front matter and the text of a page. */
function parse(file) {
  const [, head, body] = /^---\n([^]*?)\n---\n([^]*)$/.exec(file.replaceAll('\r\n', '\n'));
  return { ...Object.fromEntries(head.split('\n').map((line) => [line.slice(0, line.indexOf(':')), line.slice(line.indexOf(':') + 1).trim()])), body };
}

/**
 * All pages: { name, n, group, path, lang, title, description, body, ... } with `source`, the Markdown in which only the
 * parts for people are left ({{example:...}} and such), and `readings`, how the package reads the sentences of {{reads}}.
 * `normalize` of the package turns text into words; the page about it is left out if it cannot do numbers yet.
 */
export async function docs({ LANGUAGES, config, exists, read, spoken, block, example, tabs, panels, prompt, chart, speed, runs, normalize }) {
  const complete = (await normalize('12')).startsWith('mười hai'), readings = new Map(), out = [], texts = counted((name) => read('../../benchmarks/text/results', `${name}.json`));
  if (!complete) console.warn('The text part of the package cannot read numbers yet: the page about text is left out.');
  for (const lang of LANGUAGES) {
    const words = WORDS[lang], prefix = lang === 'en' ? '/en' : '';
    const all = ORDER.filter((name) => exists(`docs/${name}.${lang}.md`) && (complete || name !== 'text')).map((name) => {
      const { body, ...meta } = parse(read('docs', `${name}.${lang}.md`));
      const wanted = body.replace(/\{\{if (\w+)\}\}\n([^]*?)\{\{end\}\}\n/g, (_, flag, part) => (config[flag] ? part : ''))
        .replace(/\{\{github:(\w+)\}\}/g, (_, what) => github(runs, what, lang));
      return { name, ...meta, short: meta.short ?? meta.title, n: ORDER.indexOf(name) + 1, group: GROUPS.find(({ names }) => names.includes(name)), source: spoken(wanted, lang), path: addressOf(name) };
    });
    for (const { source } of all) for (const [, lines] of source.matchAll(READS)) for (const line of lines.split('\n')) readings.set(line, await normalize(line));
    for (const [i, one] of all.entries()) {
      const sections = [], kept = [], markdown = reader({ lang, block, sections, chapter: one.n });
      // What is HTML already must not go through Markdown.
      const keep = (html) => `\n<!--${kept.push(html) - 1}-->\n`;
      const source = one.source
        .replace(/\{\{example:([\w.-]+)\}\}/g, (_, name) => keep(example(name, lang)))
        .replace(/\{\{prompt:([\w-]+)\}\}/g, (_, name) => keep(block(prompt(name, lang), 'text')))
        .replace(/\{\{tabs:([^}]+)\}\}/g, (_, list) => keep(tabs(list.split('|').map((x) => x.split('=')), lang)))
        .replace(READS, (_, lines) => keep(stacked([words.written, words.read],
          lines.split('\n').map((line) => [`<button type="button" class="say">${escape(line)}</button>`, escape(readings.get(line))]), { name: 'reads', attribute: ' lang="vi"' })))
        .replace('{{device}}', () => keep(device(lang)))
        .replace('{{speed}}', () => keep(speed(lang)))
        .replace('{{texts}}', () => keep(textsTable(texts, lang)))
        .replace(/\{\{chart:(\w+)\}\}/g, (_, machine) => keep(chart(machine, lang)))
        .replace(TABS, (_, inside) => {
          const [before, ...parts] = inside.split(/^#### +(.+)\n/m);
          if (before.trim() || !parts.length) throw new Error(`${one.name}.${lang}.md: {{tabs}} has to begin with a line "#### Name"`);
          return keep(panels(parts.flatMap((title, at) => (at % 2 ? [] : [[title.trim(), markdown.parse(parts[at + 1])]])), lang));
        });
      let html = markdown.parse(source);
      while (/<!--\d+-->/.test(html)) html = html.replace(/<!--(\d+)-->/g, (_, n) => kept[n]);

      const item = (page) => `<li><a href="${prefix}${page.path}"${page === one ? ' aria-current="page"' : ''}>${numbered(`${page.n}.`, page.short)}</a>${
        page === one && sections.length > 1 ? `\n<ul>${sections.map(({ id, n, title }) => `<li><a href="#${id}">${numbered(n, title)}</a></li>`).join('\n')}</ul>` : ''}</li>`;
      const menu = GROUPS.map((group, g) => `<p id="menu-${g + 1}">${group[lang]}</p>\n<ul aria-labelledby="menu-${g + 1}">${all.filter((page) => page.group === group).map(item).join('\n')}</ul>`).join('\n');
      const near = (page, label) => (page ? `<a href="${prefix}${page.path}"><small>${label}</small> ${numbered(`${page.n}.`, page.short)}</a>` : '<span></span>');
      const file = `${prefix}/docs/${one.name}.md`;
      out.push({
        ...one, lang, kind: 'docs', scripts: ['js/code.js', 'js/say.js', ...(one.name === 'devices' ? ['js/device.js'] : [])],
        title: `${one.title} | ${words.site}`, name: one.name, heading: one.title, file, readings, texts,
        body: `<div class="wrap manual">
<button type="button" class="open-menu" popovertarget="menu">${words.menu}</button>
<nav id="menu" class="menu" aria-label="${words.menu}" popover>${menu}</nav>
<article>
<div class="over-title"><span>${one.group[lang]}</span>
<div class="for-ai"><button type="button" class="ai" data-from="${file}" data-done="${words.copied}">${words.copy}</button> <a href="${file}">${words.view}</a><span role="status"></span></div></div>
${html}
<nav class="around" aria-label="${words.back}, ${words.next}">${near(all[i - 1], words.back)}${near(all[i + 1], words.next)}</nav>
</article>
</div>`,
      });
    }
  }
  return out;
}
