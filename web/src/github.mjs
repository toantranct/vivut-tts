/**
 * The comparison of speed, measured by benchmarks/speed/systems.py on the machines of GitHub and put into
 * src/data/github.json by tools/github.mjs. All speeds of the site come from there: one machine is the source of the big
 * table, and {{github:machines}}, {{github:speed}} and {{github:first}} are tables in Markdown of all of them.
 * {{github:rank}} is the sentence that says where ViVút is the fastest and where not.
 */
const SOURCE = 'ubuntu-latest';
const MACHINES = {
  'ubuntu-latest': 'Linux x64', 'ubuntu-24.04-arm': 'Linux ARM', 'windows-latest': 'Windows x64', 'macos-latest': 'macOS ARM', 'macos-15-intel': 'macOS Intel',
};
const WORDS = {
  vi: { machine: 'Máy', processor: 'Bộ xử lý', cores: 'Số nhân', busy: 'CPU bận trước và sau khi đo', and: 'và', others: (names) => `${names} bận chạy tác vụ khác khi đo, nên số liệu ở đó kém chính xác hơn.`, state: (names) => `${names} được đo với bản ViVút trước đó trong ngày, chưa có các tối ưu mới nhất.`, day: 'Ngày đo và nhật ký', system: 'Hệ thống', missing: 'Dấu "–": hệ thống không cài hoặc không chạy được trên máy đó.', later: (names) => `Dấu "–" ở ${names}: chưa đo trên máy đó.`, whole: 'Dấu \\*: hệ thống không hỗ trợ streaming trong câu.' },
  en: { machine: 'Machine', processor: 'Processor', cores: 'Cores', busy: 'CPU load before and after', and: 'and', others: (names) => `Other tasks were running on ${names} during the measurement, so the values there are less accurate.`, state: (names) => `${names} were measured with an earlier build of ViVút, without the latest speed-ups.`, day: 'Date and log', system: 'System', missing: '"–": the system could not be installed or did not run on that machine.', later: (names) => `"–" at ${names}: not measured on that machine yet.`, whole: '\\*: the system cannot stream within a sentence.' },
};

export const machineOrder = (one) => Object.keys(MACHINES).indexOf(one.machine);
const middle = (list) => [...list].sort((a, b) => a - b)[list.length >> 1];
/** "AMD EPYC 7763 64-Core Processor" and "Intel(R) Xeon(R) Platinum 8370C CPU @ 2.80GHz" without what says nothing */
export const processor = (name) => name.replace(/\((?:R|TM|Virtual)\)| CPU\b| Processor\b| \d+-Core\b| @.*/g, '').replace(/ +/g, ' ').trim()
  .replace(/\b(INTEL|XEON|PLATINUM|GOLD)\b/g, (word) => word[0] + word.slice(1).toLowerCase());

/** Gives `benchmark` (src/data/benchmark.json) the speeds of its systems and tells how they were measured. */
export function measured(benchmark, runs) {
  const { systems, cpu, threads, sentences, date, run } = runs.find(({ machine }) => machine === SOURCE);
  for (const one of benchmark.systems) {
    const found = systems.find(({ id }) => id === one.id);
    if (!found) throw new Error(`src/data/github.json: ${SOURCE} has no numbers of ${one.id}`);
    for (const key of ['rtf', 'times_real_time', 'first_sound_ms', 'memory_mb', 'runtime']) one[key] = found[key];
  }
  Object.assign(benchmark, { cpu: processor(cpu), threads, sentences, date, run });
}
const table = (head, rows, right) => [head, head.map((_, i) => (i && right ? '---:' : '---')), ...rows].map((cells) => `| ${cells.join(' | ')} |`).join('\n');

/** "ViVút nhanh nhất trên Windows x64, nhanh thứ hai trên Linux x64": the faster of our two packages against the other systems, as the numbers say it. */
function rank(runs, lang, name) {
  const places = new Map(), list = new Intl.ListFormat(lang === 'vi' ? 'vi' : 'en-GB');
  for (const one of runs) {
    const [ours, others] = [true, false].map((mine) => one.systems.filter(({ id }) => id.startsWith('vivut') === mine).map((o) => o.times_real_time)), place = 1 + others.filter((x) => x > Math.max(...ours)).length;
    places.set(place, [...(places.get(place) ?? []), name(one)]);
  }
  const say = { vi: ['nhanh nhất', 'nhanh thứ hai', 'nhanh thứ ba'], en: ['the fastest', 'the second fastest', 'the third fastest'] }[lang];
  const parts = [...places].sort(([a], [b]) => a - b).map(([place, machines]) => {
    if (!say[place - 1]) throw new Error(`ViVút is number ${place} on ${machines}: src/github.mjs has no words for that`);
    return `${say[place - 1]} ${lang === 'vi' ? 'trên' : 'on'} ${list.format(machines)}`;
  });
  return lang === 'vi' ? `ViVút ${parts.join(', ')}.` : `ViVút is ${parts.join(', and ')}.`;
}

/** `runs` is src/data/github.json, `what` one of "machines", "speed", "first" and "rank". */
export function github(runs, what, lang) {
  const t = WORDS[lang], name = ({ machine }) => MACHINES[machine] ?? machine;
  if (what === 'machines') {
    const day = (date) => new Date(`${date}T12:00`).toLocaleDateString(lang === 'vi' ? 'vi' : 'en-GB', lang === 'vi' ? {} : { day: 'numeric', month: 'long', year: 'numeric' });
    const share = (x) => `${Math.round(100 * x)}%`;
    const list = new Intl.ListFormat(lang === 'vi' ? 'vi' : 'en-GB'), said = (wanted, words) => ((names) => (names.length ? `\n\n${words(list.format(names))}` : ''))(runs.filter(wanted).map(name));
    const source = runs.find(({ machine }) => machine === SOURCE); // it is always measured first when ViVút has changed
    return table([t.machine, t.processor, t.cores, t.busy, t.day], runs.map((one) => [name(one), processor(one.cpu), one.cores, `${share(one.load_before)} ${t.and} ${share(one.load_after)}`, `[${day(one.date)}](${one.run})`]))
      + said((one) => Math.max(one.load_before, one.load_after) > 0.3, t.others) + said(({ commit }) => commit !== source?.commit, t.state);
  }
  if (what === 'rank') return rank(runs, lang, name);
  const key = what === 'speed' ? 'times_real_time' : 'first_sound_ms', all = new Map();
  if (what !== 'speed' && what !== 'first') throw new Error(`{{github:${what}}} is not known`);
  for (const { systems } of runs) for (const one of systems) all.set(one.id, [...(all.get(one.id) ?? []), one]);
  const number = (x) => x.toLocaleString(lang, { maximumFractionDigits: x < 10 ? 1 : 0 }), better = what === 'speed' ? -1 : 1;
  const list = [...all].sort((a, b) => better * (middle(a[1].map((o) => o[key])) - middle(b[1].map((o) => o[key]))));
  // The model of MMS has no version, that is the one of the package that runs it.
  const rows = list.map(([id, [one]]) => [`${one.name} (${id === 'mms' ? 'transformers ' : ''}${one.version})${what === 'first' && !one.streams ? '\u00a0\\*' : ''}`, ...runs.map(({ systems }) => {
    const found = systems.find((o) => o.id === id);
    return found ? number(found[key]) : '–';
  })]);
  // "–" says that a system failed on a machine, or that nobody has tried it there: only the log knows, in `missing`.
  const failed = runs.some(({ missing = [] }) => missing.length), later = list.filter(([id]) => runs.some(({ systems, missing = [] }) => !missing.includes(id) && !systems.some((o) => o.id === id))).map(([, [one]]) => one.name);
  const gaps = [failed && t.missing, later.length && t.later(new Intl.ListFormat(lang === 'vi' ? 'vi' : 'en-GB').format(later))].filter(Boolean).join(' ');
  const note = what === 'speed' ? gaps : list.some(([, [one]]) => !one.streams) && t.whole;
  return table([t.system, ...runs.map(name)], rows, true) + (note ? `\n\n${note}` : '');
}
