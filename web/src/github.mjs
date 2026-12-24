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
  vi: { machine: 'Máy', processor: 'Bộ xử lý', cores: 'Số nhân', busy: 'CPU bận trước và sau khi đo', and: 'và', others: (names) => `${names} bận chạy tác vụ khác khi đo, nên số liệu ở đó kém chính xác hơn.`, day: 'Ngày đo và nhật ký', system: 'Hệ thống', missing: 'Dấu "–": hệ thống không cài hoặc không chạy được trên máy đó.', whole: 'Dấu \\*: hệ thống không hỗ trợ streaming trong câu.' },
  en: { machine: 'Machine', processor: 'Processor', cores: 'Cores', busy: 'CPU load before and after', and: 'and', others: (names) => `Other tasks were running on ${names} during the measurement, so the values there are less accurate.`, day: 'Date and log', system: 'System', missing: '"–": the system could not be installed or did not run on that machine.', whole: '\\*: the system cannot stream within a sentence.' },
};

export const machineOrder = (one) => Object.keys(MACHINES).indexOf(one.machine);
const middle = (list) => [...list].sort((a, b) => a - b)[list.length >> 1];
/** "AMD EPYC 7763 64-Core Processor" and "Intel(R) Xeon(R) Platinum 8370C CPU @ 2.80GHz" without what says nothing */
const processor = (name) => name.replace(/\((?:R|TM|Virtual)\)| CPU\b| Processor\b| \d+-Core\b| @.*/g, '').replace(/ +/g, ' ').trim()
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

/** "nhanh nhất trên Windows x64 và macOS Intel, nhanh thứ hai trên Linux x64": as the numbers say it. */
function rank(runs, lang, name) {
  const places = new Map(), list = new Intl.ListFormat(lang === 'vi' ? 'vi' : 'en-GB');
  for (const one of runs) {
    const own = one.systems.find(({ id }) => id === 'vivut').times_real_time, place = 1 + one.systems.filter(({ times_real_time: x }) => x > own).length;
    places.set(place, [...(places.get(place) ?? []), name(one)]);
  }
  const say = { vi: ['nhanh nhất', 'nhanh thứ hai', 'nhanh thứ ba'], en: ['the fastest', 'the second fastest', 'the third fastest'] }[lang];
  const parts = [...places].sort(([a], [b]) => a - b).map(([place, machines]) => {
    if (!say[place - 1]) throw new Error(`ViVút is number ${place} on ${machines}: src/github.mjs has no words for that`);
    return `${say[place - 1]} ${lang === 'vi' ? 'trên' : 'on'} ${list.format(machines)}`;
  });
  return lang === 'vi' ? `Gói Python của ViVút ${parts.join(', ')}.` : `The Python package of ViVút is ${parts.join(', and ')}.`;
}

/** `runs` is src/data/github.json, `what` one of "machines", "speed", "first" and "rank". */
export function github(runs, what, lang) {
  const t = WORDS[lang], name = ({ machine }) => MACHINES[machine] ?? machine;
  if (what === 'machines') {
    const day = (date) => new Date(`${date}T12:00`).toLocaleDateString(lang === 'vi' ? 'vi' : 'en-GB', lang === 'vi' ? {} : { day: 'numeric', month: 'long', year: 'numeric' });
    const share = (x) => `${Math.round(100 * x)}%`;
    const busy = runs.filter((one) => Math.max(one.load_before, one.load_after) > 0.3).map(name);
    return table([t.machine, t.processor, t.cores, t.busy, t.day], runs.map((one) => [name(one), processor(one.cpu), one.cores, `${share(one.load_before)} ${t.and} ${share(one.load_after)}`, `[${day(one.date)}](${one.run})`])) + (busy.length ? `\n\n${t.others(new Intl.ListFormat(lang === 'vi' ? 'vi' : 'en-GB').format(busy))}` : '');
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
  const note = what === 'speed' ? rows.some((cells) => cells.includes('–')) && t.missing : list.some(([, [one]]) => !one.streams) && t.whole;
  return table([t.system, ...runs.map(name)], rows, true) + (note ? `\n\n${note}` : '');
}
