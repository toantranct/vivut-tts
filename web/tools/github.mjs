/**
 * Takes the speeds out of the logs of GitHub's machines and puts them where the site reads them:
 *     .github/workflows/speed.yml      all systems (benchmarks/speed/systems.py)   -> src/data/github.json
 *     .github/workflows/browsers.yml   real browsers (js/test/real.test.js)        -> src/data/browsers.json
 *
 *     gh run view RUN --log > run.log
 *     node tools/github.mjs run.log ...        # and build the site again
 *
 * A machine or browser that is not in the logs keeps the numbers that it has. `--forget` drops them first. Logs of browsers
 * from before 24 December 2026, 14:28, do not tell the run and the processor: `--run=ADDRESS` gives the run, the processor stays unknown.
 */
import { readFileSync, writeFileSync } from 'node:fs';
import { machineOrder } from '../src/github.mjs';

const forget = process.argv.includes('--forget'), logs = process.argv.slice(2).filter((one) => !one.startsWith('--')), run = process.argv.find((one) => one.startsWith('--run='))?.slice(6);
/** A list in src/data whose entries are found by the field `key`. */
function list(name, key) {
  const file = new URL(`../src/data/${name}.json`, import.meta.url), known = new Map((forget ? [] : JSON.parse(readFileSync(file, 'utf8'))).map((one) => [one[key], one]));
  return { set: (one) => known.set(one[key], one), save: (order) => writeFileSync(file, `${JSON.stringify([...known.values()].sort((a, b) => order(a) - order(b)), null, 1)}\n`) };
}
const machines = list('github', 'machine'), browsers = list('browsers', 'browser'), BROWSERS = ['chrome', 'firefox', 'safari'];
for (const log of logs) {
  const text = readFileSync(log, 'utf8'), found = [...text.matchAll(/SYSTEMS-JSON (\{.*\})/g)];
  for (const [, json] of found) {
    const { missing, system, ...one } = JSON.parse(json);
    if (!one.run || !one.machine || machineOrder(one) < 0) throw new Error(`${log}: these numbers are not from a machine of GitHub`);
    machines.set({ ...one, missing: missing.map(({ id }) => id) });
    console.log(`${one.machine}: ${one.systems.map((o) => `${o.id} ${o.times_real_time}`).join(', ')}${missing.map((o) => `, NOT ${o.id} (${o.reason})`).join('')}; load ${one.load_before} to ${one.load_after}`);
  }
  const speed = /ℹ speed: (\{.*\})/.exec(text)?.[1], [, name, version, platform] = /ℹ (chrome|firefox|safari) ([\d.]+), (\S+)/i.exec(text) ?? [], machine = /BROWSER-MACHINE (\{.*\})/.exec(text)?.[1];
  if (speed && name) {
    if (!machine && !run) throw new Error(`${log}: does not tell its run, give it with --run=ADDRESS`);
    const where = machine ? JSON.parse(machine) : { cpu: null, date: /\b\d{4}-\d\d-\d\d(?=T\d\d:)/.exec(text)[0], run };
    const one = { browser: name.toLowerCase(), version, platform, ...where, ...JSON.parse(speed), click: JSON.parse(/ℹ say: (\{.*\})/.exec(text)[1]).sound }; // milliseconds from a click to the sound
    browsers.set(one);
    console.log(`${name} ${version} on ${one.cpu ?? 'an unknown processor'}: ${(1000 / one.work).toFixed(0)} times real time, first sound ${one.first.toFixed(1)} ms`);
  } else if (!found.length) throw new Error(`${log}: no numbers in it`);
}
machines.save(machineOrder);
browsers.save(({ browser }) => BROWSERS.indexOf(browser));
