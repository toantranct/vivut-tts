/**
 * Takes the numbers of benchmarks/speed/systems.py out of the logs of .github/workflows/speed.yml, for the page of the
 * measurements:
 *
 *     gh run view RUN --log > speed.log
 *     node tools/github.mjs speed.log        # and build the site again
 *
 * A machine that is not in the logs keeps the numbers that it has. `--forget` drops them first.
 */
import { readFileSync, writeFileSync } from 'node:fs';
import { machineOrder } from '../src/github.mjs';

const FILE = new URL('../src/data/github.json', import.meta.url), logs = process.argv.slice(2).filter((one) => one !== '--forget');
const known = new Map((process.argv.includes('--forget') ? [] : JSON.parse(readFileSync(FILE, 'utf8'))).map((one) => [one.machine, one]));
for (const log of logs) {
  for (const [, json] of readFileSync(log, 'utf8').matchAll(/SYSTEMS-JSON (\{.*\})/g)) {
    const { missing, system, ...one } = JSON.parse(json);
    if (!one.run || !one.machine || machineOrder(one) < 0) throw new Error(`${log}: these numbers are not from a machine of GitHub`);
    known.set(one.machine, { ...one, missing: missing.map(({ id }) => id) });
    console.log(`${one.machine}: ${one.systems.map((o) => `${o.id} ${o.times_real_time}`).join(', ')}${missing.map((o) => `, NOT ${o.id} (${o.reason})`).join('')}; load ${one.load_before} to ${one.load_after}`);
  }
}
writeFileSync(FILE, `${JSON.stringify([...known.values()].sort((a, b) => machineOrder(a) - machineOrder(b)), null, 1)}\n`);
