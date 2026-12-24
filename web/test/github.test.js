import assert from 'node:assert/strict';
import { test } from 'node:test';
import { browsers } from '../src/charts.mjs';
import { github, measured } from '../src/github.mjs';

const system = (id, times, streams = true) => ({ id, name: id, version: '1.0', runtime: 'NumPy 2', streams, rtf: 1 / times, times_real_time: times, first_sound_ms: 100 / times, memory_mb: 100 });
const machine = (name, cpu, systems) => ({ machine: name, cpu, cores: 2, load_before: 0.005, load_after: 0.94, threads: 1, sentences: 12, date: '2026-12-24', run: `https://github.com/run/${name}`, systems });
const RUNS = [machine('ubuntu-latest', 'INTEL(R) XEON(R) PLATINUM 8573C', [system('a', 164), system('b', 14.3, false)]), machine('macos-latest', 'Apple M1 (Virtual)', [system('a', 210)])];
RUNS[1].missing = ['b'];

test('the big table has the speeds of the Linux machine', () => {
  const benchmark = { systems: [{ id: 'b', files_mb: 3 }, { id: 'a' }] };
  measured(benchmark, RUNS);
  assert.deepEqual(benchmark.systems[0], { id: 'b', files_mb: 3, runtime: 'NumPy 2', rtf: 1 / 14.3, times_real_time: 14.3, first_sound_ms: 100 / 14.3, memory_mb: 100 });
  assert.equal(benchmark.cpu, 'Intel Xeon Platinum 8573C');
  assert.equal(benchmark.run, 'https://github.com/run/ubuntu-latest');
});

test('a system without numbers stops the build', () => {
  assert.throws(() => measured({ systems: [{ id: 'c' }] }, RUNS), /ubuntu-latest has no numbers of c/);
});

test('the tables of all machines name what is missing', () => {
  const lines = github(RUNS, 'speed', 'vi').split('\n');
  assert.equal(lines[2], '| a (1.0) | 164 | 210 |');
  assert.equal(lines[3], '| b (1.0) | 14 | – |');
  assert.match(lines.at(-1), /không cài hoặc không chạy được trên máy đó\.$/);
  assert.equal(github([RUNS[0], { ...RUNS[1], missing: [] }], 'speed', 'vi').split('\n').at(-1), 'Dấu "–" ở b: chưa đo trên máy đó.');
  assert.match(github(RUNS, 'first', 'en'), /\| b \(1\.0\)\u00a0\\\* \| 7 \| – \|/);
  assert.match(github(RUNS, 'machines', 'vi'), /\| macOS ARM \| Apple M1 \| 2 \| 1% và 94% \| \[24\/12\/2026\]\(https:\/\/github\.com\/run\/macos-latest\) \|\n\nLinux x64 và macOS ARM bận/);
});

test('the sentence about the place of ViVút says what the numbers say', () => {
  const runs = [machine('ubuntu-latest', 'x', [system('vivut', 200), system('a', 214)]), machine('windows-latest', 'x', [system('vivut', 142), system('vivut-js', 157), system('a', 115)]), machine('macos-15-intel', 'x', [system('vivut', 84), system('a', 48)])];
  assert.equal(github(runs, 'rank', 'vi'), 'ViVút nhanh nhất trên Windows x64 và macOS Intel, nhanh thứ hai trên Linux x64.');
  assert.equal(github(runs, 'rank', 'en'), 'ViVút is the fastest on Windows x64 and macOS Intel, and the second fastest on Linux x64.');
});

test('the speed in browsers, and no empty place without one', () => {
  assert.equal(browsers([], 'vi'), '');
  const html = browsers([{ browser: 'firefox', version: '162.0', cpu: 'AMD EPYC 7763 64-Core Processor', date: '2026-12-24', run: 'https://github.com/run/1', work: 5.03, first: 2 }], 'vi');
  assert.match(html, /<dt>Firefox 162<\/dt><dd><b>×199<\/b> <small>AMD EPYC 7763<\/small>/);
  assert.match(html, /<a href="https:\/\/github\.com\/run\/1">Nhật ký đo ngày 24\/12\/2026<\/a>/);
});
