/** ViVút Pro on the command line and for AI assistants: with a small random model, from a server of our own. */
import assert from 'node:assert/strict';
import { spawn } from 'node:child_process';
import { existsSync, readdirSync, readFileSync, rmSync } from 'node:fs';
import { createServer } from 'node:http';
import { join } from 'node:path';
import { after, before, test } from 'node:test';
import { pathToFileURL } from 'node:url';
import { toolsOf } from '../node/tools.js';
import { smallPro } from './helpers.js';
import { Client, loudspeaker, newFolder, run, sleep } from './programs.js';

const files = newFolder(), TEXT = 'Họp lúc 3h, see you there!', asked = [];
const all = () => Object.fromEntries(readdirSync(new URL('fixtures/pro/', import.meta.url)).map((name) => [name, readFileSync(new URL(`fixtures/pro/${name}`, import.meta.url))]));
let server, root, far, program, tts, env, hold = null; // who asks waits for `hold`

before(async () => {
  server = createServer(async (request, response) => {
    const name = request.url.slice(1);
    asked.push(name);
    await hold;
    response.writeHead(far[name] ? 200 : 404).end(far[name]);
  });
  await new Promise((resolve) => server.listen(0, '127.0.0.1', resolve));
  ({ folder: root, far } = smallPro(`http://127.0.0.1:${server.address().port}/`, { command: true }));
  program = join(root, 'bin', 'vivut.js');
  env = { VIVUT_CACHE: join(files, 'cache') };
  const { VIVUT_CACHE: usual } = process.env;
  process.env.VIVUT_CACHE = join(files, 'cache of the test');
  tts = await (await import(pathToFileURL(join(root, 'src', 'index.js')))).ViVut.load({ edition: 'pro' });
  if (usual === undefined) delete process.env.VIVUT_CACHE;
  else process.env.VIVUT_CACHE = usual;
  asked.length = 0;
});
after(async () => {
  server.closeAllConnections();
  await new Promise((resolve) => server.close(resolve));
  rmSync(root, { recursive: true, force: true, maxRetries: 5 });
});
const pro = (args, options) => run(args, { program, ...options, env: { ...env, ...options?.env } });

test('the command: voices, readings, a file, aloud', async () => {
  const { text: voices } = await pro(['voices', '--edition', 'pro']);
  assert.deepEqual(voices.split('\n').slice(0, 2), ['bao-trang   Bảo Trang   female  north', 'tien-dat    Tiến Đạt    male    north']);
  assert.equal((await pro(['normalize', 'see you at 5 pm', '-e', 'pro'])).text, 'see you at five P M\n');
  assert.match((await pro(['normalize', 'see you at 5 pm nhé'])).text, /năm giờ chiều/);
  const out = join(files, 'họp.wav'), how = ['-e', 'pro', '--seed', '3', '--pace', '1', '--liveliness', '-1', '--mood', 'vui', '--strength', '0.5', '-v', 'Gia Huy'];
  const audio = await tts.speak(TEXT, { seed: 3, pace: 1, liveliness: -1, mood: 'vui', strength: 0.5, voice: 'gia-huy' });
  assert.deepEqual(await pro([TEXT, '-o', out, ...how]).then(({ code, err }) => [code, err]), [0, `${out}: ${audio.duration.toFixed(1)} s\n`]);
  assert.ok(readFileSync(out).equals(audio.toWav('bytes')));
  const player = loudspeaker(files, 100), { code, err } = await pro(['-', ...how], { input: TEXT, env: player.env });
  assert.deepEqual([code, err, player.log.map(({ what }) => what)], [0, '', ['begin', 'end']]);
  assert.deepEqual(asked.splice(0), ['model.bin'], 'it is fetched once');
  assert.equal(readdirSync(join(files, 'cache', 'pro-js')).length, 1);
});

test('mistakes are told in a sentence', async () => {
  const cases = [
    [['a', '--seed', '3'], 2, /^vivut: --seed is only for ViVút Pro: add --edition pro\n$/],
    [['a', '--edition', 'big', '-o', join(files, 'x.wav')], 1, /^vivut: Unknown edition "big". Available: light, pro.\n$/],
    [['mcp', '-e', 'big'], 2, /^vivut: unknown edition "big". Available: light, pro\n$/],
    [['a', '-e', 'pro', '--voice', 'adam', '-o', join(files, 'x.wav')], 1, /^vivut: Unknown voice "adam". Available: bao-trang, tien-dat, kim-oanh, gia-huy/],
    [['a', '-e', 'pro', '--seed', '1.5', '-o', join(files, 'x.wav')], 1, /^vivut: seed must be a whole number, 0 or more, not 1.5/],
    [['a', '-e'], 2, /needs a value/],
  ];
  const results = await Promise.all(cases.map(([args]) => pro(args)));
  results.forEach(({ code, err }, i) => {
    assert.equal(code, cases[i][1], err);
    assert.match(err, cases[i][2]);
  });
  const { model } = far, cache = join(files, 'empty');
  far = { ...far, 'model.bin': undefined };
  const { code, err } = await pro(['a', '-e', 'pro', '-o', join(files, 'x.wav')], { env: { VIVUT_CACHE: cache } });
  assert.deepEqual([code, err.trim().split('\n').length, existsSync(cache), model], [1, 1, false, undefined]);
  assert.match(err, /model.bin could not be loaded: 404/);
  assert.ok(!existsSync(join(files, 'x.wav')));
  // An assistant is told so in its answer.
  const client = new Client({ version: null, args: [program, 'mcp', '--edition', 'pro'], env: { VIVUT_CACHE: cache } });
  const { result } = await client.request('tools/call', { name: 'speak', arguments: { text: TEXT } });
  assert.ok(result.isError);
  assert.match(result.content[0].text, /model.bin could not be loaded: 404/);
  await client.close();
});

test('while the model is on its way: silence when it is wanted, and the command can be left', async () => {
  far = all();
  const slow = { VIVUT_CACHE: join(files, 'slow') }, player = loudspeaker(files, 100);
  let go;
  hold = new Promise((resolve) => (go = resolve));
  const client = new Client({ version: null, args: [program, 'mcp', '-e', 'pro'], env: { ...slow, ...player.env } }), call = async (name, given = {}) => (await client.request('tools/call', { name, arguments: given })).result;
  const spoken = call('speak', { text: TEXT });
  while (!asked.includes('model.bin')) await sleep(20);
  assert.equal((await call('stop')).structuredContent.stopped, 1);
  go();
  await spoken;
  assert.ok(!(await call('save_speech', { text: TEXT, path: join(files, 'sau.wav') })).isError); // the voice is there now
  await sleep(300);
  assert.deepEqual(player.log, [], 'what was stopped is not heard later');
  await client.close();
  if (process.platform !== 'win32') { // there is no Ctrl+C for another program on Windows
    hold = new Promise((resolve) => (go = resolve));
    asked.length = 0;
    const child = spawn(process.execPath, [program, 'a', '-e', 'pro', '-o', join(files, 'x.wav')], { env: { ...process.env, VIVUT_CACHE: join(files, 'left') } }), left = new Promise((resolve) => child.on('exit', resolve));
    while (!asked.includes('model.bin')) await sleep(20);
    child.kill('SIGINT');
    assert.equal(await Promise.race([left, sleep(3000)]), 130);
    go();
  }
  hold = null;
});

test('what worked before there were two editions still does', async () => {
  for (const [args, more] of [[['mcp', '--stdio'], {}], [['mcp'], { VIVUT_EDITION: '' }]]) {
    const client = new Client({ version: null, args: [program, ...args], env: more });
    assert.equal((await client.request('tools/list')).result.tools[0].title, 'Read aloud in Vietnamese');
    await client.close();
  }
  const { text, err } = await pro(['normalize', '-em ơi, về chưa?']);
  assert.deepEqual([text, err], ['em ơi, về chưa?\n', '']);
  assert.match((await pro(['mcp', '--edition'])).err, /--edition needs a value/);
});

test('AI assistants can use it, chosen by an option or by the environment', async () => {
  far = all();
  const list = toolsOf('pro'), player = loudspeaker(files, 100);
  assert.deepEqual(list[0].inputSchema.properties.voice.enum, tts.voices.map(({ id }) => id));
  assert.deepEqual(list.map(({ name }) => name), toolsOf('light').map(({ name }) => name));
  assert.ok(list.every(({ description }) => description.length < 1000));
  for (const [args, more] of [[['--edition', 'pro'], {}], [[], { VIVUT_EDITION: 'pro' }]]) {
    const client = new Client({ version: null, args: [program, 'mcp', ...args], env: { ...env, ...player.env, ...more } }), call = async (name, given = {}) => (await client.request('tools/call', { name, arguments: given })).result;
    const { result: about } = await client.request('initialize', { protocolVersion: '2025-11-25', capabilities: {}, clientInfo: { name: 'test', version: '1' } });
    assert.match(about.instructions, /reads Vietnamese and English aloud/);
    assert.deepEqual((await client.request('tools/list')).result.tools, JSON.parse(JSON.stringify(list)));
    assert.equal((await call('normalize_text', { text: 'see you at 5 pm' })).structuredContent.text, 'see you at five P M');
    const { voices } = (await call('list_voices')).structuredContent;
    assert.deepEqual(voices, tts.voices.map(({ id, name, gender, region }) => ({ id, name, gender, region })));
    const path = join(files, `${args.length}.wav`), saved = await call('save_speech', { text: 'We will meet at the office on Monday morning at nine.', path, voice: 'kim-oanh' });
    assert.deepEqual([saved.isError, saved.structuredContent.note, existsSync(path)], [undefined, undefined, true], 'English is no mistake here');
    assert.equal((await call('speak', { text: TEXT, wait: true })).structuredContent.status, 'heard');
    await client.close();
  }
});
