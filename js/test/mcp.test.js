/** `vivut mcp`: the protocol, the tools, and clients that misbehave. No test makes a sound. */
import assert from 'node:assert/strict';
import { existsSync, mkdirSync, readdirSync, readFileSync, rmSync, writeFileSync } from 'node:fs';
import { homedir } from 'node:os';
import { join } from 'node:path';
import { test } from 'node:test';
import { pathToFileURL } from 'node:url';
import { Speech } from '../node/line.js';
import { check, placeOf, TOOLS } from '../node/tools.js';
import { normalize, ViVut } from '../src/index.js';
import { same } from './helpers.js';
import { alive, Client, command, loudspeaker, newFolder, sleep } from './programs.js';

const folder = newFolder(), tts = await ViVut.load(), TEXT = 'Xin chào! Hôm nay trời đẹp quá, mình đi chơi nhé.';
const { version } = JSON.parse(readFileSync(new URL('../package.json', import.meta.url), 'utf8'));
const pcm = (audio) => new Int16Array(audio.toWav('bytes').buffer, 44);
const join16 = (...sounds) => Int16Array.from(sounds.flatMap((sound) => [...sound]));
const until = async (ready) => { for (let i = 0; i < 500 && !ready(); i++) await sleep(20); assert.ok(ready()); };

test('revision 2026-07-28: every request stands for itself', async () => {
  const client = new Client(), { result: about } = await client.request('server/discover'), server = { name: 'vivut', title: 'ViVút', version, websiteUrl: 'https://vivut.org' };
  assert.deepEqual([about.resultType, about.supportedVersions, about.capabilities, about.cacheScope], ['complete', ['2026-07-28'], { tools: {} }, 'public']);
  assert.ok(about.ttlMs > 0 && about.instructions.length < 1500);
  assert.deepEqual(about._meta['io.modelcontextprotocol/serverInfo'], server);
  const { result: list } = await client.request('tools/list');
  assert.deepEqual([list.resultType, list.cacheScope, list.nextCursor], ['complete', 'public', undefined]);
  assert.deepEqual(list.tools, JSON.parse(JSON.stringify(TOOLS)));
  const { result } = await client.request('tools/call', { name: 'normalize_text', arguments: { text: '15/3' } });
  assert.deepEqual([result.resultType, result.isError, result.structuredContent], ['complete', undefined, { text: await normalize('15/3') }]);
  const code = async (...request) => (await client.request(...request)).error?.code;
  assert.equal(await code('tools/call', { name: 'sing' }), -32602);
  assert.equal(await code('tools/list', { cursor: 'x' }), -32602);
  assert.equal(await code('resources/list'), -32601);
  assert.equal(await code('ping'), -32601); // this revision has none
  assert.equal(await code('initialize'), -32601);
  const { error } = await client.request('tools/list', {}, { 'io.modelcontextprotocol/protocolVersion': '1900-01-01' });
  assert.deepEqual([error.code, error.data], [-32022, { supported: ['2026-07-28'], requested: '1900-01-01' }]);
  assert.equal(await code('tools/list', {}, { 'io.modelcontextprotocol/clientCapabilities': undefined }), -32602);

  const listen = client.request('subscriptions/listen', { notifications: { toolsListChanged: true } });
  await until(() => client.messages.length);
  assert.deepEqual(client.messages, [{ jsonrpc: '2.0', method: 'notifications/subscriptions/acknowledged', params: { _meta: { 'io.modelcontextprotocol/subscriptionId': listen.id }, notifications: {} } }]);
  client.write({ jsonrpc: '2.0', method: 'notifications/cancelled', params: { requestId: listen.id } });
  assert.equal(await Promise.race([listen, client.request('tools/list').then(() => 'silent')]), 'silent');
  assert.deepEqual([await client.close(), client.errors], [{ code: 0, signal: null }, '']);
});

test('earlier revisions: a connection begins with initialize', async () => {
  for (const wanted of ['2025-11-25', '2025-06-18', '2025-03-26', '2024-11-05', '2026-07-28', 'nonsense', undefined]) {
    const client = new Client({ version: null }), { result } = await client.request('initialize', { protocolVersion: wanted, capabilities: {}, clientInfo: { name: 'test', version: '1' } });
    assert.equal(result.protocolVersion, wanted?.startsWith('202') && wanted !== '2026-07-28' ? wanted : '2025-11-25');
    assert.deepEqual([result.capabilities, result.serverInfo.name, typeof result.instructions], [{ tools: {} }, 'vivut', 'string']);
    client.write({ jsonrpc: '2.0', method: 'notifications/initialized' });
    assert.deepEqual((await client.request('ping')).result, {});
    const { result: list } = await client.request('tools/list');
    assert.deepEqual(Object.keys(list), ['tools']); // nothing that a client of this time does not know
    client.write([{ jsonrpc: '2.0', id: 'a', method: 'ping' }, { jsonrpc: '2.0', method: 'notifications/initialized' }, { jsonrpc: '2.0', id: 'b', method: 'nothing' }]);
    await until(() => client.messages.length);
    if (wanted === '2025-03-26') assert.deepEqual(client.messages.map(({ id, error }) => [id, error?.code]), [['a', undefined], ['b', -32601]]); // the only one with batches
    else assert.deepEqual(client.messages.map(({ id, error }) => [id, error?.code]), [[undefined, -32600]]);
    await client.close();
  }
});

test('anything at all may come through the input', async () => {
  const client = new Client({ version: null }), errors = () => client.messages.map(({ id = '', error }) => `${id}${error.code}`).sort(); // in any order
  assert.equal((await client.request('tools/list')).result.tools.length, TOOLS.length); // without a greeting
  for (const line of ['hello', '{"jsonrpc":', '\u0000\u0001', '5', 'null', '[]', '"text"', '{}', '{"jsonrpc":"1.0","id":1,"method":"ping"}', '{"jsonrpc":"2.0","id":2}', '{"jsonrpc":"2.0","id":null,"method":"ping"}',
    '{"jsonrpc":"2.0","id":3,"method":7}', '{"jsonrpc":"2.0","id":4,"method":"tools/call","params":[1]}', '{"jsonrpc":"2.0","id":{},"method":"ping"}']) client.write(`${line}\n`);
  client.write(Buffer.from([0xff, 0xfe, 0x80, 10])); // no letters
  client.write('\n\r\n   \n');
  client.write('{"jsonrpc":"2.0","id":9,"result":{}}\n{"jsonrpc":"2.0","method":"notifications/unknown"}\n'); // both want no answer
  client.write(`{"text":"${'a'.repeat(11e6)}"}\n`);
  assert.deepEqual((await client.request('ping')).result, {});
  assert.deepEqual(errors(), [...Array(8).fill('-32600'), ...Array(4).fill('-32700'), '1-32600', '2-32600', '3-32600', '4-32600']);
  const letters = Buffer.from(`\ufeff${JSON.stringify({ jsonrpc: '2.0', id: 'cut', method: 'tools/call', params: { name: 'normalize_text', arguments: { text: 'nghiêng ngả' } } })}\r\n`);
  for (const byte of letters) { // a letter has up to three bytes, and each may come alone
    client.write(Buffer.of(byte));
    if (byte > 127) await sleep(2);
  }
  await until(() => client.messages.at(-1).id === 'cut');
  assert.match(client.messages.at(-1).result.structuredContent.text, /^nghiêng ngả/);
  await client.close();
});

test('the tools are described as the protocol and the assistants want it', () => {
  assert.deepEqual(TOOLS.map(({ name }) => name), ['speak', 'stop', 'save_speech', 'normalize_text', 'list_voices']);
  for (const { name, title, description, inputSchema, outputSchema, annotations } of TOOLS) {
    assert.match(name, /^[a-z_]{1,64}$/);
    assert.ok(title && description.length < 600 && inputSchema.type === 'object' && outputSchema.type === 'object');
    assert.ok(Object.values(inputSchema.properties).every((one) => one.type && one.description));
    assert.equal(annotations.openWorldHint, false); // nothing goes to the network
  }
  assert.deepEqual(TOOLS[0].inputSchema.properties.voice.enum, tts.voices.map(({ id }) => id));
});

test('arguments: models may be a little wrong, and hear what is wrong', () => {
  const [speak, stop, save] = TOOLS;
  assert.deepEqual(check(speak, { text: 'a', speed: '1.2', wait: 'true', voice: null }), { text: 'a', speed: 1.2, wait: true });
  for (const [tool, args, message] of [
    [speak, undefined, 'speak needs text.'], [speak, { text: '  ' }, 'speak needs text.'], [speak, 'a', 'The arguments of speak must be an object.'], [speak, { text: 5 }, 'text must be a string, not 5.'],
    [speak, { text: 'a', speed: 'fast' }, 'speed must be a number, not "fast".'], [speak, { text: 'a', mood: 'vui' }, 'speak has no argument "mood". It takes text, voice, speed, wait.'],
    [stop, { now: true }, 'stop has no argument "now". It takes none.'], [save, {}, 'save_speech needs text and path.'],
  ]) assert.throws(() => check(tool, args), { message });
});

test('paths as assistants write them', () => {
  const at = (path, windows = false) => placeOf(path, { home: process.platform === 'win32' ? 'C:\\Users\\an' : '/home/an', windows }).replaceAll('\\', '/').replace(/^C:/, '');
  if (process.platform === 'win32') {
    assert.equal(at('/c/Users/an/chào.wav', true), '/Users/an/chào.wav'); // as Git Bash shows it
    assert.equal(at('C:\\Users\\an\\a b.WAV'), '/Users/an/a b.WAV');
  }
  const home = process.platform === 'win32' ? '/Users/an' : '/home/an';
  assert.equal(at('~/Desktop/a.wav'), `${home}/Desktop/a.wav`);
  assert.equal(at(pathToFileURL(join(homedir(), 'thư mục', 'a.wav')).href).endsWith('/thư mục/a.wav'), true);
  assert.equal(at(` ${home}/x/../a.wav `), `${home}/a.wav`);
  for (const path of ['a.wav', './a.wav', '~an/a.wav']) assert.throws(() => at(path), /is not a full path, and this server does not know your folder/);
  for (const path of ['~/a.mp3', '~/a', '~']) assert.throws(() => at(path), /does not end in .wav/);
});

/** What an answer tells of the length: the true one, or, if the computer was too busy to make the sound in time, one that is called an estimate and is near. */
function tells({ said, given }, seconds, sentence) {
  if (given.estimated) assert.ok(Math.abs(given.seconds / seconds - 1) < 0.4, `estimated ${given.seconds} s, and it has ${seconds}`);
  else assert.equal(given.seconds, seconds);
  assert.ok(said.endsWith(sentence(`${given.estimated ? 'about ' : ''}${given.seconds.toFixed(1)} seconds`)), said);
}

test('the length of a text is exact as soon as its sound is there, and an estimate before that', async () => {
  const chunk = Object.assign(new Float32Array(36000), { words: [{ text: 'Xin' }, { text: 'chào' }] }), sound = async function* (ms) { yield chunk; await sleep(ms); yield chunk; };
  const soon = new Speech('Xin chào', async () => sound(50)), late = new Speech('Xin chào '.repeat(3), async () => sound(1e6));
  await Promise.all([soon.measured(60), late.measured(0.1)]);
  assert.deepEqual([soon.complete, soon.length, late.complete, late.length], [true, 3, false, 1.5 + 14 / ((7 + 12) / (1.5 + 1))]); // 7 of 21 letters
});

test('reading aloud: one text after the other, each as it is', async () => {
  const player = loudspeaker(folder, 20, true), client = new Client(player), long = Array(5).fill(TEXT).join(' '), third = '**Câu** thứ ba. https://vivut.org 😀';
  const answers = [client.call('speak', { text: long }), client.call('speak', { text: 'Câu thứ hai.', voice: 'adam', speed: 1.5 }), client.call('speak', { text: third, wait: true }).then((answer) => ({ ...answer, time: Date.now() }))];
  const [one, two] = await Promise.all(answers.slice(0, 2));
  player.go(); // so the first text cannot be over before these answers
  const three = await answers[2], sounds = [await tts.speak(long), await tts.speak('Câu thứ hai.', { voice: 'adam', speed: 1.5 }), await tts.speak([third])], lengths = sounds.map(({ duration }) => Number(duration.toFixed(1)));
  assert.deepEqual([one.given.status, two.given.status], ['speaking', 'waiting']);
  tells(one, lengths[0], (length) => `The voice is speaking: ${length}.`);
  tells(two, lengths[1], (length) => `it begins in about ${two.given.starts_in.toFixed(1)} seconds and takes ${length}.`);
  assert.ok(two.given.starts_in >= 1 && two.given.starts_in <= 1.4 * lengths[0], `${two.given.starts_in} s, and the first text has ${lengths[0]}`);
  assert.deepEqual(three.given, { status: 'heard', seconds: lengths[2] });
  assert.ok(same(player.samples, join16(...sounds.map(pcm)))); // deepEqual would need gigabytes to tell a difference
  assert.deepEqual(player.log.map(({ what }) => what), ['begin', 'end', 'begin', 'end', 'begin', 'end']);
  assert.ok(three.time >= player.log[5].time); // "heard" is only said afterwards
  await client.close();
});

test('stop: silence, also for what waits and what is just coming', async () => {
  const player = loudspeaker(folder, 1), client = new Client(player), long = `${TEXT} `.repeat(30);
  assert.deepEqual((await client.call('stop')).given, { stopped: 0 });
  assert.equal((await client.call('speak', { text: long })).given.status, 'speaking');
  const waiting = await client.call('speak', { text: long }), coming = client.call('speak', { text: long, wait: true }), silence = client.call('stop');
  assert.equal(waiting.given.status, 'waiting');
  assert.deepEqual([(await silence).said, (await coming).given.status], ['Silence. 3 texts were ended.', 'stopped']);
  const { length } = player.samples;
  await sleep(300);
  assert.equal(player.samples.length, length);
  const next = await client.call('speak', { text: 'Câu mới.', wait: true }); // and it goes on afterwards
  assert.equal(next.given.status, 'heard');
  assert.ok(same(player.samples.slice(length), pcm(await tts.speak('Câu mới.'))));
  await client.close();
});

test('a text without end is no problem, and 20 texts are enough', async () => {
  const player = loudspeaker(folder, 1), client = new Client(player), start = performance.now(), result = await client.call('speak', { text: `${TEXT} `.repeat(2100) }); // 100,000 characters
  assert.ok(performance.now() - start < 6000);
  assert.deepEqual([result.given.status, result.given.estimated], ['speaking', true]);
  const { duration } = await tts.speak(TEXT);
  assert.ok(Math.abs(result.given.seconds / (2100 * (duration + 0.4)) - 1) < 0.25, `${result.given.seconds} s`);
  assert.match(result.said, /^The voice is speaking: about \d+ min \d+ s\.$/);
  const more = await Promise.all(Array.from({ length: 25 }, () => client.call('speak', { text: 'Một câu nữa.' })));
  assert.deepEqual(more.map(({ isError }) => !isError), Array.from({ length: 25 }, (_, i) => i < 19));
  assert.match(more[24].said, /^20 texts are waiting to be read already. Call stop/);
  assert.deepEqual((await client.call('stop')).given, { stopped: 20 });
  await client.close();
});

test('what cannot be read is told, and nothing is played', async () => {
  const player = loudspeaker(folder), client = new Client(player);
  for (const [args, message] of [
    [{ text: '😀 ... https://vivut.org' }, /^There is nothing in this text that can be read aloud/], [{ text: 'a', voice: 'nobody' }, /^Unknown voice "nobody". Available: mai-anh, duc-tri, kim-thanh, adam.$/],
    [{ text: 'a', speed: 3 }, /^speed must be a number from 0.5 to 2, not 3.$/], [{}, /^speak needs text.$/],
  ]) {
    const { isError, said, given } = await client.call('speak', args);
    assert.deepEqual([isError, given], [true, undefined]);
    assert.match(said, message);
  }
  const foreign = await client.call('speak', { text: 'This is an English text that nobody has translated yet.', wait: true });
  assert.match(foreign.given.note, /no Vietnamese tone marks/);
  assert.equal(player.log.filter(({ what }) => what === 'end').length >= 1, true);
  await client.close();
});

test('a computer without sound: the assistant hears of it, at the latest with its next answer', async () => {
  const told = async (client) => {
    for (let i = 0; i < 1000; i++, await sleep(20)) {
      const { given: { note } } = await client.call('list_voices');
      if (note) return note;
    }
  };
  const shell = process.platform === 'win32' ? 'cmd.exe /d /c' : 'sh -c', deaf = new Client({ env: { VIVUT_PLAYER: `${shell} "echo no such device>&2&& exit 1"` } });
  for (const wait of [true, false, true, false]) { // and it does not hang afterwards
    const { isError, said } = await deaf.call('speak', { text: TEXT, wait });
    if (isError) assert.match(said, /^No sound could be played .*no such device.*save_speech writes a WAV file instead\.$/);
    else assert.ok(!wait && await told(deaf)); // a very busy computer needs more than a second for such a program
  }
  await deaf.close();
  // This one fails when we want it to: after the answer.
  const now = join(folder, 'now'), late = new Client({ env: { VIVUT_PLAYER: `"${process.execPath}" -e "setInterval(()=>{if(fs.existsSync(process.argv[1])){console.error('no such device');process.exit(1)}},20)" "${now}"` } });
  assert.equal((await late.call('speak', { text: TEXT })).given.status, 'speaking');
  writeFileSync(now, '');
  assert.match((await late.call('speak', { text: TEXT, wait: true })).said, /^No sound could be played .*no such device.*file instead\. An earlier text was not heard either\.$/);
  assert.equal((await late.call('list_voices')).given.note, undefined); // once is enough
  rmSync(now);
  assert.equal((await late.call('speak', { text: `${TEXT} `.repeat(20) })).given.status, 'speaking');
  assert.equal((await late.call('speak', { text: TEXT })).given.status, 'waiting');
  writeFileSync(now, '');
  assert.match(await told(late), /^(An|2) earlier texts? (was|were) not heard: No sound could be played .*no such device/);
  await late.close();
});

test('files: the sound of the package, where it was wanted', async () => {
  const client = new Client(), path = join(folder, 'thư mục mới', 'lời chào.wav'), audio = await tts.speak(TEXT, { voice: 'kim-thanh', speed: 0.9 });
  const { given, said } = await client.call('save_speech', { text: TEXT, path, voice: 'kim-thanh', speed: 0.9, words: true });
  assert.ok(readFileSync(path).equals(audio.toWav('bytes')));
  assert.deepEqual([given.path, given.seconds, given.words.length], [path, Number(audio.duration.toFixed(2)), audio.words.length]);
  assert.deepEqual(given.words[1], { text: 'chào!', start: Number(audio.words[1].start.toFixed(2)), end: Number(audio.words[1].end.toFixed(2)) });
  assert.ok(said.startsWith(`${path}: ${audio.duration.toFixed(1)} seconds of speech.`) && said.includes('chào!'));
  const again = await client.call('save_speech', { text: 'Khác.', path });
  assert.deepEqual([again.isError, again.said], [true, `${path} exists already. Set overwrite to true if it may be replaced, or choose another name.`]);
  assert.ok(readFileSync(path).equals(audio.toWav('bytes')));
  assert.ok(!(await client.call('save_speech', { text: 'Khác.', path, overwrite: true })).isError);
  assert.ok(!readFileSync(path).equals(audio.toWav('bytes')));
  for (const [args, message] of [[{ path: 'a.wav' }, /not a full path/], [{ path: join(folder, 'a.mp3') }, /does not end in .wav/], [{ path: join(path, 'a.wav') }, /cannot be written: a part of the path is a file/], [{ text: '...', path: join(folder, 'b.wav') }, /nothing in this text/]]) {
    const { isError, said: told } = await client.call('save_speech', { text: 'a', ...args });
    assert.ok(isError);
    assert.match(told, message);
  }
  mkdirSync(join(folder, 'thư mục.wav'));
  assert.match((await client.call('save_speech', { text: 'a', path: join(folder, 'thư mục.wav'), overwrite: true })).said, /it is a folder/);
  assert.ok(!existsSync(join(folder, 'b.wav')));
  await client.close();
});

test('a request that is cancelled is not answered and leaves nothing', async () => {
  const player = loudspeaker(folder, 1), client = new Client(player), path = join(folder, 'abgebrochen', 'x.wav');
  const saving = client.request('tools/call', { name: 'save_speech', arguments: { text: `${TEXT} `.repeat(400), path } }, { progressToken: 'p' });
  await until(() => client.messages.length >= 2); // progress
  assert.ok(client.messages.every(({ method, params }) => method === 'notifications/progress' && params.progressToken === 'p' && /of speech so far$/.test(params.message)));
  assert.ok(client.messages[1].params.progress > client.messages[0].params.progress);
  const speaking = client.request('tools/call', { name: 'speak', arguments: { text: TEXT, wait: true } });
  await until(() => player.samples.length);
  for (const { id } of [saving, speaking]) client.write({ jsonrpc: '2.0', method: 'notifications/cancelled', params: { requestId: id, reason: 'enough' } });
  client.write({ jsonrpc: '2.0', method: 'notifications/cancelled', params: { requestId: 'nobody' } });
  client.write({ jsonrpc: '2.0', method: 'notifications/cancelled' });
  await until(() => !readdirSync(join(folder, 'abgebrochen')).length);
  assert.deepEqual((await client.call('stop')).given, { stopped: 0 });
  const count = client.messages.length;
  await sleep(1200);
  assert.equal(client.messages.length, count);
  assert.equal(await Promise.race([saving, speaking, 'silent']), 'silent');
  await client.close();
});

test('when the client goes, nothing stays: no process, no voice, no half file', async () => {
  for (const way of ['close', 'kill']) {
    const player = loudspeaker(folder, 1), path = join(folder, way, 'x.wav');
    // As with real clients: whoever starts the server is another process, and it may be killed.
    const client = way === 'close' ? new Client(player) : new Client({ ...player, args: ['-e', `const c=require('child_process').spawn(process.execPath,[${JSON.stringify(command)},'mcp'],{stdio:['pipe','pipe','inherit']});process.stdin.pipe(c.stdin);c.stdout.pipe(process.stdout);process.stderr.write(String(c.pid))`] });
    await client.call('speak', { text: `${TEXT} `.repeat(30) });
    client.request('tools/call', { name: 'save_speech', arguments: { text: `${TEXT} `.repeat(400), path } });
    await until(() => player.samples.length && existsSync(join(folder, way)) && readdirSync(join(folder, way)).length);
    const start = performance.now(), server = way === 'close' ? client.child.pid : Number(client.errors);
    if (way === 'close') assert.deepEqual(await client.close(), { code: 0, signal: null });
    else client.child.kill('SIGKILL');
    await until(() => !alive(server) && !alive(player.log[0].pid));
    assert.ok(performance.now() - start < 3000);
    if (way === 'close' || process.platform !== 'win32') assert.deepEqual(readdirSync(join(folder, way)), []); // Windows kills the server together with its client
  }
});

test('two clients at once do not know of each other', async () => {
  const players = [loudspeaker(folder), loudspeaker(folder)], clients = players.map((player) => new Client(player)), path = join(folder, 'beide.wav');
  const results = await Promise.all(clients.map((client, i) => client.call('speak', { text: `Câu số ${i + 1} của mình.`, wait: true })));
  assert.deepEqual(results.map(({ given }) => given.status), ['heard', 'heard']);
  for (const i of [0, 1]) assert.ok(same(players[i].samples, pcm(await tts.speak(`Câu số ${i + 1} của mình.`))));
  const both = await Promise.all(clients.map((client) => client.call('save_speech', { text: TEXT, path })));
  assert.deepEqual(both.map(({ isError = false }) => isError).sort(), [false, true]); // one file, one owner
  assert.ok(readFileSync(path).equals((await tts.speak(TEXT)).toWav('bytes')));
  await Promise.all(clients.map((client) => client.close()));
});

test('what the MCP Registry is told about it', async () => { // https://modelcontextprotocol.io/registry/quickstart
  const [about, own] = ['server.json', 'package.json'].map((name) => JSON.parse(readFileSync(new URL(`../${name}`, import.meta.url), 'utf8'))), [npm] = about.packages;
  assert.deepEqual([about.name, about.version, npm.identifier, npm.version], [own.mcpName, own.version, own.name, own.version]);
  assert.ok(about.description.length <= 100);
  const client = new Client({ args: [command, ...npm.packageArguments.map(({ value }) => value)] }); // npx runs the command with these
  assert.equal((await client.request('tools/list')).result.tools.length, 5);
  await client.close();
});

test('the server connects to nothing, whatever it is asked for', async () => {
  // The first lines of the program: whoever opens a connection or asks for an address is written down, and gets none.
  const watch = `import net from 'node:net'; import dns from 'node:dns'; import dgram from 'node:dgram';
    const tell = (what) => { process.stderr.write('NETWORK ' + what + '\\n'); throw new Error('no network'); };
    const connect = net.Socket.prototype.connect;
    net.Socket.prototype.connect = function (...args) { const { path } = args[0]?.[0] ?? args[0] ?? {}; return path ? connect.apply(this, args) : tell('connect'); };
    for (const name of ['lookup', 'resolve']) dns[name] = () => tell(name);
    dgram.createSocket = () => tell('udp'); globalThis.fetch = () => tell('fetch');`;
  const player = loudspeaker(folder), client = new Client({ ...player, args: ['--import', `data:text/javascript,${encodeURIComponent(watch)}`, command, 'mcp'] });
  assert.equal((await client.call('speak', { text: `${TEXT} [cười] Xem https://vivut.org nhé.`, wait: true })).given.status, 'heard');
  assert.equal((await client.call('save_speech', { text: TEXT, path: join(folder, 'mạng.wav'), voice: 'adam' })).isError, undefined);
  for (const [tool, args] of [['normalize_text', { text: '15/3' }], ['list_voices', {}], ['stop', {}]]) assert.equal((await client.call(tool, args)).isError, undefined);
  await client.close();
  assert.equal(client.errors, '');
});

test('the clients of the protocol itself', async (t) => {
  // npm install --no-save --no-package-lock @modelcontextprotocol/client @modelcontextprotocol/sdk
  const [now, stdio, before, pipes] = await Promise.all(['@modelcontextprotocol/client', '@modelcontextprotocol/client/stdio', '@modelcontextprotocol/sdk/client/index.js', '@modelcontextprotocol/sdk/client/stdio.js'].map((name) => import(name).catch(() => null)));
  if (!now || !stdio || !before || !pipes) return t.skip('they are not installed');
  const who = { name: 'test', version: '1' }, player = loudspeaker(folder), params = { command: process.execPath, args: [command, 'mcp'], env: { ...process.env, ...player.env } };
  for (const [name, client, transport, expected] of [
    ['old', new before.Client(who), new pipes.StdioClientTransport(params), undefined],
    ['new, as it is', new now.Client(who), new stdio.StdioClientTransport(params), undefined],
    ['new, asks first', new now.Client(who, { versionNegotiation: { mode: 'auto' } }), new stdio.StdioClientTransport(params), '2026-07-28'],
  ]) {
    await client.connect(transport);
    if (expected) assert.equal(client.getNegotiatedProtocolVersion(), expected, name);
    const { tools } = await client.listTools(), { pid } = transport;
    assert.equal(tools.length, TOOLS.length, name);
    for (const [tool, args] of [['speak', { text: 'Xin chào.', wait: true }], ['speak', { text: 'Xin chào.' }], ['stop', {}], ['normalize_text', { text: '5kg' }], ['list_voices', {}]]) {
      const { isError, structuredContent } = await client.callTool({ name: tool, arguments: args }); // it compares the result with the outputSchema
      assert.ok(!isError && structuredContent, `${name}: ${tool}`);
    }
    assert.equal((await client.callTool({ name: 'save_speech', arguments: { text: 'a', path: 'a.wav' } })).isError, true, name);
    await client.close();
    await until(() => !alive(pid));
  }
});
