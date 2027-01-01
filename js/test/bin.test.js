/** The command `vivut`. No test makes a sound: a stand-in for the loudspeaker writes down what it hears. */
import assert from 'node:assert/strict';
import { spawn } from 'node:child_process';
import { existsSync, readdirSync, readFileSync, writeFileSync } from 'node:fs';
import { basename, join } from 'node:path';
import { test } from 'node:test';
import { pathToFileURL } from 'node:url';
import { pauseIn, play, Program } from '../node/loudspeaker.js';
import { headOf, save } from '../node/wavfile.js';
import { ViVut } from '../src/index.js';
import { same } from './helpers.js';
import { alive, command, loudspeaker, mac, newFolder, run, sleep } from './programs.js';

const folder = newFolder(), tts = await ViVut.load(), TEXT = 'Xin chào! Hôm nay trời đẹp quá, mình đi chơi nhé.';
const { version } = JSON.parse(readFileSync(new URL('../package.json', import.meta.url), 'utf8'));

test('version, help, voices, readings', async () => {
  const [number, help, nothing, voices, words, piped] = await Promise.all([run(['--version']), run(['--help']), run([]), run(['voices']), run(['normalize', 'Giá', '1,5tr/tháng']), run(['normalize', '-'], { input: 'Giá 1,5tr/tháng' })]);
  assert.deepEqual([number.code, number.text], [0, `vivut ${version}\n`]);
  assert.match(help.text, /^usage: vivut TEXT/);
  assert.ok(help.text.split('\n').every((line) => line.length <= 90));
  assert.deepEqual([nothing.code, nothing.text], [2, help.text]);
  assert.equal(voices.text.split('\n')[1], 'duc-tri     Đức Trí     male    north');
  assert.match(words.text, /^giá một triệu rưỡi/);
  assert.equal(piped.text, words.text);
});

test('a WAV file is the sound of the package', async () => {
  const out = join(folder, 'mới', 'chào bạn.WAV'), audio = await tts.speak(TEXT, { voice: 'adam', speed: 1.2, pitch: 1 });
  const { code, err } = await run([TEXT, '-o', out, '--voice', 'Adam', '-s', '1.2', '--pitch', '1']);
  assert.deepEqual([code, err], [0, `${out}: ${audio.duration.toFixed(1)} s\n`]);
  assert.ok(readFileSync(out).equals(audio.toWav('bytes')));
  assert.equal((await run(['Khác.', '-o', out])).code, 0); // the second one takes its place, as with the Python command
  assert.ok(!readFileSync(out).equals(audio.toWav('bytes')));
  assert.deepEqual(readdirSync(join(folder, 'mới')), ['chào bạn.WAV']);
});

test('through pipes', async () => {
  const sound = Buffer.from(await tts.speak([TEXT]).then((audio) => audio.toWav('bytes')));
  const { out } = await run(['-', '-o', '-'], { input: TEXT });
  assert.equal(out.readUInt32LE(4), 0xffffffff); // as long as you like
  assert.ok(out.subarray(44).equals(sound.subarray(44)));
  const file = join(folder, 'từ ống.wav'), utf16 = Buffer.from(`\ufeff${TEXT}`, 'utf16le'); // that is what > makes in Windows PowerShell
  assert.equal((await run(['-o', file], { input: utf16 })).code, 0);
  assert.ok(readFileSync(file).equals(sound));
});

test('a text may begin with a dash, as in dialogues', async () => {
  const text = '- Anh đi đâu đấy?', out = join(folder, 'gạch.wav'), words = async (...args) => (await run(args)).text.trim();
  for (const args of [[text, '-o', out], ['-o', out, '--', text], ['-s', '1', text, `--out=${out}`]]) {
    assert.deepEqual(await run(args).then(({ code, err }) => [code, err.split(': ')[0]]), [0, out], args);
    assert.ok(readFileSync(out).equals((await tts.speak(text)).toWav('bytes')));
  }
  assert.equal(await words('normalize', '-5 độ C'), await words('normalize', '--', '-5 độ C'));
  for (const pitch of [['--pitch', '-3'], ['-p', '-3'], ['--pitch=-3'], ['-p-3']]) { // and so may a number
    assert.deepEqual(await run(['Vâng.', ...pitch, '-o', out]).then(({ code, err }) => [code, err.split(': ')[0]]), [0, out], pitch);
    assert.ok(readFileSync(out).equals((await tts.speak('Vâng.', { pitch: -3 })).toWav('bytes')));
  }
  assert.equal((await run([TEXT, '-o', '- của tôi.wav'], { cwd: folder })).code, 0);
  assert.ok(existsSync(join(folder, '- của tôi.wav')));
});

test('a file with other letters than those of UTF-8 is told', async () => {
  for (const [bytes, told] of [[Buffer.from('Xin chào các bạn', 'latin1'), 1], [Buffer.from('Xin chà', 'latin1'), 1], [Buffer.from('Xin chào các bạn'), 0]]) {
    const { code, err } = await run(['normalize', '-'], { input: bytes });
    assert.deepEqual([code, err.split('this text is not UTF-8').length - 1], [0, told], err);
  }
});

test('aloud: every sample arrives, and the command waits for the end', async () => {
  const player = loudspeaker(folder, 4), before = Date.now(), { code, err } = await run([TEXT], { env: player.env });
  assert.deepEqual([code, err], [0, '']);
  const audio = await tts.speak(TEXT);
  assert.ok(same(player.samples, new Int16Array(audio.toWav('bytes').buffer, 44)));
  assert.deepEqual(player.log.map(({ what }) => what), ['begin', 'end']);
  assert.ok(Date.now() - before > (1000 * audio.duration) / 4);
});

test('mistakes are told in a sentence, without a trace of the program', async () => {
  const cases = [
    [['a', '--voice', 'nobody', '-o', join(folder, 'x.wav')], 1, /^vivut: Unknown voice "nobody". Available: mai-anh, duc-tri/],
    [['a', '--speed', '1,1'], 2, /--speed needs a number such as 1.2, not "1,1"/],
    [['a', '--speed', '9', '-o', join(folder, 'x.wav')], 1, /speed must be a number from 0.5 to 2, not 9/],
    [['a', '--breaths'], 2, /there is no option --breaths/],
    [['-10%'], 2, /there is no option -10%. If this is a text, put it last, after two dashes: vivut \[options\] -- "-10%"/],
    [['a', '-o'], 2, /needs a value/],
    [['a', '-o', 'x.mp3'], 2, /choose a name that ends in .wav.*pip install "vivut\[audio\]"/],
    [['...', '-o', join(folder, 'x.wav')], 1, /There is nothing to read in the text/],
    [['a', '-o', folder.replace(/$/, '.wav').replace(/[^\\/]*$/, '')], 2, /ends in .wav/],
    [['serve'], 2, /pip install "vivut\[server\]"/],
  ];
  const results = await Promise.all(cases.map(([args]) => run(args)));
  results.forEach(({ code, err }, i) => {
    assert.equal(code, cases[i][1], err);
    assert.match(err, cases[i][2]);
    assert.doesNotMatch(err, /\n\s+at |node:/);
    assert.equal(err.trim().split('\n').length, 1);
  });
  assert.ok(!existsSync(join(folder, 'x.wav')));
  const silent = await run([TEXT], { env: { VIVUT_PLAYER: `"${process.execPath}" -e "console.error('no such device');process.exit(1)"` } });
  assert.equal(silent.code, 1);
  assert.match(silent.err, /No sound could be played .*no such device.* To write a file instead: vivut "..." -o chao.wav/);
});

/** Some seconds of a sound that is easy to recognize. */
async function* tone(seconds, begun = () => {}) {
  for (let i = 0; i < 10 * seconds; i++) {
    begun(i);
    yield Float32Array.from({ length: 2400 }, (_, n) => (((i * 2400 + n) % 1000) - 500) / 1000);
  }
}
const node = (code) => [process.execPath, '-e', code], missing = ['there-is-no-such-program'];

test('the first player that works gets everything, also what a broken one has swallowed', async () => {
  const broken = node("process.stdin.once('data',()=>{console.error('Connection refused');process.exit(1)})");
  const counts = node("let n=0;process.stdin.on('data',(d)=>(n+=d.length)).on('end',()=>process.exit(n===96000?0:7))");
  const { started, finished } = play(tone(2), new Program([missing, broken, node('process.exit(3)'), counts]));
  assert.equal(await started, 'started');
  await finished;
  const none = play(tone(1), new Program([missing, broken]));
  await assert.rejects(none.finished, { code: 'NO_SOUND', message: /Connection refused.*Is a loudspeaker connected/ });
  await assert.rejects(play(tone(1), new Program([missing])).finished, /There is no program on this computer that plays sound. Install one of them: paplay/);
});

test('stop() ends the player and its source at once', async () => {
  let made = 0;
  const player = new Program([node('process.stdin.resume()')]), playing = play(tone(1000, (i) => (made = i)), player);
  await playing.started;
  const start = performance.now();
  playing.stop();
  await playing.finished;
  assert.ok(performance.now() - start < 500);
  const then = made;
  await sleep(50);
  assert.equal(made, then);
});

test('an error of the source ends the player and arrives', async () => {
  const broken = new Error('the source fell over');
  const { finished } = play((async function* () {
    yield* tone(0.2);
    throw broken;
  })(), new Program([node('process.stdin.resume()')]));
  await assert.rejects(finished, (error) => error === broken);
});

test('the loudspeaker of this computer, with silence', { skip: process.env.CI && 'machines for tests have no loudspeaker' }, async () => {
  const start = performance.now(), playing = play(tts.stream('[nghỉ 1s]'));
  try {
    if ((await playing.started) === 'waiting') return playing.stop(); // somebody else is speaking here just now
  } catch (error) {
    return assert.match(error.message, /No sound could be played|no program on this computer/); // it says why
  }
  await playing.finished;
  const took = (performance.now() - start) / 1000;
  assert.ok(took > 0.9 && took < 8, `${took} s for one second`);
});

test('macOS: one file after the other, and none stays', { skip: process.platform === 'win32' && 'needs /bin/sh' }, async () => {
  const start = (player, text, ...how) => {
    const child = spawn(process.execPath, [...player.args, text, ...how], { env: player.env, stdio: ['ignore', 'ignore', 'pipe'] });
    let said = '';
    child.stderr.setEncoding('utf8').on('data', (data) => (said += data));
    return Object.assign(child, { gone: new Promise((resolve) => child.on('close', (code) => resolve([code, said]))) });
  };
  const within = async (ms, ready) => {
    for (const end = performance.now() + ms; !ready() && performance.now() < end;) await sleep(20);
    assert.ok(ready(), String(ready));
  };
  const long = `${TEXT} `.repeat(60), player = mac(folder, 400), audio = await tts.speak(long);
  assert.deepEqual(await start(player, long).gone, [0, '']);
  assert.ok(same(player.samples, new Int16Array(audio.toWav('bytes').buffer, 44)));
  assert.ok(player.log.length >= 4, 'in several files');
  assert.ok(player.log.every(({ what }, i) => what === ['begin', 'end'][i % 2]), 'never two at once');
  assert.deepEqual(readdirSync(player.temporary), []);

  for (const signal of ['SIGINT', 'SIGKILL']) { // silence, whoever ends it, and the shell tidies up
    const slow = mac(folder, 0.1), child = start(slow, TEXT);
    await within(8000, () => slow.log.length);
    child.kill(signal);
    assert.equal((await child.gone)[0], signal === 'SIGINT' ? 130 : null);
    await within(3000, () => !alive(slow.log[0].pid) && !readdirSync(slow.temporary).length);
    assert.equal(slow.log.length, 1);
  }
  const [code, said] = await start(mac(folder, 1, 'echo "AudioQueueStart failed" >&2; exit 1'), TEXT).gone;
  assert.equal(code, 1);
  assert.match(said, /^vivut: macOS could not play the sound \(AudioQueueStart failed\). Is a loudspeaker connected\? To write a file instead: /);
});

test('files for macOS are cut where the speech pauses', async () => {
  const { samples, words } = await tts.speak('Xin chào các bạn. Hôm nay trời đẹp quá.'), cut = pauseIn(samples.subarray(0, 24000 * (words[4].start + 0.3)));
  assert.ok(cut / 24000 > words[3].end && cut / 24000 < words[4].start, `${cut / 24000} between ${words[3].end} and ${words[4].start}`);
  assert.equal(pauseIn(new Float32Array(48000).fill(0.5)), 0);
  assert.equal(pauseIn(new Float32Array(0)), 0);
});

test('a file has its name only when it is complete', async () => {
  const path = join(folder, 'nửa chừng.wav'), broken = new Error('no more');
  await assert.rejects(save(path, (async function* () {
    yield* tone(1);
    assert.equal(readdirSync(folder).filter((name) => name.includes('nửa')).length, 1);
    assert.ok(!existsSync(path));
    throw broken;
  })()), (error) => error === broken);
  assert.deepEqual(readdirSync(folder).filter((name) => name.includes('nửa')), []);
  assert.equal(await save(path, tone(1)), 1);
  const bytes = readFileSync(path);
  await assert.rejects(save(path, tone(2)), { code: 'EXISTS' });
  await assert.rejects(save(path, (async function* () { // it appears while we are at work
    writeFileSync(join(folder, 'inzwischen.wav'), 'mine');
    yield* tone(0.1);
  })()), { code: 'EXISTS' });
  assert.ok(readFileSync(path).equals(bytes));
  const late = join(folder, 'late.wav');
  await assert.rejects(save(late, (async function* () {
    yield* tone(0.1);
    writeFileSync(late, 'mine');
  })()), { code: 'EXISTS' });
  assert.equal(readFileSync(late, 'utf8'), 'mine');
  assert.equal(await save(path, tone(2), { overwrite: true }), 2);
  assert.equal(readFileSync(path).length, 44 + 96000);
  assert.deepEqual(readdirSync(folder).filter((name) => name.endsWith('.part')), []);
  await assert.rejects(save(folder, tone(1), { overwrite: true }), /it is a folder/);
  await assert.rejects(save(join(path, 'x.wav'), tone(1)), /cannot be written: a part of the path is a file/);
  assert.equal(new DataView(headOf(10).buffer).getUint32(4, true), 46);
});

test('when it is killed, the player goes, too', async () => {
  const player = loudspeaker(folder, 1);
  const child = spawn(process.execPath, [command, `${TEXT} `.repeat(20)], { env: { ...process.env, ...player.env }, stdio: 'ignore' });
  while (!player.samples.length) await sleep(20);
  child.kill('SIGKILL');
  const { pid } = player.log[0];
  for (let i = 0; i < 150 && alive(pid); i++) await sleep(20);
  assert.ok(!alive(pid));
});

test('Ctrl+C: silence at once, and no half file', async () => {
  // Windows cannot send this signal to another process, so each one sends it to itself, as soon as there is a file with such a name.
  let signals = 0;
  const interrupted = (args, env, begun) => new Promise((resolve) => {
    const signal = join(folder, `signal ${++signals}`), code = `const { readdirSync, writeFileSync } = require('fs'), timer = setInterval(() => {
      if (!readdirSync(${JSON.stringify(folder)}).some((name) => ${begun}.test(name))) return;
      clearInterval(timer);
      writeFileSync(${JSON.stringify(signal)}, String(Date.now()));
      process.emit('SIGINT');
    }, 20);
    process.argv.push(...${JSON.stringify(args)});
    import(${JSON.stringify(pathToFileURL(command).href)});`;
    spawn(process.execPath, ['-e', code, '--', 'vivut'], { env: { ...process.env, ...env }, stdio: 'ignore', timeout: 60000, killSignal: 'SIGKILL' })
      .on('exit', (status) => resolve([status, Date.now() - Number(existsSync(signal) && readFileSync(signal, 'utf8'))]));
  });
  const player = loudspeaker(folder, 0.2), path = join(folder, 'dở dang.wav');
  const [[aloud, time], [file]] = await Promise.all([interrupted([TEXT], player.env, new RegExp(`^${basename(player.file)}$`)), interrupted([`${TEXT} `.repeat(400), '-o', path], {}, /^dở dang/)]);
  assert.deepEqual([aloud, file], [130, 130]);
  assert.ok(player.samples.length && time < 9000, `${time} ms`); // the whole text would take 18 s
  await sleep(500);
  assert.deepEqual(player.log.map(({ what }) => what), ['begin']); // the player did not go on with what it had already
  assert.deepEqual(readdirSync(folder).filter((name) => name.startsWith('dở dang')), []);
});
