#!/usr/bin/env node
/** The command `vivut`, with the words of the Python command of the same name. Try: npx vivut "Xin chào!" */
import { fstatSync, readFileSync } from 'node:fs';
import { extname, resolve } from 'node:path';
import { parseArgs } from 'node:util';

const HELP = `usage: vivut TEXT [-o FILE] [options]
       vivut voices | normalize TEXT | mcp

Speak Vietnamese, on this computer and without a network.

  TEXT                  what to say; "-" reads it from the standard input. [cười] in it
                        laughs, [thở dài] sighs, [nghỉ 2s] is a pause
  -o, --out FILE        write a WAV file instead of playing; "-" writes it to the
                        standard output
  -v, --voice NAME      who speaks, see: vivut voices
  -s, --speed NUMBER    0.5 to 2 (default: 1)
  -p, --pitch NUMBER    semitones up or down, -10 to 10 (default: 0)
  --phrasing 0..1       pauses in long sentences that the text does not show; 0 turns
                        them off (default: what suits the voice)
  --mood NAME           an experiment, see: vivut voices
  --version, -h, --help

examples:
  vivut "Xin chào!"                             play it
  vivut "Xin chào!" -o chao.wav --voice adam    write a file
  some-language-model | vivut -                 speak while the text is still coming
  vivut - -o truyen.wav < truyen.txt            read a whole file

commands:
  vivut voices                                  who can speak
  vivut normalize "Giá 1,5tr/tháng"             how numbers and dates are read
  vivut mcp                                     server for AI assistants (MCP)
`;
const MCP_HELP = `usage: vivut mcp

A server of the Model Context Protocol on the standard input and output, with which AI
assistants read Vietnamese aloud and write sound files. They start it themselves:

  claude mcp add vivut -- npx -y vivut mcp
  codex mcp add vivut -- npx -y vivut mcp
  gemini mcp add vivut npx -y vivut mcp

Others take this configuration:

  { "mcpServers": { "vivut": { "command": "npx", "args": ["-y", "vivut", "mcp"] } } }

More: https://vivut.org/en/docs/ai/
`;
const OPTIONS = {
  out: { type: 'string', short: 'o' }, voice: { type: 'string', short: 'v' }, speed: { type: 'string', short: 's' }, pitch: { type: 'string', short: 'p' },
  phrasing: { type: 'string' }, mood: { type: 'string' }, version: { type: 'boolean' }, help: { type: 'boolean', short: 'h' },
};

/** A wrong way to call the command. */
class Usage extends Error {}

const tell = (text) => process.stderr.write(`${text}\n`);

function read(args) {
  try {
    return parseArgs({ args, options: OPTIONS, allowPositionals: true });
  } catch (error) {
    const [, name] = /'(-[^' ,]*)/.exec(error.message) ?? [];
    if (error.code === 'ERR_PARSE_ARGS_UNKNOWN_OPTION') throw new Usage(`there is no option ${name}. If this is a text, write two dashes before it: vivut -- "${name} ..."`);
    throw new Usage(name ? `${name} needs a value` : error.message);
  }
}

function number(name, value) {
  if (value === undefined) return undefined;
  if (value.trim() === '' || Number.isNaN(Number(value))) throw new Usage(`--${name} needs a number such as 1.2, not "${value}"`);
  return Number(value);
}

/** What arrives at the standard input, as soon as it arrives. Windows PowerShell has its own ideas about letters. */
async function* standardInput() {
  let decoder, told = process.platform !== 'win32';
  for await (const bytes of process.stdin) {
    decoder ??= new TextDecoder({ '255,254': 'utf-16le', '254,255': 'utf-16be' }[bytes.subarray(0, 2).join()] ?? 'utf-8');
    const text = decoder.decode(bytes, { stream: true });
    if (!told && /[a-z]\?[a-z]/.test(text)) {
      told = true;
      tell('vivut: letters seem to be missing. In Windows PowerShell, run this first: $OutputEncoding = [Text.UTF8Encoding]::new()');
    }
    yield text;
  }
}

/** The text of the command line, or what comes through the standard input. */
function textOf(words, example) {
  if (words.length && !(words.length === 1 && words[0] === '-')) return words.join(' ');
  if (!words.length && process.stdin.isTTY) throw new Usage(`what should be ${example}`);
  return standardInput();
}

/** To the standard output: a program may play it while it is made, so its beginning cannot tell how long it is. */
async function pipe(stream) {
  const { headOf, pcm } = await import('../node/wavfile.js');
  const write = (bytes) => new Promise((done, failed) => process.stdout.write(bytes, (error) => (error ? failed(error) : done())));
  if (fstatSync(1).isFile()) {
    const pieces = [];
    for await (const chunk of stream) pieces.push(pcm(chunk));
    return write(Buffer.concat([headOf(pieces.reduce((n, piece) => n + piece.length, 0)), ...pieces]));
  }
  await write(headOf());
  for await (const chunk of stream) await write(pcm(chunk));
}

async function speak(args) {
  const { values: { out, voice, mood, ...rest }, positionals } = read(args);
  if (rest.help) return process.stdout.write(HELP);
  if (rest.version) return process.stdout.write(`vivut ${JSON.parse(readFileSync(new URL('../package.json', import.meta.url), 'utf8')).version}\n`);
  if (out && out !== '-' && extname(out).toLowerCase() !== '.wav') {
    throw new Usage('this command writes WAV files: choose a name that ends in .wav. For mp3, flac, ogg and opus there is the Python package: pip install "vivut[audio]"');
  }
  const how = Object.entries({ voice, mood, speed: number('speed', rest.speed), pitch: number('pitch', rest.pitch), phrasing: rest.phrasing === 'auto' ? undefined : number('phrasing', rest.phrasing) });
  const text = textOf(positionals, 'said? For example: vivut "Xin chào!"'), leave = new AbortController();
  const open = async () => (await (await import('../src/index.js')).ViVut.load()).stream(text, { ...Object.fromEntries(how.filter(([, value]) => value !== undefined)), signal: leave.signal });
  async function* sound() {
    const stream = await open(), first = await stream.next();
    if (first.done) throw new Error('There is nothing to read in the text.');
    yield first.value;
    yield* stream;
  }
  let interrupted = false, playing = null;
  process.once('SIGINT', () => { // silence, and no half file
    interrupted = true;
    leave.abort();
    playing?.stop();
  });
  try {
    if (out && out !== '-') {
      const { save } = await import('../node/wavfile.js');
      tell(`${out}: ${(await save(resolve(out), await open(), { overwrite: true })).toFixed(1)} s`);
    } else if (out) await pipe(sound());
    else {
      playing = (await import('../node/loudspeaker.js')).play(sound()); // it gets ready while the voice is being loaded
      await playing.finished;
    }
    if (interrupted) process.exitCode = 130;
  } catch (error) {
    if (!interrupted) throw error.code === 'NO_SOUND' ? new Error(`${error.message} To write a file instead: vivut "..." -o chao.wav`) : error;
    process.exitCode = 130;
  }
}

async function voices() {
  const { ViVut } = await import('../src/index.js');
  const { voices: all } = await ViVut.load();
  for (const { id, name, gender, region } of all) console.log(`${id.padEnd(12)}${name.padEnd(12)}${gender.padEnd(8)}${region}`);
  const moods = [...new Set(all.flatMap((voice) => voice.moods))];
  if (moods.length) console.log(`moods, an experiment: ${moods.join(', ')}`);
}

async function normalize(args) {
  const { positionals } = read(args);
  let text = textOf(positionals, 'shown? For example: vivut normalize "Giá 1,5tr/tháng"');
  if (typeof text !== 'string') {
    let all = '';
    for await (const piece of text) all += piece;
    text = all;
  }
  console.log(await (await import('../src/index.js')).normalize(text));
}

const COMMANDS = {
  voices,
  normalize,
  mcp: async () => (await import('../node/mcp.js')).serve(),
  serve() {
    throw new Usage('the REST server is part of the Python package: pip install "vivut[server]"');
  },
};

process.stdout.on('error', (error) => process.exit(error.code === 'EPIPE' ? 0 : 1)); // who reads it has enough
const [name, ...rest] = process.argv.slice(2);
try {
  if (name === undefined) {
    process.stdout.write(HELP);
    process.exitCode = 2;
  } else if (rest.some((word) => word === '-h' || word === '--help')) process.stdout.write(name === 'mcp' ? MCP_HELP : HELP);
  else await (Object.hasOwn(COMMANDS, name) ? COMMANDS[name](rest) : speak([name, ...rest]));
} catch (error) {
  tell(`vivut: ${error.message}`);
  process.exitCode = error instanceof Usage ? 2 : 1;
}
