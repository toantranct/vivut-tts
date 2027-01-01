#!/usr/bin/env node
/** The command `vivut`, with the words of the Python command of the same name. Try: npx vivut "Xin chào!" */
import { fstatSync, readFileSync } from 'node:fs';
import { extname, resolve } from 'node:path';
import { parseArgs } from 'node:util';

const HELP = `usage: vivut TEXT [-o FILE] [options]
       vivut voices | normalize TEXT | mcp

Turn Vietnamese text into speech on this computer, without a network.

  TEXT                  text to read; "-" reads it from standard input. Tags: [cười]
                        laughs, [thở dài] sighs, [nghỉ 2s] pauses
  -o, --out FILE        write a WAV file instead of playing it; "-" writes WAV to
                        standard output
  -v, --voice NAME      voice, see: vivut voices (default: mai-anh)
  -s, --speed NUMBER    speed, 0.5 to 2 (default: 1)
  -p, --pitch NUMBER    pitch in semitones, -10 to 10 (default: 0)
  --phrasing 0..1       short pauses added to long sentences, 0 (off) to 1 (default: a
                        level of the voice)
  --mood NAME           mood, experimental, see: vivut voices
  -e, --edition NAME    "light" is in the package (default); "pro", ViVút Pro, also reads
                        English and is fetched once, 6 MB
  --version, -h, --help

only for ViVút Pro:
  --strength NUMBER     strength of the mood, 0 to 1.5 (default: 1)
  --pace NUMBER         how fast it reads by itself, -3 to 3 (default: 0, as usual for
                        the voice)
  --liveliness NUMBER   how much its voice goes up and down, -3 to 3 (default: 0)
  --seed NUMBER         a whole number; the same one gives the same reading (default:
                        another one every time)

examples:
  vivut "Xin chào!"                             play it
  vivut "Xin chào!" -o chao.wav --voice adam    write a file
  some-language-model | vivut -                 read text while it is still arriving
  vivut - -o truyen.wav < truyen.txt            read the text in a file
  vivut "Họp lúc 3h, see you there!" -e pro

commands:
  vivut voices                                  list the voices
  vivut normalize "Giá 1,5tr/tháng"             show a text after normalization
  vivut mcp                                     MCP server for AI assistants
`;
const MCP_HELP = `usage: vivut mcp

A server of the Model Context Protocol on the standard input and output, with which AI
assistants read Vietnamese aloud and write sound files. They start it themselves:

  claude mcp add vivut -- npx -y vivut mcp
  codex mcp add vivut -- npx -y vivut mcp
  gemini mcp add vivut npx -y vivut mcp

Others take this configuration:

  { "mcpServers": { "vivut": { "command": "npx", "args": ["-y", "vivut", "mcp"] } } }

With "--edition", "pro" after "mcp", or VIVUT_EDITION=pro in its environment, ViVút Pro speaks,
which reads Vietnamese and English. It is fetched once, 6 MB.

More: https://vivut.org/en/docs/ai/
`;
const OPTIONS = {
  out: { type: 'string', short: 'o' }, voice: { type: 'string', short: 'v' }, speed: { type: 'string', short: 's' }, pitch: { type: 'string', short: 'p' },
  phrasing: { type: 'string' }, mood: { type: 'string' }, version: { type: 'boolean' }, help: { type: 'boolean', short: 'h' },
  edition: { type: 'string', short: 'e' }, strength: { type: 'string' }, pace: { type: 'string' }, liveliness: { type: 'string' }, seed: { type: 'string' },
};

/** A wrong way to call the command. */
class Usage extends Error {}

const tell = (text) => process.stderr.write(`${text}\n`);

/** Like in Python, a word that begins with a dash and has a space in it is a text: "- Anh đi đâu đấy?" */
const isText = (word) => /^-.*\s/.test(word) && !/^(-[ovsp]|--(out|voice|speed|pitch|phrasing|mood|edition|strength|pace|liveliness|seed)=)/.test(word);

/** "--pitch -3": what begins with a dash is no value for parseArgs, unless it is told so with a "=". */
const joined = (args) => args.reduce((all, word) => {
  const last = all.at(-1), name = { '-p': '--pitch' }[last] ?? last;
  return /^-[\d.]/.test(word) && /^--(pitch|pace|liveliness)$/.test(name) && !all.includes('--') ? [...all.slice(0, -1), `${name}=${word}`] : [...all, word];
}, []);

function read(args) {
  try {
    const { values, positionals } = parseArgs({ args: joined(args).map((word) => (isText(word) ? `\0${word}` : word)), options: OPTIONS, allowPositionals: true }); // no word can have a \0 of its own
    if (values.out) values.out = values.out.replace('\0', '');
    return { values, positionals: positionals.map((word) => word.replace('\0', '')) };
  } catch (error) {
    const [, name] = /'(-[^' ,]*)/.exec(error.message) ?? [];
    if (error.code === 'ERR_PARSE_ARGS_UNKNOWN_OPTION') {
      const word = args.find((one) => one.startsWith(name)) ?? name;
      throw new Usage(`there is no option ${word}. If this is a text, put it last, after two dashes: vivut [options] -- "${word}"`);
    }
    throw new Usage(name ? `${name} needs a value` : error.message);
  }
}

function number(name, value) {
  if (value === undefined) return undefined;
  if (value.trim() === '' || Number.isNaN(Number(value))) throw new Usage(`--${name} needs a number such as 1.2, not "${value}"`);
  return Number(value);
}

let loading = false;

/** The voices of an edition. The model of ViVút Pro may have to be fetched for that, which can take a while: who looks at the screen is told. */
async function load(edition = 'light') {
  const { ViVut } = await import('../src/index.js'), { isTTY } = process.stderr, begun = performance.now();
  let told = false;
  loading = true;
  const tts = await ViVut.load({ edition, onProgress({ loaded, total }) {
    if (!isTTY || (!told && performance.now() - begun < 500)) return;
    told = true;
    process.stderr.write(`\rViVút Pro: ${Math.round((100 * loaded) / total)}% of ${(total / 1e6).toFixed(1)} MB`);
  } });
  loading = false;
  if (told) process.stderr.write('\n');
  return tts;
}

/** What arrives at the standard input, as soon as it arrives. Windows PowerShell has its own ideas about letters. */
async function* standardInput() {
  let decoder, told = false;
  const look = (text) => {
    const lost = text.includes('\uFFFD') ? 'this text is not UTF-8, so letters are lost. Save the file as UTF-8 first.'
      : process.platform === 'win32' && /[a-z]\?[a-z]/.test(text) && 'letters seem to be missing. In Windows PowerShell, run this first: $OutputEncoding = [Text.UTF8Encoding]::new()';
    if (lost && !told) {
      told = true;
      tell(`vivut: ${lost}`);
    }
    return text;
  };
  for await (const bytes of process.stdin) {
    decoder ??= new TextDecoder({ '255,254': 'utf-16le', '254,255': 'utf-16be' }[bytes.subarray(0, 2).join()] ?? 'utf-8');
    yield look(decoder.decode(bytes, { stream: true }));
  }
  yield look(decoder?.decode() ?? '');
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
  const { values: { out, voice, mood, edition, ...rest }, positionals } = read(args);
  if (rest.help) return process.stdout.write(HELP);
  if (rest.version) return process.stdout.write(`vivut ${JSON.parse(readFileSync(new URL('../package.json', import.meta.url), 'utf8')).version}\n`);
  if (out && out !== '-' && extname(out).toLowerCase() !== '.wav') {
    throw new Usage('this command writes WAV files: choose a name that ends in .wav. For mp3, flac, ogg and opus there is the Python package: pip install "vivut[audio]"');
  }
  if (rest.phrasing === 'auto') delete rest.phrasing;
  const numbers = ['speed', 'pitch', 'phrasing', 'strength', 'pace', 'liveliness', 'seed'].map((name) => [name, number(name, rest[name])]);
  const how = Object.fromEntries([['voice', voice], ['mood', mood], ...numbers].filter(([, value]) => value !== undefined));
  const only = edition !== 'pro' && ['strength', 'pace', 'liveliness', 'seed'].find((name) => name in how);
  if (only) throw new Usage(`--${only} is only for ViVút Pro: add --edition pro`);
  const text = textOf(positionals, 'said? For example: vivut "Xin chào!"'), leave = new AbortController();
  const open = async () => (await load(edition)).stream(text, { ...how, signal: leave.signal });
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
    if (loading) process.exit(130); // a download would go on to its end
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

async function voices(args) {
  const { voices: all } = await load(read(args).values.edition);
  for (const { id, name, gender, region } of all) console.log(`${id.padEnd(12)}${name.padEnd(12)}${gender.padEnd(8)}${region}`);
  const moods = [...new Set(all.flatMap((voice) => voice.moods))];
  if (moods.length) console.log(`moods (experimental): ${moods.join(', ')}`);
}

async function normalize(args) {
  const { values: { edition }, positionals } = read(args);
  let text = textOf(positionals, 'shown? For example: vivut normalize "Giá 1,5tr/tháng"');
  if (typeof text !== 'string') {
    let all = '';
    for await (const piece of text) all += piece;
    text = all;
  }
  console.log(await (await import('../src/index.js')).normalize(text, { edition }));
}

const COMMANDS = {
  voices,
  normalize,
  async mcp(args) {
    const { values } = parseArgs({ args, options: { edition: OPTIONS.edition }, allowPositionals: true, strict: false }); // what it does not know has never mattered here
    if (values.edition === true) throw new Usage('--edition needs a value');
    const edition = values.edition || process.env.VIVUT_EDITION || 'light';
    if (!['light', 'pro'].includes(edition)) throw new Usage(`unknown edition "${edition}". Available: light, pro`);
    (await import('../node/mcp.js')).serve({ edition });
  },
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
