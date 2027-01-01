/** What an assistant can ask of ViVút: the tools of mcp.js, what they take and what they give. */
import { homedir } from 'node:os';
import { extname, isAbsolute, join, normalize as tidy } from 'node:path';
import { fileURLToPath } from 'node:url';
import { Line, Speech } from './line.js';
import { save } from './wavfile.js';

const VOICES = { // the test compares them with those of the models
  light: [
    { id: 'mai-anh', name: 'Mai Anh', gender: 'female', region: 'north' }, { id: 'duc-tri', name: 'Đức Trí', gender: 'male', region: 'north' },
    { id: 'kim-thanh', name: 'Kim Thanh', gender: 'female', region: 'south' }, { id: 'adam', name: 'Adam', gender: 'male', region: 'south' },
  ],
  pro: [
    { id: 'bao-trang', name: 'Bảo Trang', gender: 'female', region: 'north' }, { id: 'tien-dat', name: 'Tiến Đạt', gender: 'male', region: 'north' },
    { id: 'kim-oanh', name: 'Kim Oanh', gender: 'female', region: 'south' }, { id: 'gia-huy', name: 'Gia Huy', gender: 'male', region: 'south' },
  ],
};
/** What the tools say about the languages. ViVút Pro, `vivut mcp --edition pro`, reads English as well. */
const LANGUAGES = {
  light: {
    read: 'Vietnamese', what: 'in Vietnamese', numbers: 'they are read the Vietnamese way',
    only: 'Only Vietnamese, with its tone marks: translate other languages first.',
  },
  pro: {
    read: 'Vietnamese or English', what: 'in Vietnamese or English, also with both in one sentence', numbers: 'they are read the Vietnamese way, in an English sentence the English way',
    only: 'Only Vietnamese, with its tone marks, and English: translate other languages first.',
  },
};
const TAGS = [
  { tag: '[nghỉ 2s]', meaning: 'a pause of exactly this length, also [nghỉ 300ms]; at most 10 seconds' },
  { tag: '[cười]', meaning: 'a laugh, also [cười nhẹ] (softly) and [cười to] (loudly)' },
  { tag: '[thở dài]', meaning: 'a sigh' }, { tag: '[hắng giọng]', meaning: 'clearing the throat' }, { tag: '[hít thở]', meaning: 'a breath' },
];
const MOST_WAITING = 20; // texts

const speed = { type: 'number', minimum: 0.5, maximum: 2, description: '1 is the natural speed (default).' };
const seconds = { type: 'number', description: 'Length of the speech.' };
const note = { type: 'string', description: 'What else you should know: the text is probably wrong, or an earlier one was not heard.' };
const takes = (properties, ...required) => ({ type: 'object', properties, required, additionalProperties: false });
const gives = (properties, ...required) => ({ type: 'object', properties, required });

/** The tools with the voices and the languages of an edition. */
export const toolsOf = (edition) => tools(VOICES[edition], LANGUAGES[edition]);

function tools(voices, { read, what, numbers, only }) {
  const text = { type: 'string', description: `What to say, ${what}. [nghỉ 1s] in it is a pause, [cười] a laugh, [thở dài] a sigh.` };
  const voice = {
    type: 'string', enum: voices.map(({ id }) => id),
    description: `Who speaks. ${voices.map(({ id, gender, region }) => `${id}: ${gender === 'male' ? 'man' : 'woman'}, ${region === 'north' ? 'North' : 'South'}`).join('; ')}. Default: ${voices[0].id}.`,
  };
  return [
    {
      name: 'speak',
      title: `Read aloud in ${read}`,
      description: `Read ${read} text aloud on the loudspeakers of this computer: an answer, a reminder, a story, how a word is pronounced. Comes back at once with the length, while the voice is `
        + `speaking; the next text waits for its turn. Write numbers, dates, units and abbreviations as usual, ${numbers}. Markdown, links, code and emoji are skipped. ${only}`,
      inputSchema: takes({
        text, voice, speed,
        wait: { type: 'boolean', description: 'true: answer only when all has been heard. For one-shot runs, where your program ends with your answer and takes the voice with it. Not for texts of more than a minute.' },
      }, 'text'),
      outputSchema: gives({
        status: { type: 'string', enum: ['speaking', 'waiting', 'heard', 'stopped'] }, seconds, estimated: { type: 'boolean', description: 'The length is an estimate, because the text is long.' },
        starts_in: { type: 'number', description: 'Seconds until it begins, if other texts come first.' }, note,
      }, 'status', 'seconds'),
      annotations: { readOnlyHint: false, destructiveHint: false, idempotentHint: false, openWorldHint: false },
    },
    {
      name: 'stop',
      title: 'Stop reading aloud',
      description: 'Silence at once: ends what speak is reading aloud and forgets the texts that wait.',
      inputSchema: takes({}),
      outputSchema: gives({ stopped: { type: 'integer', description: 'How many texts were ended.' }, note }, 'stopped'),
      annotations: { readOnlyHint: false, destructiveHint: false, idempotentHint: true, openWorldHint: false },
    },
    {
      name: 'save_speech',
      title: `${read} speech as a WAV file`,
      description: `Read ${read} text into a WAV file (24 kHz, mono) without playing it: narration for a video, an announcement, a lesson, an audio book. Long texts are fine. Gives the path, the length and, if `
        + 'asked for, when every word is said. Text is treated as in speak.',
      inputSchema: takes({
        text, path: { type: 'string', description: 'Where to write: a full path, or one that begins with ~, ending in .wav. Missing folders are made.' }, voice, speed,
        overwrite: { type: 'boolean', description: 'true: replace the file if there is one. Default: that is an error.' },
        words: { type: 'boolean', description: 'true: also give every word with its start and end in seconds, for subtitles or to time pictures. That is long for long texts.' },
      }, 'text', 'path'),
      outputSchema: gives({
        path: { type: 'string' }, seconds,
        words: { type: 'array', items: gives({ text: { type: 'string' }, start: { type: 'number' }, end: { type: 'number' } }, 'text', 'start', 'end') }, note,
      }, 'path', 'seconds'),
      annotations: { readOnlyHint: false, destructiveHint: true, idempotentHint: false, openWorldHint: false },
    },
    {
      name: 'normalize_text',
      title: 'See how a text will be read',
      description: 'Show the words in which a text will be read, without any sound: numbers, dates, units and abbreviations are written out. Use it when a reading matters or was wrong (15/3 is a date or a '
        + 'fraction), then write that place out in words before you call speak or save_speech.',
      inputSchema: takes({ text: { type: 'string', description: `${read} text.` } }, 'text'),
      outputSchema: gives({ text: { type: 'string', description: 'The text in words.' }, note }, 'text'),
      annotations: { readOnlyHint: true, openWorldHint: false },
    },
    {
      name: 'list_voices',
      title: 'Voices and tags',
      description: 'The four voices, and the tags for pauses, laughs and sighs that can stand in a text.',
      inputSchema: takes({}),
      outputSchema: gives({
        voices: { type: 'array', items: gives({ id: { type: 'string' }, name: { type: 'string' }, gender: { type: 'string' }, region: { type: 'string', description: 'Of Vietnam.' } }, 'id', 'name', 'gender', 'region') },
        tags: { type: 'array', items: gives({ tag: { type: 'string' }, meaning: { type: 'string' } }, 'tag', 'meaning') }, note,
      }, 'voices', 'tags'),
      annotations: { readOnlyHint: true, openWorldHint: false },
    },
  ];
}

export const TOOLS = toolsOf('light');

/** The arguments as the tool wants them, or an error that says what to change. Models like to send "1.2" and "true". */
export function check({ name, inputSchema: { properties, required } }, given = {}) {
  if (typeof given !== 'object' || !given || Array.isArray(given)) throw new Error(`The arguments of ${name} must be an object.`);
  const known = Object.keys(properties), args = {};
  for (let [key, value] of Object.entries(given)) {
    const wanted = properties[key]?.type;
    if (!wanted) throw new Error(`${name} has no argument "${key}". ${known.length ? `It takes ${known.join(', ')}.` : 'It takes none.'}`);
    if (value === null || value === undefined) continue;
    if (wanted === 'number' && typeof value === 'string' && value.trim() && !Number.isNaN(Number(value))) value = Number(value);
    if (wanted === 'boolean' && (value === 'true' || value === 'false')) value = value === 'true';
    if (typeof value !== wanted) throw new Error(`${key} must be a ${wanted}, not ${JSON.stringify(value).slice(0, 60)}.`);
    args[key] = value;
  }
  const missing = required.filter((key) => args[key] === undefined || (typeof args[key] === 'string' && !args[key].trim()));
  if (missing.length) throw new Error(`${name} needs ${missing.join(' and ')}.`);
  return args;
}

/** A path as assistants write it: with ~, as a file: address, or as Git Bash shows it on Windows (/c/Users/...). */
export function placeOf(path, { home = homedir(), windows = process.platform === 'win32' } = {}) {
  let place = path.trim();
  if (place.startsWith('file://')) place = fileURLToPath(place);
  if (/^~(?=[\\/]|$)/.test(place)) place = join(home, place.slice(1));
  if (windows) place = place.replace(/^\/([a-z])\//i, (_, drive) => `${drive.toUpperCase()}:/`);
  if (!isAbsolute(place)) throw new Error(`"${path}" is not a full path, and this server does not know your folder. Give the whole path, such as ${join(home, 'chao.wav')}.`);
  if (extname(place).toLowerCase() !== '.wav') throw new Error(`"${path}" does not end in .wav. Only WAV files are written; a program like ffmpeg can turn them into mp3.`);
  return tidy(place);
}

const time = (value) => (value < 90 ? `${value.toFixed(1)} seconds` : `${Math.floor(value / 60)} min ${Math.round(value % 60)} s`);
const round = (value, digits = 2) => Number(value.toFixed(digits));
const VIETNAMESE = /[ăâđêôơưàáảãạằắẳẵặầấẩẫậèéẻẽẹềếểễệìíỉĩịòóỏõọồốổỗộờớởỡợùúủũụừứửữựỳýỷỹỵ]/i;

const nothing = () => new Error('There is nothing in this text that can be read aloud: only signs, links or code.');

export class Tools {
  #edition;
  #line = new Line();
  #loading = null;
  #writing = new Set(); // promises

  constructor(edition) {
    this.#edition = edition;
    this.list = toolsOf(edition);
  }

  /** The voice, once somebody needs it. */
  #voice() {
    this.#loading ??= import('../src/index.js').then(({ ViVut }) => ViVut.load({ edition: this.#edition })).catch((error) => {
      this.#loading = null;
      throw error;
    });
    return this.#loading;
  }

  /** The result of a tool. What goes wrong is a result, too, so that the assistant reads it and can do better. */
  async call(name, given, { signal, progress } = {}) {
    try {
      const args = check(this.list.find((tool) => tool.name === name), given);
      const [said, result] = await this[name](args, { signal, progress }), note = [result.note, this.#correction(signal)].filter(Boolean).join(' ');
      return { content: [{ type: 'text', text: note ? `${said} Note: ${note}` : said }], structuredContent: note ? { ...result, note } : result };
    } catch (error) {
      const hint = error.code === 'NO_SOUND' ? 'save_speech writes a WAV file instead.' : error.code === 'EXISTS' ? 'Set overwrite to true if it may be replaced, or choose another name.' : '';
      const said = [error.code === 'NOTHING' ? nothing().message : error.message, hint, this.#correction(signal, error)].filter(Boolean).join(' ');
      return { content: [{ type: 'text', text: said }], isError: true };
    }
  }

  /** The assistant cannot hear that it has sent something else than Vietnamese. */
  #doubts(text) {
    if (this.#edition === 'pro' || VIETNAMESE.test(text.normalize('NFC')) || text.trim().split(/\s+/).length < 8) return {};
    return { note: 'This text has no Vietnamese tone marks. ViVút only reads Vietnamese, written with its marks, so this sounds wrong.' };
  }

  /** The assistant was told that a text can be heard, and then it could not: its next answer has to say so. */
  #correction(signal, now) {
    const { failed } = this.#line;
    if (!failed || signal?.aborted) return '';
    this.#line.failed = null;
    const texts = failed.texts === 1 ? 'An earlier text was not heard' : `${failed.texts} earlier texts were not heard`;
    return failed.error.message === now?.message ? `${texts} either.` : `${texts}: ${failed.error.message}`;
  }

  async speak({ text, wait, ...how }, { signal, progress }) {
    if (this.#line.size >= MOST_WAITING) throw new Error(`${MOST_WAITING} texts are waiting to be read already. Call stop to forget them, or wait until some have been heard.`);
    const speech = new Speech(text, async () => (await this.#voice()).stream([text], how));
    this.#line.add(speech);
    signal?.addEventListener('abort', () => this.#line.drop(speech));
    await speech.measured(0.4);
    if (speech.complete && !speech.error && !speech.stopped && !speech.seconds) {
      this.#line.drop(speech);
      throw nothing();
    }
    const before = this.#line.before(speech);
    if (before < 1) await speech.begun(5);
    if (wait) {
      const pulse = progress && setInterval(() => progress(round(speech.length - speech.left, 1), round(speech.length, 1), 'speaking'), 5000);
      await speech.heard();
      clearInterval(pulse);
    }
    if (speech.error) throw speech.error;
    const result = { seconds: round(speech.length, 1), ...(!speech.complete && { estimated: true }), ...this.#doubts(text) }, long = `${speech.complete ? '' : 'about '}${time(speech.length)}`;
    if (speech.stopped) return ['It was stopped.', { status: 'stopped', ...result }];
    if (speech.over) return [`It has been read aloud: ${long}.`, { status: 'heard', ...result }];
    speech.promised = true;
    if (before >= 1) return [`It waits for what is being read now: it begins in about ${time(before)} and takes ${long}.`, { status: 'waiting', starts_in: round(before, 1), ...result }];
    if (speech.behind) return [`Another program is speaking on this computer. This text comes right after it: ${long}.`, { status: 'waiting', ...result }];
    return [`The voice is speaking: ${long}.`, { status: 'speaking', ...result }];
  }

  async stop() {
    const stopped = this.#line.stop();
    return [stopped ? `Silence. ${stopped === 1 ? 'One text was ended.' : `${stopped} texts were ended.`}` : 'Nothing was being read aloud.', { stopped }];
  }

  async save_speech({ text, path, overwrite = false, words: wanted, ...how }, { signal, progress }) {
    const place = placeOf(path), words = [], stream = (await this.#voice()).stream([text], { ...how, signal });
    let made = 0, last = performance.now();
    const writing = save(place, stream, {
      overwrite,
      onChunk(chunk) {
        made += chunk.length / 24000;
        if (wanted) words.push(...chunk.words);
        if (progress && performance.now() - last > 1000) {
          last = performance.now();
          progress(round(made, 1), undefined, `${time(made)} of speech so far`);
        }
      },
    });
    this.#writing.add(writing);
    try {
      const length = round(await writing), list = words.map((word) => ({ text: word.text, start: round(word.start), end: round(word.end) }));
      const said = `${place}: ${time(length)} of speech.${wanted ? ` Words with start and end in seconds: ${list.map((word) => `${word.text} ${word.start}-${word.end}`).join(', ')}.` : ''}`;
      return [said, { path: place, seconds: length, ...(wanted && { words: list }), ...this.#doubts(text) }];
    } finally {
      this.#writing.delete(writing);
    }
  }

  async normalize_text({ text }) {
    const { normalize } = await import('../src/index.js'), words = await normalize(text, { edition: this.#edition });
    return [words, { text: words }];
  }

  async list_voices() {
    const voices = VOICES[this.#edition], who = voices.map((one) => `${one.id} (${one.name}): ${one.gender}, ${one.region} of Vietnam`).join('\n'), tags = TAGS.map(({ tag, meaning }) => `${tag}: ${meaning}`).join('\n');
    return [`Voices:\n${who}\n\nTags in a text:\n${tags}`, { voices, tags: TAGS }];
  }

  /** Nobody listens any more. Comes back when files that were being written are gone. */
  async end() {
    this.#line.stop();
    await Promise.allSettled(this.#writing);
  }
}
