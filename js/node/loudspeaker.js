/**
 * Sound on the loudspeakers of this computer, with what its system has: no package, no window, no file left behind.
 *
 * Linux has programs that play samples from their standard input. Windows has SAPI, whose voice also says sound that
 * is made already, piece after piece without a gap; PowerShell leads there. macOS only plays files, so it gets one
 * after the other, cut where the speech pauses. Whoever wants something else names it in VIVUT_PLAYER: a program and
 * its arguments, which takes samples from its standard input, 16 bits, one channel, 24,000 per second.
 *
 * Every player falls silent when the program that feeds it is gone, however that ended.
 */
import { spawn } from 'node:child_process';
import { randomUUID } from 'node:crypto';
import { existsSync, rmSync, writeFileSync } from 'node:fs';
import { tmpdir } from 'node:os';
import { basename, join } from 'node:path';
import { wavOf } from '../src/audio.js';
import { pcm } from './wavfile.js';

const RATE = 24000;
const TRUST = 250; // milliseconds after which a program that has not failed is believed to play
const FIRST = 1000; // the same until something has been heard: a busy computer takes its time to fail
const DOUBT = 3000; // milliseconds in which another one takes its place if it fails after all
const AHEAD = 30; // seconds of sound that a player gets in advance

const LINUX = [
  `paplay --raw --format=s16le --channels=1 --rate=${RATE} --latency-msec=200`,
  `aplay -q -t raw -f S16_LE -c 1 -r ${RATE} -`,
  `pw-cat --playback --raw --format s16 --channels 1 --rate ${RATE} -`,
  `ffplay -nodisp -autoexit -loglevel error -f s16le -ch_layout mono -ar ${RATE} -i pipe:0`,
  `play -q -t raw -e signed -b 16 -c 1 -r ${RATE} -`,
].map((line) => line.split(' '));

/**
 * Reads pieces, each with its length before it, and queues them. A length of 0 is the end; an input that ends
 * without it means that nobody wants to hear the rest. 26 is SAPI's number for 24 kHz, 16 bits, one channel.
 * Programs that speak through SAPI take turns: while another one speaks, this one waits, and says so.
 */
const SAPI = `
$ErrorActionPreference = 'Stop'
$me = [Diagnostics.Process]::GetCurrentProcess()
$in = [Console]::OpenStandardInput()
function Fill([byte[]]$b) {
  $n = 0
  while ($n -lt $b.Length) { $k = $in.Read($b, $n, $b.Length - $n); if ($k -le 0) { $me.Kill() }; $n += $k }
}
$voice = New-Object -ComObject SAPI.SpVoice
$voice.Volume = 100
$device = $voice.AudioOutputStream
$voice.AllowAudioOutputFormatChangesOnNextSet = $false
$device.Format.Type = 26
$voice.AudioOutputStream = $device
$head = New-Object byte[] 4
$told = $false
while ($true) {
  Fill $head
  $size = [BitConverter]::ToInt32($head, 0)
  if ($size -eq 0) { break }
  $data = New-Object byte[] $size
  Fill $data
  $sound = New-Object -ComObject SAPI.SpMemoryStream
  $sound.Format.Type = 26
  $sound.SetData($data)
  $null = $voice.SpeakStream($sound, 1)
  $null = [Runtime.InteropServices.Marshal]::ReleaseComObject($sound)
  if (-not $told) {
    for ($i = 0; $i -lt 40 -and $voice.Status.RunningState -eq 0; $i++) { Start-Sleep -Milliseconds 25 }
    if ($voice.Status.RunningState -eq 0) { [Console]::Out.WriteLine('waiting') } else { [Console]::Out.WriteLine('started') }
    $told = $true
  }
}
$null = $voice.WaitUntilDone(-1)
`;

/**
 * Plays a file and removes it. Its standard input only tells whether we are still there. When we are not, nobody reads
 * what it writes to its errors, and the shell says "Terminated" there: that must not end it before the file is gone.
 */
const AFPLAY = `trap '' INT PIPE; exec 3<&0; afplay "$0" & player=$!
{ cat <&3 >/dev/null; kill $player; } 2>/dev/null & keeper=$!
wait $player 2>/dev/null; code=$?; rm -f "$0"; kill $keeper 2>/dev/null; exit $code`;

const noSound = (message) => Object.assign(new Error(message), { code: 'NO_SOUND' });
const now = () => performance.now() / 1000;
let proven = false; // the last sound was played to its end

/** Assistants start their servers with few variables, and without these two no sound server is found. */
function environment() {
  const env = { ...process.env }, home = `/run/user/${process.getuid?.()}`;
  if (process.platform === 'linux') {
    if (!env.XDG_RUNTIME_DIR && existsSync(home)) env.XDG_RUNTIME_DIR = home;
    if (!env.PULSE_SERVER && existsSync('/mnt/wslg/PulseServer')) env.PULSE_SERVER = 'unix:/mnt/wslg/PulseServer';
  }
  return env;
}

/** What all players have: `started` and `over` are promises, `write` and `end` come from each. */
class Player {
  stopped = false;
  error = null;
  waits = false; // for another program that is speaking
  #wake = () => {};

  constructor() {
    this.started = new Promise((resolve) => (this.start = resolve));
    this.over = new Promise((resolve) => (this.finish = (error) => {
      this.error ??= error ?? null;
      if (!this.stopped) proven = !this.error;
      this.start();
      this.wake();
      resolve();
    }));
  }

  /** Until something happens, or for some seconds. */
  async pause(time) {
    let timer;
    await new Promise((resolve) => {
      this.#wake = resolve;
      if (time) timer = setTimeout(resolve, 1000 * time);
    });
    clearTimeout(timer);
  }

  wake() {
    this.#wake();
  }
}

/** A program that takes samples from its standard input: the first one of several that works. */
export class Program extends Player {
  #commands;
  #framed; // every piece has its length before it, as SAPI above wants it
  #child = null;
  #kept = []; // what was sent while there are doubts, for the next program; then null
  #trusted = false;
  #ended = false;
  #reasons = [];
  #sent = 0; // seconds
  #begin = 0; // when the first of them was heard

  constructor(commands, framed = false) {
    super();
    this.#commands = [...commands];
    this.#framed = framed;
    this.#next();
  }

  #next() {
    const [name, ...args] = this.#commands.shift() ?? [];
    if (!name) return this.finish(this.#failure());
    const child = (this.#child = spawn(name, args, { windowsHide: true, env: environment(), stdio: 'pipe' }));
    let said = '', timer;
    const trust = () => {
      this.#trusted = true;
      this.#begin = now();
      this.start();
      this.wake();
    };
    const doubts = setTimeout(() => (this.#kept = null), DOUBT);
    const over = (code, error) => {
      clearTimeout(timer);
      clearTimeout(doubts);
      if (this.#child !== child) return;
      this.#child = null;
      if (this.stopped || (code === 0 && this.#ended)) return this.finish();
      if (error?.code !== 'ENOENT') this.#reasons.push(`${basename(name)}: ${said.trim().split('\n')[0].trim() || (error?.message ?? `it ended with ${code}`)}`);
      if (this.#kept) this.#next();
      else this.finish(this.#failure());
    };
    child.on('error', (error) => over(null, error));
    child.on('exit', (code) => (code === 0 || this.stopped ? over(code) : setTimeout(over, 100, code))); // its last words may still be on their way
    child.stdin.on('error', () => {}); // `exit` tells more
    child.stdin.on('drain', () => this.wake());
    child.stderr.setEncoding('utf8').on('data', (text) => (said = (said + text).slice(0, 2000)));
    if (this.#framed) {
      child.stdout.once('data', (word) => {
        this.waits = String(word).startsWith('waiting');
        trust();
      });
    } else {
      child.stdout.resume();
      timer = setTimeout(trust, proven ? TRUST : FIRST);
    }
    for (const data of this.#kept) child.stdin.write(data);
    if (this.#ended) child.stdin.end();
  }

  #failure() {
    if (this.#reasons.length) {
      return noSound(`No sound could be played (${this.#reasons.join('; ')}). Is a loudspeaker connected, and does this program run where you can hear it? Over SSH and in containers there is usually none.`);
    }
    return noSound('There is no program on this computer that plays sound. Install one of them: paplay (package pulseaudio-utils), aplay (alsa-utils), pw-cat (pipewire-bin) or ffplay (ffmpeg).');
  }

  #send(data) {
    this.#kept?.push(data);
    this.#child?.stdin.write(data);
  }

  /** Comes back when there is room for more. */
  async write(samples) {
    const data = pcm(samples);
    if (this.#framed) this.#send(new Uint8Array(Int32Array.of(data.length).buffer));
    this.#send(data);
    this.#sent += samples.length / RATE;
    while (!this.stopped && this.#child?.stdin.writableNeedDrain) await this.pause();
    // Windows takes all that it gets, so the clock has to tell when it needs more.
    for (let wait; this.#framed && !this.stopped && !this.error && (wait = this.#sent - AHEAD - (this.#trusted ? now() - this.#begin : 0)) > 0;) await this.pause(this.#trusted ? wait : 0);
    if (this.error) throw this.error;
  }

  /** Comes back when all has been heard. */
  async end() {
    if (this.#framed) this.#send(new Uint8Array(4));
    this.#ended = true;
    this.#child?.stdin.end();
    await this.over;
    if (this.error) throw this.error;
  }

  /** Silence, at once. */
  stop() {
    this.stopped = true;
    this.#child?.kill('SIGKILL');
    this.wake();
  }
}

/** One file after the other, for macOS. */
class Files extends Player {
  #waiting = []; // chunks
  #length = 0; // samples in them
  #ended = false;
  #child = null;

  constructor() {
    super();
    this.#run().then(() => this.finish(), (error) => this.finish(error));
  }

  async #run() {
    await new Promise((resolve) => setTimeout(resolve, TRUST)); // by then most texts are there as a whole
    while (!this.stopped) {
      const all = new Float32Array(this.#length);
      this.#waiting.reduce((at, chunk) => (all.set(chunk, at), at + chunk.length), 0);
      const cut = this.#ended ? all.length : pauseIn(all);
      if (cut) {
        this.#waiting = [all.subarray(cut)];
        this.#length = all.length - cut;
        this.wake();
        await this.#play(all.subarray(0, cut));
      } else if (this.#ended) return;
      else await new Promise((resolve) => setTimeout(resolve, 50));
    }
  }

  #play(samples) {
    const file = join(tmpdir(), `vivut-${randomUUID()}.wav`);
    writeFileSync(file, wavOf(samples, RATE), { mode: 0o600, flag: 'wx' });
    return new Promise((resolve, reject) => {
      const child = (this.#child = spawn('/bin/sh', ['-c', AFPLAY, file], { stdio: ['pipe', 'ignore', 'pipe'] }));
      const timer = setTimeout(this.start, proven ? TRUST : FIRST);
      let said = '';
      const over = (code, error) => {
        clearTimeout(timer);
        this.#child = null;
        child.stdin.destroy();
        rmSync(file, { force: true });
        if (this.stopped || code === 0) resolve(this.start());
        else reject(noSound(`macOS could not play the sound (${said.trim().split('\n')[0] || (error?.message ?? `afplay ended with ${code}`)}). Is a loudspeaker connected?`));
      };
      child.stdin.on('error', () => {});
      child.stderr.setEncoding('utf8').on('data', (text) => (said = (said + text).slice(0, 2000)));
      child.on('error', (error) => over(null, error));
      child.on('close', (code) => over(code));
    });
  }

  async write(samples) {
    this.#waiting.push(samples);
    this.#length += samples.length;
    while (!this.stopped && !this.error && this.#length > 10 * AHEAD * RATE) await this.pause();
    if (this.error) throw this.error;
  }

  async end() {
    this.#ended = true;
    await this.over;
    if (this.error) throw this.error;
  }

  stop() {
    this.stopped = true;
    this.#child?.stdin.destroy(); // the one who plays hears of it that way
    this.wake();
  }
}

/** The middle of the last pause in a piece of speech, or 0. */
export function pauseIn(samples) {
  const long = 0.15 * RATE;
  for (let i = samples.length - 1, quiet = 0; i > 0; i--) {
    quiet = Math.abs(samples[i]) < 0.002 ? quiet + 1 : 0;
    if (quiet >= long) return i + long / 2;
  }
  return 0;
}

function open() {
  const { VIVUT_PLAYER, SystemRoot = 'C:\\Windows' } = process.env;
  if (VIVUT_PLAYER) return new Program([[...VIVUT_PLAYER.matchAll(/"([^"]*)"|(\S+)/g)].map(([, quoted, plain]) => quoted ?? plain)]);
  if (process.platform === 'darwin') return new Files();
  if (process.platform !== 'win32') return new Program(LINUX);
  const powershell = join(SystemRoot, 'System32\\WindowsPowerShell\\v1.0\\powershell.exe');
  return new Program([[powershell, '-NoLogo', '-NoProfile', '-NonInteractive', '-InputFormat', 'None', '-Command', SAPI]], true);
}

/**
 * Say the chunks of a stream. `started` comes when the first sound begins (or with "waiting", if another program is
 * speaking and this one is next), `finished` when all has been heard or after `stop()`. Both fail if this computer
 * cannot play sound. `player` is for tests.
 */
export function play(stream, player = open()) {
  let stopped = false;
  const finished = (async () => {
    try {
      for await (const chunk of stream) {
        if (stopped) return;
        if (chunk.length) await player.write(chunk);
      }
      if (!stopped) await player.end();
    } finally {
      player.stop();
    }
  })();
  const started = player.started.then(() => {
    if (player.error) throw player.error;
    return player.waits ? 'waiting' : 'started';
  });
  started.catch(() => {});
  return {
    started,
    finished,
    stop() {
      stopped = true;
      player.stop();
      stream.stop?.();
    },
  };
}
