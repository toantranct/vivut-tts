/** Speech as a WAV file that is written while the speech is made, so that a whole book fits. */
import { link, mkdir, open, rename, rm, stat } from 'node:fs/promises';
import { dirname } from 'node:path';
import { wavOf } from '../src/audio.js';

const RATE = 24000, HEAD = 44;
const MOST = 0xffffffff - 36; // bytes of sound: a WAV file counts them with 32 bits

/** The samples of a chunk as they stand in the file. */
export const pcm = (samples) => wavOf(samples, RATE).subarray(HEAD);

/** The beginning of a file with so many bytes of sound; without a number, of one whose end nobody knows yet. */
export function headOf(bytes = MOST) {
  const head = wavOf(new Float32Array(0), RATE), view = new DataView(head.buffer);
  view.setUint32(4, 36 + bytes, true);
  view.setUint32(40, bytes, true);
  return head;
}

const REASONS = {
  EACCES: 'permission denied', EPERM: 'permission denied', EROFS: 'this disk can only be read', ENOSPC: 'the disk is full', EBUSY: 'another program is using it',
  ENOTDIR: 'a part of the path is a file and no folder', EEXIST: 'a part of the path is a file and no folder', EISDIR: 'it is a folder', ENAMETOOLONG: 'the name is too long',
  ENOENT: 'there is no such drive or folder, or the name has letters that are not allowed', EINVAL: 'the name has letters that are not allowed',
};
let parts = 0;

/**
 * Write a stream to `path`, a full path, and give the seconds. The file has its name only when it is complete;
 * whatever goes wrong before, nothing is left of it. Missing folders are made.
 */
export async function save(path, stream, { overwrite = false, onChunk } = {}) {
  const taken = () => Object.assign(new Error(`${path} exists already.`), { code: 'EXISTS' });
  const part = `${path}.${process.pid}-${++parts}.part`;
  let file = null, samples = 0;
  try {
    const there = await stat(path).catch(() => null);
    if (there?.isDirectory()) throw Object.assign(new Error(), { code: 'EISDIR' });
    if (there && !overwrite) throw taken();
    await mkdir(dirname(path), { recursive: true });
    file = await open(part, 'wx');
    await file.writeFile(headOf());
    for await (const chunk of stream) {
      samples += chunk.length;
      if (2 * samples > MOST) throw new Error('A WAV file holds 24 hours of speech at most. Divide the text.');
      await file.writeFile(pcm(chunk));
      onChunk?.(chunk);
    }
    if (!samples) throw Object.assign(new Error('There is nothing to read in the text.'), { code: 'NOTHING' });
    await file.write(headOf(2 * samples), 0, HEAD, 0);
    await file.close();
    if (!overwrite) { // somebody may have made a file of this name in the meantime
      const error = await link(part, path).then(() => null, (reason) => reason);
      if (error?.code === 'EEXIST') throw taken();
      if (error) overwrite = !(await stat(path).catch(() => null)); // a disk that knows no links
      if (error && !overwrite) throw taken();
    }
    if (overwrite) await rename(part, path);
    return samples / RATE;
  } catch (error) {
    const reason = error.syscall || error.code === 'EISDIR' ? REASONS[error.code] ?? error.message : null;
    throw reason ? Object.assign(new Error(`${path} cannot be written: ${reason}.`, { cause: error }), { code: error.code }) : error;
  } finally {
    stream.stop?.();
    await file?.close().catch(() => {});
    if (file) await rm(part, { force: true }).catch(() => {});
  }
}
