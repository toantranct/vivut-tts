/** The loops that ViVút Pro has besides those of ../kernels.js. Places and steps are counted in the same way. */
import { findKernels, round } from '../kernels.js';
import { RELAXED, SIMD } from './simd.js';

/** In JavaScript, for browsers without WebAssembly SIMD, and to check simd.js against. */
function plainKernels(F) {
  const S = new Int16Array(F.buffer), B = new Int8Array(F.buffer);
  return {
    /**
     * `whole` of ../kernels.js with weights of 8 bits: y = b + x * w, where w is `scale` of the output times a step. The
     * steps are in panels of 8 outputs, [panel][pair of inputs][8][2]; `w` counts bytes.
     */
    small(y, yStep, x, xStep, w, scale, b, rows, inputs, outputs, most, room) {
      const begin = 2 * (room + ((rows + 3) & -4));
      for (let r = 0; r < rows; r++) {
        let peak = 1e-20;
        for (let i = 0; i < inputs; i++) peak = Math.max(peak, Math.abs(F[x + r * xStep + i]));
        F[room + r] = peak / most;
        const by = Math.fround(most / peak);
        for (let i = 0; i < inputs; i++) S[begin + r * inputs + i] = round(Math.fround(F[x + r * xStep + i] * by));
      }
      for (let o = 0; o < ((outputs + 7) & -8); o++) {
        for (let r = 0; r < rows; r++) {
          let sum = 0;
          for (let i = 0; i < inputs; i++) sum += S[begin + r * inputs + i] * B[w + (o & -8) * inputs + (i & -2) * 8 + (o & 7) * 2 + (i & 1)];
          F[y + r * yStep + o] = F[b + o] + sum * Math.fround(F[room + r] * F[scale + o]);
        }
      }
    },

    /**
     * `small` with four inputs at a time: the steps are [panel][four inputs][8][4], and `sums` has for every output 8192 times
     * the sum of its steps, as whole numbers. The inputs are rounded to 8191 steps on both sides of 0. Only relaxed SIMD has this.
     */
    tiny(y, yStep, x, xStep, w, scale, sums, b, rows, inputs, outputs, room) {
      const begin = 2 * (room + ((rows + 3) & -4)), I = new Int32Array(F.buffer);
      for (let r = 0; r < rows; r++) {
        let peak = 1e-20;
        for (let i = 0; i < inputs; i++) peak = Math.max(peak, Math.abs(F[x + r * xStep + i]));
        F[room + r] = peak / 8191;
        const by = Math.fround(8191 / peak);
        for (let i = 0; i < inputs; i++) S[begin + r * inputs + i] = round(Math.fround(F[x + r * xStep + i] * by)) + 8192;
      }
      for (let o = 0; o < ((outputs + 7) & -8); o++) {
        for (let r = 0; r < rows; r++) {
          let sum = -I[sums + o];
          for (let i = 0; i < inputs; i++) sum += S[begin + r * inputs + i] * B[w + (o & -8) * inputs + (i & -4) * 8 + (o & 7) * 4 + (i & 3)];
          F[y + r * yStep + o] = F[b + o] + sum * Math.fround(F[room + r] * F[scale + o]);
        }
      }
    },

    /** `dense` of ../kernels.js for one row. */
    line(y, x, w, wStep, b, inputs, outputs) {
      for (let p = 0; p < outputs; p += 8, w += wStep) {
        for (let o = 0; o < 8; o++) {
          let sum = 0;
          for (let i = 0; i < inputs; i++) sum += F[x + i] * F[w + 8 * i + o];
          F[y + p + o] = F[b + p + o] + sum;
        }
      }
    },
  };
}

/**
 * As `findKernels` of ../kernels.js; `make` gives both kinds together. `quads`: whether `tiny` is there and faster than `small`. By
 * the number of instructions it is four times as fast on ARM, and on x64 half as fast; "relaxed:quads" and "relaxed:pairs" ask for one of them.
 */
export async function findProKernels(wish = '') {
  const found = await findKernels(wish), way = wish.split(':')[1];
  return {
    ...found,
    quads: found.kind === 'relaxed' && (way ? way === 'quads' : !found.short),
    async make(size) {
      const { F, memory, kernels } = await found.make(size);
      if (!memory) return { F, kernels: { ...kernels, ...plainKernels(F) } };
      const code = Uint8Array.from(atob(found.kind === 'relaxed' ? RELAXED : SIMD), (c) => c.charCodeAt(0));
      const { instance } = await WebAssembly.instantiate(code, { m: { m: memory } });
      return { F, kernels: { ...kernels, ...instance.exports } };
    },
  };
}
