/**
 * The loops that take the time of the engine. Places and steps are counted in 32-bit floats of one
 * memory; a row is a frame or a token, and a step leads from one row to the next.
 */
import { signal, spectrum } from './fft.js';
import { RELAXED, SIMD } from './simd.js';

const WINDOW = 512, HOP = 300, TAIL = WINDOW - HOP, BINS = WINDOW / 2 + 1, ROOM = 264; // of the sound, see engine.js

/** What `spectrum` and `signal` need in the memory: room for `size` numbers, of which these are the first. */
export const FFT = {
  size: 2736,
  /** Cosines and sines: for each of three stages those of 1, 2 and 3 times an angle, then for the split into 257 bins. */
  tables() {
    const turns = (n, angle) => [Math.cos, Math.sin].flatMap((f) => Array.from({ length: n }, (_, k) => (k < 257 ? f(-2 * Math.PI * angle(k)) : 0)));
    const stages = [[256, 1], [64, 4], [16, 16]].flatMap(([n, s]) => [1, 2, 3].flatMap((j) => turns(64, (k) => (j * Math.floor(k / s)) / n)));
    return Float32Array.from([...stages, ...turns(264, (k) => k / 512)]);
  },
};

const clamp = (x, low, high) => (x < low ? low : x > high ? high : x);

/** e^x, but 0 below -50 and no more than e^50: tiny numbers would make some processors slow. */
const exp = (x) => (x > -50 ? Math.exp(x < 50 ? x : 50) : 0);

/** In JavaScript, for browsers without WebAssembly SIMD, and to check simd.js against. */
function plainKernels(F) {
  return {
    /**
     * y = b + x * w. The weights are panels of 8 outputs, [panel][input][8], `wStep` apart. All 8
     * outputs of the last panel are written, so rows of y have room for a multiple of 8.
     */
    dense(y, yStep, x, xStep, w, wStep, b, bStep, rows, inputs, outputs) {
      for (let p = 0; p < outputs; p += 8, w += wStep) {
        for (let r = 0; r < rows; r++) {
          const from = b + r * bStep + p, to = y + r * yStep + p;
          let a = F[from], c = F[from + 1], d = F[from + 2], e = F[from + 3];
          let f = F[from + 4], g = F[from + 5], h = F[from + 6], k = F[from + 7];
          for (let i = x + r * xStep, end = i + inputs, v = w; i < end; i++, v += 8) {
            const t = F[i];
            a += t * F[v]; c += t * F[v + 1]; d += t * F[v + 2]; e += t * F[v + 3];
            f += t * F[v + 4]; g += t * F[v + 5]; h += t * F[v + 6]; k += t * F[v + 7];
          }
          F[to] = a; F[to + 1] = c; F[to + 2] = d; F[to + 3] = e;
          F[to + 4] = f; F[to + 5] = g; F[to + 6] = h; F[to + 7] = k;
        }
      }
    },

    /** y = (x + more, moved and scaled to mean 0 and variance 1) * scale + shift. */
    norm(y, yStep, x, xStep, more, scale, shift, rows, n) {
      for (let r = 0; r < rows; r++, y += yStep, x += xStep) {
        let mean = 0, power = 0;
        for (let i = 0; i < n; i++) mean += F[y + i] = F[x + i] + F[more + i];
        mean /= n;
        for (let i = 0; i < n; i++) power += (F[y + i] - mean) ** 2;
        const by = 1 / Math.sqrt(power / n + 1e-5);
        for (let i = 0; i < n; i++) F[y + i] = (F[y + i] - mean) * by * F[scale + i] + F[shift + i];
      }
    },

    /** y += x. */
    add(y, yStep, x, xStep, rows, n) {
      for (let r = 0; r < rows; r++, y += yStep, x += xStep) {
        for (let i = 0; i < n; i++) F[y + i] += F[x + i];
      }
    },

    /** x = silu(x), times the values that are `other` further on if that is not 0. */
    silu(x, xStep, other, rows, n) {
      for (let r = 0; r < rows; r++, x += xStep) {
        for (let i = x; i < x + n; i++) {
          const t = F[i] / (1 + exp(-F[i]));
          F[i] = other ? t * F[i + other] : t;
        }
      }
    },

    /**
     * Products of vectors with `size` numbers -> attention weights that add up to 1. There are `few`
     * of them at t and `n` at s, a multiple of 4; of the latter only those from `first` to `last` count. All
     * others up to a multiple of 4 become 0.
     */
    softmax(s, first, last, n, t, few, size) {
      const by = 1 / Math.sqrt(size), parts = [[t, t + few], [s + first, s + last]];
      let most = -Infinity, sum = 0;
      for (const [from, to] of parts) for (let i = from; i < to; i++) if (F[i] > most) most = F[i];
      for (const [from, to] of parts) for (let i = from; i < to; i++) sum += F[i] = exp((F[i] - most) * by);
      for (const [from, to] of parts) for (let i = from; i < to; i++) F[i] /= sum;
      F.fill(0, t + few, t + ((few + 3) & -4));
      F.fill(0, s, s + first);
      F.fill(0, s + last, s + n);
    },

    /** z = y without what is like `own` in it, whose length does not matter. */
    without(z, zStep, y, yStep, own, ownStep, rows, n) {
      for (let r = 0; r < rows; r++, z += zStep, y += yStep, own += ownStep) {
        let both = 0, size = 0;
        for (let i = 0; i < n; i++) {
          both += F[y + i] * F[own + i];
          size += F[own + i] * F[own + i];
        }
        const by = both / (Math.sqrt(size) + 1e-6) ** 2;
        for (let i = 0; i < n; i++) F[z + i] = F[y + i] - by * F[own + i];
      }
    },

    /**
     * Query, key and value of a row, for one head after the other: `g` has [query, key, value][head][number]. The
     * first two are turned by the angles of the row, whose cosines and sines are at `turn`, `half` of each. The
     * query goes to `query`, the value to `own`, and key and value into the memory of `room` rows, where the keys
     * are [head][8 rows][number][row] and the values [head][8 numbers][row][number].
     */
    remember(g, dim, query, own, keys, values, room, turn, heads, half) {
      const head = 2 * half, wide = (head + 7) & -8;
      for (let j = 0; j < heads; j++, g += head, query += head, own += head, keys += room * head, values += room * wide) {
        for (let i = 0; i < half; i++) {
          const c = F[turn + i], s = F[turn + half + i];
          const a = F[g + i], b = F[g + half + i], d = F[g + dim + i], e = F[g + dim + half + i];
          F[query + i] = a * c - b * s;
          F[query + half + i] = a * s + b * c;
          F[keys + i * 8] = d * c - e * s;
          F[keys + (half + i) * 8] = d * s + e * c;
        }
        for (let i = 0; i < head; i++) F[values + (i & -8) * room + (i & 7)] = F[own + i] = F[g + 2 * dim + i];
      }
    },

    /** `n` numbers, up to the next multiple of 8, also to a place that is a little before the first. */
    copy(to, from, n) {
      F.copyWithin(to, from, from + ((n + 7) & -8));
    },

    /** x = x times the share of the normal distribution that is below x. */
    gelu(x, xStep, rows, n) {
      for (let r = 0; r < rows; r++, x += xStep) {
        for (let i = x; i < x + n; i++) {
          const size = Math.abs(F[i]), z = size * Math.SQRT1_2, t = 1 / (1 + z / 2);
          const above = t * Math.exp(-z * z - 1.26551223 + t * (1.00002368 + t * (0.37409196 + t * (0.09678418 + t * (-0.18628806 +
            t * (0.27886807 + t * (-1.13520398 + t * (1.48851587 + t * (-0.82215223 + t * 0.17087277)))))))));
          F[i] = Math.max(F[i], 0) - (size * above) / 2;
        }
      }
    },

    /** The spectrum of 512 samples: 257 bins at re and im, each with room for 264. `t` is room for FFT. */
    spectrum(t, x, re, im) {
      spectrum(F.subarray(x, x + WINDOW), F.subarray(re, re + BINS), F.subarray(im, im + BINS));
    },

    /** The 512 samples of a spectrum. What is imaginary in its first and its last bin becomes 0. */
    signal(t, re, im, x) {
      F[im] = F[im + BINS - 1] = 0;
      signal(F.subarray(re, re + BINS), F.subarray(im, im + BINS), F.subarray(x, x + WINDOW));
    },

    /**
     * The spectrum of the pulses at re and im becomes that of the frame. `raw` has 4 parts of 257 numbers of the
     * network, `env` the logarithm of the envelope and its phase, `noisy` the share of noise; the spectra `noise` and
     * `creak` have their imaginary part 264 further on.
     */
    shape(re, im, raw, env, noisy, noise, creak, open, creaky, voiced, phase) {
      for (let b = 0; b < BINS; b++) {
        const size = Math.exp(clamp(4 * F[env + b], -12, 6)) * open, angle = F[env + BINS + b] * phase;
        const c = Math.cos(angle), s = Math.sin(angle), a = 1 + F[raw + b], d = F[raw + BINS + b];
        const gainRe = size * (a * c - d * s), gainIm = size * (a * s + d * c);
        const by = size * (1 - voiced * (1 - clamp(F[noisy + b], 0.03, 1))) * Math.exp(clamp(F[raw + 2 * BINS + b], -4, 3));
        const x = F[re + b] + creaky * F[creak + b], y = F[im + b] + creaky * F[creak + ROOM + b];
        F[re + b] = x * gainRe - y * gainIm + F[noise + b] * by;
        F[im + b] = x * gainIm + y * gainRe + F[noise + ROOM + b] * by;
      }
    },

    /** A frame is added to the end of the last one: 300 samples are ready at `out`, the rest is the next `tail`. */
    lap(frame, window, tail, out) {
      for (let n = 0; n < HOP; n++) F[out + n] = clamp(n < TAIL ? F[frame + n] * F[window + n] + F[tail + n] : F[frame + n], -0.99, 0.99);
      for (let n = 0; n < TAIL; n++) F[tail + n] = F[frame + HOP + n] * F[window + HOP + n];
    },

    /**
     * `n` samples of the pulses, times the window; up to 3 more are written. See Vocoder.chirp, which writes what
     * is at `p`, in 64-bit numbers: four samples go through the loop together.
     */
    chirp(out, window, p, n) {
      const P = new Float64Array(F.buffer, 8 * p, 43), [r, r2, high, higher, gain, twice, below] = P.subarray(36);
      const turn = (at, re, im) => { // [4 real, 4 imaginary parts] times that
        for (let i = at; i < at + 4; i++) {
          const a = P[i], b = P[i + 4], c = P[re < 0 ? i - re : re], d = P[re < 0 ? i - re + 4 : im];
          P[i] = a * c - b * d;
          P[i + 4] = a * d + b * c;
        }
      };
      for (let k = 0; k < n; k += 4) {
        for (let i = 0; i < 4; i++) {
          const both = P[i] * P[16 + i] - P[4 + i] * P[20 + i], sum = r * P[i] - r2 - high * both + higher * P[16 + i];
          F[out + k + i] = Math.fround((sum / (below - twice * P[i])) * gain) * F[window + k + i];
        }
        turn(0, -8); // the angle by its step, and the step by what it changes
        turn(8, 32, 33);
        turn(16, -8);
        turn(24, 34, 35);
      }
    },

    /** Every channel by itself: y = b + the sum of 7 rows of x, `far` apart, times 7 rows of w. */
    conv(y, yStep, x, xStep, far, w, wStep, b, rows, n) {
      for (let r = 0; r < rows; r++, y += yStep, x += xStep) {
        for (let i = 0; i < n; i++) {
          let sum = F[b + i];
          for (let k = 0, at = x + i, v = w + i; k < 7; k++, at += far, v += wStep) sum += F[at] * F[v];
          F[y + i] = sum;
        }
      }
    },
  };
}

/**
 * Memory for `size` floats, and kernels for it: "relaxed" and "simd" are WebAssembly, "plain" is the
 * code above. Without a wish the first of them that works is taken. `compiled` are those of simd.js as
 * a WebAssembly.Module, for places that do not compile any.
 */
export async function makeKernels(size, wish, compiled) {
  for (const [kind, code] of compiled ? [['simd', '']] : [['relaxed', RELAXED], ['simd', SIMD]]) {
    if (wish && wish !== kind) continue;
    try {
      const memory = new WebAssembly.Memory({ initial: Math.ceil((4 * size) / 65536) }), imports = { m: { m: memory } };
      const { exports } = compiled ? await WebAssembly.instantiate(compiled, imports)
        : (await WebAssembly.instantiate(Uint8Array.from(atob(code), (c) => c.charCodeAt(0)), imports)).instance;
      const F = new Float32Array(memory.buffer), plain = plainKernels(F);
      // Four numbers at a time. A model whose sizes do not allow that is rather slow than wrong.
      const fours = (name) => (...args) => (args.at(-1) % 4 ? plain : exports)[name](...args);
      const some = ['norm', 'add', 'silu', 'gelu', 'conv', 'without', 'remember'];
      return { kind, F, kernels: { ...exports, ...Object.fromEntries(some.map((name) => [name, fours(name)])) } };
    } catch (error) {
      if (wish) throw error;
    }
  }
  const F = new Float32Array(size);
  return { kind: 'plain', F, kernels: plainKernels(F) };
}
