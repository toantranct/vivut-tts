/**
 * The reader: a network that decides how a sentence is read. src/chotu_tts/models/reader.py of the laboratory is the same in
 * PyTorch.
 *
 * An encoder sees all units of a sentence at once (`encode`). A decoder then goes from one to the next (`draw`) and draws how
 * many frames it lasts and up to POINTS points of its pitch, in semitones from the middle of the voice. It knows all that it
 * has drawn before, so a reading is one that a person could give and not the mean of many. Uniform random numbers decide:
 * the same numbers give the same reading.
 */
import { Part } from '../engine.js';
import { BOUNDARY, LEAST_PAUSE, VOICED } from './units.js';

const POINTS = 6; // of the pitch of a unit, each the mean of an equal part of it
const HISTORY = 4; // points before that a point is drawn from
const LENGTHS = 128; // of a unit in frames: 0 to 127
const TRIES = 16; // for a pause that has to be there
const ROWS = 32; // that go through a layer together

const up8 = (n) => (n + 7) & -8, up4 = (n) => (n + 3) & -4;
const clamp = (x, low, high) => (x < low ? low : x > high ? high : x);

/** A layer of a transformer with rotary positions, whose rows go through it in one order or another. */
const block = (plan, name, room) => ({
  before: plan.norm(`${name}.n1`), qkv: plan.layer(ROWS, `${name}.qkv`), out: plan.layer(ROWS, `${name}.o`),
  between: plan.norm(`${name}.n2`), up: plan.layer(ROWS, `${name}.up`), down: plan.layer(ROWS, `${name}.down`), ...room,
});

export class Reader extends Part {
  /** `plan` is a ProPlan of engine.js, `most` the largest number of units. */
  constructor(plan, info, most) {
    super();
    const { d, h: heads, enc, dec, mix, head, buckets, wdim, draw } = info, table = (name) => plan.tensor(`reader.${name}`);
    const size = d / heads, room = (this.room = up8(most));
    if (d % 8 || size % 8) throw new Error(`The reader has ${heads} heads for ${d} numbers: its loops take 8 numbers at a time.`);
    Object.assign(this, { d, heads, size, mix, head, most, limits: draw, noise: 1 + POINTS * (mix + 1), buckets, wdim });

    const rows = (name) => plan.rows(`reader.${name}`, table(name).shape[0]);
    [this.token, this.tone, this.role, this.first, this.voice, this.voiceOfRows] = ['tok', 'tone', 'role', 'start', 'voice', 'v2'].map((name) => rows(`${name}.weight`));
    this.start = plan.rows('reader.first');
    this.knob = table('knob.weight').data;
    if (buckets) {
      const { steps, scale, data } = table('words.weight');
      this.table = steps ? { steps: steps.slice(), scale } : { steps: data, scale: null }; // a copy, so that nobody needs the file any more
      this.intoWord = plan.panels(table('word_in.weight').data, wdim);
      this.word = plan.room(wdim);
      this.wordSum = plan.room(d);
    }
    this.zero = plan.room(Math.max(d, room));

    // The encoder: one memory for the keys and values of all its layers, [head][8 rows][number][row] and [head][8 numbers][row][number].
    this.encoder = Array.from({ length: enc }, (_, i) => block(plan, `reader.enc.${i}`, { keys: 0, values: 0 }));
    const keys = plan.room(room * d), values = plan.room(room * d);
    for (const layer of this.encoder) Object.assign(layer, { keys, values });
    this.after = plan.norm('reader.en');
    this.rows = plan.room((most + 4) * d); // where units go in, and what the decoder gets comes out
    this.query = plan.room((most + 4) * d);
    this.t = plan.room(ROWS * d);
    this.z = plan.room(ROWS * d);
    this.own = plan.room(d);
    this.g = plan.room(ROWS * 4 * d);
    this.scores = plan.room(4 * room);
    this.few = plan.room(4); // the kernel `softmax` has another place, which stays empty

    // The decoder remembers the keys and values of all units before.
    this.decoder = Array.from({ length: dec }, (_, i) => block(plan, `reader.dec.${i}`, { keys: plan.room(room * d), values: plan.room(room * d) }));
    this.afterAll = plan.norm('reader.dn');
    this.x = plan.room(d);
    this.said = plan.room(d); // what the decoder is told of the unit before

    // The heads. Both have a first layer that reads the same row: one product.
    const matrix = (name) => ({ data: table(`${name}.weight`).data, bias: table(`${name}.bias`).data });
    const length = matrix('hd.0'), pitch = matrix('hf.0'), wide = pitch.data.length / head, past = matrix('past'), lasts = table('dur.weight').data;
    const joined = new Float32Array(2 * head * d);
    joined.set(length.data);
    for (let o = 0; o < head; o++) joined.set(pitch.data.subarray(o * wide, o * wide + d), (head + o) * d);
    this.both = plan.panels(joined, d);
    this.bothBias = plan.numbers([...length.bias, ...pitch.bias]);
    this.hidden = plan.room(2 * up8(head));
    this.lengthHead = plan.linear('reader.hd.2');
    this.likely = plan.room(LENGTHS);
    this.share = new Float64Array(LENGTHS);
    this.sorted = new Float64Array(LENGTHS);

    // What the length, the place of a point and the points before add to the first layer of the pitch. All of that is a sum.
    const { data: byUnit, shape: [, few] } = table('dur2.weight'), weight = (o, i) => pitch.data[o * wide + d + i], at = few + 2 * HISTORY;
    this.byLength = plan.numbers(Array.from({ length: LENGTHS * head }, (_, k) => {
      const n = Math.floor(k / head), o = k % head;
      let sum = (Math.min(n, POINTS) / POINTS) * weight(o, at + 2);
      for (let i = 0; i < few; i++) sum += byUnit[n * few + i] * weight(o, i);
      return sum;
    }));
    this.byPlace = plan.numbers(Array.from({ length: (POINTS + 1) * POINTS * head }, (_, k) => { // [points of the unit][point][head]
      const o = k % head, j = Math.floor(k / head) % POINTS, n = Math.floor(k / head / POINTS) || 1;
      return (j / n) * weight(o, at) + ((n - j) / POINTS) * weight(o, at + 1) + weight(o, at + 3 + j);
    }));
    const byRecent = new Float32Array(head * HISTORY); // each point in sixths, and how far it is from the last one
    for (let o = 0; o < head; o++) {
      for (let i = 0; i < HISTORY; i++) {
        byRecent[o * HISTORY + i] += weight(o, few + i) / 6 + weight(o, few + HISTORY + i);
        byRecent[o * HISTORY + HISTORY - 1] -= weight(o, few + HISTORY + i);
      }
    }
    this.recent = plan.panels(byRecent, HISTORY);
    this.points = plan.room(POINTS); // or fewer
    this.a = plan.room(head);
    this.b = plan.room(head);
    this.pitchHeads = [plan.linear('reader.hf.2'), plan.linear('reader.hf.4')];
    this.mixture = plan.room(this.pitchHeads[1].outputs);

    // What the decoder is told of a unit: its length, its pitch and how many points that has.
    const inputs = 2 * POINTS + 1;
    this.told = plan.numbers(lasts.map((x, k) => x + past.bias[k % d]));
    this.toldPitch = plan.panels(Float32Array.from({ length: d * POINTS }, (_, k) => past.data[Math.floor(k / POINTS) * inputs + (k % POINTS)] / 6), POINTS);
    this.toldPoints = plan.numbers(Array.from({ length: (POINTS + 1) * d }, (_, k) => {
      const n = Math.floor(k / d), o = k % d;
      let sum = (n / POINTS) * past.data[o * inputs + inputs - 1];
      for (let j = 0; j < n; j++) sum += past.data[o * inputs + POINTS + j];
      return sum;
    }));

    const half = size / 2, speeds = Array.from({ length: half }, (_, i) => Math.fround(1 / Math.pow(10000, i / half)));
    this.turn = plan.numbers(Array.from({ length: room * size }, (_, k) => { // [unit][cosines, sines]
      const angle = Math.floor(k / size) * speeds[k % half];
      return k % size < half ? Math.cos(angle) : Math.sin(angle);
    }));
  }

  /** A new sentence. */
  begin() {
    this.F.fill(0, this.said, this.said + this.d);
    this.before = Array(HISTORY).fill(0); // the last points of the pitch
    this.done = 0; // units that have been drawn
  }

  /**
   * Look at all `units` of a sentence, or at those that are known by now. `rowsOf(word)` gives the two rows of a word in the
   * table, [0, 0] if nobody knows it. `knobs`: how much more or less is wanted of everything that the reader can be asked for,
   * in standard deviations of the voice; 0 leaves it to the reader.
   */
  encode(units, rowsOf, voice, knobs) {
    const { F, k, d, rows, zero } = this, n = units.token.length;
    if (n > this.most) throw new Error(`The reader takes ${this.most} units at a time, not ${n}.`);
    for (let i = 0, word = -1; i < n; i++) {
      const to = rows + i * d;
      k.copy(to, this.token + units.token[i] * d, d);
      for (const from of [this.tone + units.tone[i] * d, this.role + units.role[i] * d, this.first + units.first[i] * d, this.voice + voice * d]) k.add(to, 0, from, 0, 1, d);
      if (!this.table || units.word[i] < 0) continue;
      if (units.word[i] !== word) this.look(...rowsOf((word = units.word[i])));
      k.add(to, 0, this.wordSum, 0, 1, d);
    }
    for (const layer of this.encoder) this.both8(layer, n);
    k.norm(rows, d, rows, d, zero, ...this.after, up4(n), d);
    // What the decoder adds to every row.
    const lead = this.x;
    k.copy(lead, this.voiceOfRows + voice * d, d);
    const many = this.knob.length / d; // for every knob how far it is turned, and then whether it is
    knobs.forEach((x, j) => {
      if (x) for (let i = 0; i < d; i++) F[lead + i] += x * this.knob[i * many + j] + this.knob[i * many + many / 2 + j];
    });
    for (let i = 0; i < n; i++) k.add(rows + i * d, 0, lead, 0, 1, d);
    k.add(rows, 0, this.start, 0, 1, d);
  }

  /** What a word is worth, from two rows of the table. */
  look(one, other) {
    const { F, k, wdim, word, table: { steps, scale } } = this;
    for (let i = 0; i < wdim; i++) {
      F[word + i] = one ? steps[one * wdim + i] * (scale?.[one] ?? 1) + steps[other * wdim + i] * (scale?.[other] ?? 1) : 0;
    }
    k.line(this.wordSum, word, this.intoWord, 8 * wdim, this.zero, wdim, this.d);
  }

  /** `n` rows through a layer of the encoder, in which each sees all others. */
  both8(layer, n) {
    const { F, k, d, heads, size, room, rows, query, t, z, g, own, zero, scores, few, turn } = this, some = up8(n);
    for (let r = 0; r < n; r += ROWS) {
      const m = Math.min(ROWS, n - r);
      k.norm(t, d, rows + r * d, d, zero, ...layer.before, up4(m), d);
      this.apply(layer.qkv, g, 3 * d, t, d, up4(m));
      for (let i = r; i < r + m; i++) {
        k.remember(g + (i - r) * 3 * d, d, query + i * d, own, layer.keys + (i & -8) * size + (i & 7), layer.values + i * 8, room, turn + i * size, heads, size / 2);
      }
    }
    for (let r = 0; r < n; r += ROWS) {
      const m = Math.min(ROWS, n - r), x = rows + r * d;
      for (let i = 0; i < m; i += 4) {
        for (let j = 0; j < heads; j++) {
          k.dense(scores, room, query + (r + i) * d + j * size, d, layer.keys + j * room * size, 8 * size, zero, 0, 4, size, some);
          for (let q = 0; q < Math.min(4, m - i); q++) k.softmax(scores + q * room, 0, n, some, few, 0, size);
          k.dense(z + i * d + j * size, d, scores, room, layer.values + j * room * size, 8 * room, zero, 0, 4, some, size);
        }
      }
      this.finish(layer, x, z, m);
    }
  }

  /** What follows the attention, whose result for `m` rows is at z. */
  finish({ out, between, up, down }, x, z, m) {
    const { k, d, t, g, zero } = this, some = m === 1 ? 1 : up4(m);
    this.apply(out, t, d, z, d, some);
    k.add(x, d, t, d, m, d);
    k.norm(t, d, x, d, zero, ...between, some, d);
    this.apply(up, g, 4 * d, t, d, some);
    k.silu(g, 4 * d, 2 * d, some, 2 * d);
    this.apply(down, t, d, g, 4 * d, some);
    k.add(x, d, t, d, m, d);
  }

  /** The next unit goes through the decoder: what the heads need of it is at `hidden`. */
  step() {
    const { k, d, heads, size, room, x, t, z, g, own, zero, scores, few, turn, query, done: i } = this, some = up8(i + 1);
    k.copy(x, this.rows + i * d, d);
    k.add(x, 0, this.said, 0, 1, d);
    for (const layer of this.decoder) {
      k.norm(t, 0, x, 0, zero, ...layer.before, 1, d);
      this.apply(layer.qkv, g, 0, t, 0, 1);
      k.remember(g, d, query, own, layer.keys + (i & -8) * size + (i & 7), layer.values + i * 8, room, turn + i * size, heads, size / 2);
      for (let j = 0; j < heads; j++) {
        k.line(scores, query + j * size, layer.keys + j * room * size, 8 * size, zero, size, some);
        k.softmax(scores, 0, i + 1, some, few, 0, size);
        k.line(z + j * size, scores, layer.values + j * room * size, 8 * room, zero, some, size);
      }
      this.finish(layer, x, z, 1);
    }
    k.norm(t, 0, x, 0, zero, ...this.afterAll, 1, d);
    k.line(this.hidden, t, this.both, 8 * d, this.bothBias, d, 2 * this.head);
  }

  /**
   * Draw the next unit, of this kind, with `noise` random numbers from 0 to 1 that begin at `luck[at]`: one for the length, then
   * for every point one for each part of the mixture and one for the place in it. Gives its length and the points of its pitch.
   * `pause`: a boundary is none, whatever is drawn (false), or has to be one (true): then no length is too rare, and one that is
   * too short is drawn again with luck that favours longer ones.
   */
  draw(kind, luck, at, pause) {
    const { F, k, d, head, hidden, said, told, limits: { top, least } } = this;
    this.step();
    k.silu(hidden, 0, 0, 1, head);
    k.line(this.likely, hidden, this.lengthHead.w, 8 * head, this.lengthHead.b, head, LENGTHS);
    let length = pause === false ? 0 : this.length(kind, luck[at], pause ? 1 : top, pause ? 0 : least);
    for (let i = 1, x = luck[at]; pause && length < LEAST_PAUSE && i < TRIES; i++) length = this.length(kind, (x = Math.fround((1 + x) / 2)), 1, 0);
    if (pause) length = Math.max(length, LEAST_PAUSE);
    const n = kind === VOICED ? Math.min(length, POINTS) : 0, points = n ? this.pitch(length, n, luck, at + 1) : [];
    // The next unit is told of this one.
    k.copy(said, told + length * d, d);
    if (n) {
      k.add(said, 0, this.toldPoints + n * d, 0, 1, d);
      for (let j = 0; j < POINTS; j++) F[this.points + j] = points[j] ?? 0;
      k.line(said, this.points, this.toldPitch, 8 * POINTS, said, POINTS, d);
    }
    this.done++;
    return { length, points };
  }

  /** One of the likeliest lengths that together have the share `top`; 0 for a boundary if a pause is less likely than `least`. */
  length(kind, luck, top, least) {
    const { F, likely, share, sorted, limits: { length: warm } } = this, from = kind === BOUNDARY ? 0 : 1; // only a boundary can have no length
    let most = -Infinity, sum = 0;
    for (let i = from; i < LENGTHS; i++) most = Math.max(most, F[likely + i]);
    for (let i = 0; i < LENGTHS; i++) sum += share[i] = i < from ? 0 : Math.exp((F[likely + i] - most) / warm);
    for (let i = 0; i < LENGTHS; i++) share[i] /= sum;
    if (share[0] > 1 - least) return 0;
    sorted.set(share);
    sorted.sort();
    let i = LENGTHS - 1, total = sorted[i];
    while (total < top && i > 0) total += sorted[--i];
    const smallest = sorted[i];
    // From short to long, so that a little more or less luck changes the length only a little.
    total = 0;
    for (const x of share) if (x >= smallest) total += x;
    let before = 0;
    for (let n = 0; n < LENGTHS; n++) {
      if (share[n] >= smallest) before += share[n];
      if (before > luck * total) return n;
    }
    return 0;
  }

  /** `n` points, one after the other: each comes from one part of a mixture of logistics. */
  pitch(length, n, luck, at) {
    const { F, k, head, hidden, a, b, mix, mixture, points, before, byPlace, limits: { pitch: warmth, least, cut, low, high } } = this;
    const [middleLayer, last] = this.pitchHeads, warm = Math.sqrt(Math.max(warmth, 0.3)), base = hidden + head, share = Array(mix), out = [];
    k.add(base, 0, this.byLength + length * head, 0, 1, head);
    for (let j = 0; j < n; j++, at += mix + 1) {
      k.copy(b, base, head);
      k.add(b, 0, byPlace + (n * POINTS + j) * head, 0, 1, head);
      for (let i = 0; i < HISTORY; i++) F[points + i] = before[i];
      k.line(a, points, this.recent, 8 * HISTORY, b, HISTORY, head);
      k.silu(a, 0, 0, 1, head);
      k.line(b, a, middleLayer.w, 8 * head, middleLayer.b, head, head);
      k.silu(b, 0, 0, 1, head);
      k.line(mixture, b, last.w, 8 * head, last.b, head, 3 * mix);
      let most = -Infinity, sum = 0;
      for (let i = 0; i < mix; i++) most = Math.max(most, F[mixture + i]);
      for (let i = 0; i < mix; i++) sum += share[i] = Math.exp((F[mixture + i] - most) / warm);
      let best = 0, score = -Infinity;
      for (let i = 0; i < mix; i++) { // the largest of these is one of the parts by its share
        if (share[i] / sum < least && share[i] < 1) continue; // rare parts are left out, but never the largest
        const s = F[mixture + i] - warm * Math.log(-Math.log(luck[at + i]));
        if (s > score) [best, score] = [i, s];
      }
      const place = clamp(Math.log(luck[at + mix] / (1 - luck[at + mix])), -cut, cut), size = Math.exp(clamp(F[mixture + 2 * mix + best], -4.5, 3));
      const x = clamp(F[mixture + mix + best] + before[HISTORY - 1] + size * warmth * place, low, high);
      out.push(x);
      before.shift();
      before.push(x);
    }
    return out;
  }

  /** All that belongs to the sentence, to go on with it after another one; `n` units of it are known. */
  save(n) {
    const { F, d, heads, size, room, rows, said, done } = this, some = up8(done), parts = [F.slice(rows, rows + n * d), F.slice(said, said + d)];
    for (const { keys, values } of this.decoder) {
      for (let j = 0; j < heads; j++) {
        parts.push(F.slice(keys + j * room * size, keys + (j * room + some) * size));
        for (let i = 0; i < size; i += 8) parts.push(F.slice(values + (j * size + i) * room, values + (j * size + i) * room + 8 * done));
      }
    }
    return { parts, before: this.before.slice(), done };
  }

  restore({ parts: [own, told, ...parts], before, done }) {
    const { F, heads, size, room, rows, said } = this;
    F.set(own, rows);
    F.set(told, said);
    for (const { keys, values } of this.decoder) {
      for (let j = 0; j < heads; j++) {
        F.set(parts.shift(), keys + j * room * size);
        for (let i = 0; i < size; i += 8) F.set(parts.shift(), values + (j * size + i) * room);
      }
    }
    Object.assign(this, { before: before.slice(), done });
  }

  /** y = a linear layer of x, for some rows. */
  apply({ w, b, inputs, outputs, scale, most, sums }, y, yStep, x, xStep, rows) {
    if (sums) this.k.tiny(y, yStep, x, xStep, w, scale, sums, b, rows, inputs, outputs, this.spare);
    else if (most) this.k.small(y, yStep, x, xStep, w, scale, b, rows, inputs, outputs, most, this.spare);
    else if (rows === 1) this.k.line(y, x, w, 8 * inputs, b, inputs, outputs);
    else this.k.dense(y, yStep, x, xStep, w, 8 * inputs, b, 0, rows, inputs, outputs);
  }
}
