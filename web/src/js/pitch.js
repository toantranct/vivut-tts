/**
 * The melody of a voice: how high and how loud it is every 10 ms, found in the sound itself.
 *
 *     const melody = new Melody();
 *     melody.add(samples);          // Float32Array at 24 kHz, in pieces of any size
 *     melody.pitch[i]               // Hz, 0 where there is no voice
 *     melody.level[i]               // 0 to 1
 *
 * YIN (de Cheveigné and Kawahara, 2002) at 8 kHz: about 5 ms of work for a second of speech.
 */
const RATE = 24000, BY = 3, LOW = RATE / BY; // samples per second, and after averaging each 3
export const STEP = 0.01; // seconds from one value to the next
const HOP = LOW * STEP, WINDOW = 200, LONGEST = 145, SHORTEST = 17; // samples at 8 kHz: 55 to 470 Hz
const SPAN = WINDOW + LONGEST;
/** The time of the first value: the middle of the sound that it is measured in. */
export const BEFORE = (WINDOW + 30) / 2 / LOW;

export class Melody {
  constructor() {
    this.pitch = [];
    this.level = [];
    this.wave = new Float32Array(SPAN); // at 8 kHz, what is still needed
    this.filled = 0;
    this.rest = []; // samples that wait for the average of three
    this.change = new Float32Array(LONGEST + 1);
    this.last = 0; // the shift that was found last
  }

  add(samples) {
    for (const x of samples) {
      if (this.rest.push(x) < BY) continue;
      this.wave[this.filled++] = (this.rest[0] + this.rest[1] + this.rest[2]) / BY;
      this.rest.length = 0;
      if (this.filled < SPAN) continue;
      this.measure();
      this.wave.copyWithin(0, HOP);
      this.filled -= HOP;
    }
  }

  measure() {
    const { wave, change } = this;
    let power = 0;
    for (let i = 0; i < WINDOW; i++) power += wave[i] * wave[i];
    const level = Math.sqrt(power / WINDOW);
    this.level.push(Math.min(1, level / 0.25));
    if (level < 0.006) this.last = 0;
    this.pitch.push(level < 0.006 ? 0 : this.find());
  }

  /** The pitch in Hz: 8000 divided by the shift at which the wave is most like itself. */
  find() {
    const { wave, change } = this, dips = [];
    let sum = 0; // `change`: how much the wave changes when shifted, against the mean of all shorter shifts
    for (let lag = 1; lag <= LONGEST; lag++) {
      let d = 0;
      for (let i = 0; i < WINDOW; i++) {
        const x = wave[i] - wave[i + lag];
        d += x * x;
      }
      sum += d;
      change[lag] = sum ? (d * lag) / sum : 1;
      const at = lag - 1, a = change[at - 1], b = change[at];
      if (at < SHORTEST || b > a || b >= change[lag]) continue;
      // The lowest point of a dip lies between two samples: a parabola through three of them finds it.
      const slope = a - change[lag], bend = 2 * (a - 2 * b + change[lag]);
      dips.push({ lag: at + slope / bend, depth: b - (slope * slope) / (4 * bend) });
    }
    const least = Math.min(...dips.map(({ depth }) => depth));
    if (!(least < 0.45)) return 0;
    // A voice does not jump: first look near the last pitch, then for the first shift that is nearly
    // as good as the best one (later ones are octaves below).
    const near = dips.filter(({ lag, depth }) => lag > this.last * 0.8 && lag < this.last * 1.25 && depth < least + 0.15);
    const { lag } = near.length ? near.reduce((a, b) => (b.depth < a.depth ? b : a)) : dips.find(({ depth }) => depth <= least + 0.02);
    this.last = lag;
    return LOW / lag;
  }
}
