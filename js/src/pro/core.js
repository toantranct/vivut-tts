/** ViVút Pro with its voices and its languages, in the thread that does the work. The same for ../worker.js and ../local.js as Core. */
import { Core, opener } from '../core.js';
import { noSimd } from './edition.js';
import { loadPro } from './engine.js';
import { findProKernels } from './kernels.js';
import { LiveReader, ProLanguage } from './live.js';
import { loadProText } from './text.js';

export class ProCore extends Core {
  /** As that of `Core`. The names of the files begin where the package has its source. */
  static async load(get, kernels, step = () => {}) {
    const { open } = opener(['pro/model.bin', 'pro/text.bin', 'text.bin'], get, step), ready = findProKernels(kernels);
    const light = open('text.bin', (bytes) => bytes), text = open('pro/text.bin', async (own) => loadProText(await light, own));
    for (const early of [ready, light, text]) early.catch(() => {}); // it is waited for below
    if (!kernels && (await ready).kind === 'plain') throw noSimd(); // the policy of a page can forbid it, too
    const engine = await open('pro/model.bin', (model) => loadPro(model, ready));
    return new ProCore(engine, await text, get);
  }

  constructor(engine, text, get) {
    const { voices, info: { moods } } = engine, one = (id) => voices.find((voice) => voice.id === id);
    super(engine, {
      names: voices.map(({ id }) => id),
      about: (id) => {
        const { name, gender, region, sounds } = one(id);
        return { about: { name, gender, region }, moods: Object.keys(moods), sounds };
      },
      mix() {}, // a mood is not a voice of its own here
    }, text, (name) => get(`pro/${name}`));
    this.language = new ProLanguage(text, engine.alphabet(text.vocab));
    for (const [id, manner] of this.manners) manner.voice = one(id);
    this.practice = ['Xin chào các bạn!', 'Hẹn 8h30 ngày 15/3/2025, see you there.', 'It costs $20, giá 1.500.000đ, giảm 10%.', 'Gọi 0912 345 678.'];
  }

  listen(turn, manner, options) {
    return new LiveReader(turn, this.language, manner, options);
  }
}
