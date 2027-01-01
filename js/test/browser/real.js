/** What real.html does when somebody presses its buttons. real.test.js presses them and reads `state`. */
if (globalThis.document) await run(); // `node --test` runs every file of this folder

async function run() {
  const { ViVut } = await import('/src/index.js');
  const TEXT = 'Hôm nay trời đẹp quá, chúng ta cùng đi dạo và kể cho nhau nghe một câu chuyện nhé!', LOUD = 0.003;
  const state = (window.state = { ready: false, problems: [] });
  addEventListener('error', ({ message }) => state.problems.push(message));
  addEventListener('unhandledrejection', ({ reason }) => state.problems.push(String(reason)));
  addEventListener('securitypolicyviolation', ({ violatedDirective, blockedURI }) => state.problems.push(`policy: ${violatedDirective} ${blockedURI}`));
  const wait = (ms) => new Promise((resolve) => setTimeout(resolve, ms));

  state.touches = []; // what arrives of them, and where
  for (const type of ['pointerdown', 'touchstart', 'touchend', 'click']) {
    addEventListener(type, (event) => {
      const { clientX: x, clientY: y } = event.changedTouches?.[0] ?? event;
      if (state.touches.length < 60) state.touches.push(`${type} at ${Math.round(x)}, ${Math.round(y)} on ${event.target.id || event.target.nodeName}`);
    }, true);
  }

  /** What is heard of a text, in milliseconds since `pressed`. */
  function follow(playing, pressed) {
    const seen = { started: 0, sound: 0, loudest: 0, words: 0, time: 0, finished: null };
    playing.started.then(() => (seen.started = performance.now() - pressed));
    const timer = setInterval(() => {
      const level = window.level();
      if (level > LOUD && !seen.sound) seen.sound = performance.now() - pressed;
      seen.loudest = Math.max(seen.loudest, level);
      seen.time = playing.currentTime;
      seen.words = playing.words.filter(({ start }) => start <= seen.time).length;
    }, 20);
    playing.finished.catch(String).then((value) => {
      clearInterval(timer);
      seen.time = playing.currentTime;
      seen.words = playing.words.filter(({ start }) => start <= seen.time).length;
      seen.finished = value;
    });
    return seen;
  }

  const begin = performance.now(), tts = await ViVut.load(), long = `${TEXT} `.repeat(2);
  Object.assign(state, { load: performance.now() - begin, engine: tts.engine, agent: navigator.userAgent });
  const press = (id, f) => document.getElementById(id).addEventListener('click', () => f(performance.now()));
  let playing;

  press('say', (now) => (state.say = follow(tts.play(TEXT), now)));
  press('twice', async (now) => {
    state.one = follow(tts.play(long), now);
    await wait(700);
    state.two = follow(tts.play('Xin chào các bạn.'), performance.now());
  });
  press('fetch', (now) => (state.fetch = follow(tts.play(fetch('/real/events')), now)));
  press('late', async (now) => { // as if an answer had to be waited for: the touch does not count any more
    await wait(1500);
    state.late = follow(tts.play('Xin chào các bạn.'), now);
  });
  press('long', (now) => (state.long = follow((playing = tts.play(long)), now)));
  press('stop', async () => {
    playing.stop();
    await wait(200);
    state.after = window.level(); // the loudspeaker is still on, and nothing comes out of it
  });
  /**
   * How fast it is, and whether the sound is that of Node. Also how fast it would be with the large layers in floats
   * and in 16-bit numbers, all in turns: kernels.js has to choose. Nobody has to touch anything for this.
   */
  window.measure = async () => {
    const voices = { own: tts, float: await ViVut.load({ kernels: ':float' }), short: await ViVut.load({ kernels: ':short' }) };
    const work = { own: [], float: [], short: [] }, first = [], middle = (list) => list.sort((a, b) => a - b)[list.length >> 1];
    for (let round = 0; round < 6; round++) {
      for (const text of [TEXT, 'Đơn hàng 1234 sẽ được giao ngày 25/12.', 'Vì sao bầu trời màu xanh? Mình không biết.']) {
        for (const [name, voice] of Object.entries(voices)) {
          const start = performance.now();
          let ms = 0, seconds = 0;
          for await (const chunk of voice.stream(text)) {
            if (!seconds && name === 'own') first.push(performance.now() - start);
            ms += chunk.work;
            seconds += chunk.length / tts.sampleRate;
          }
          if (round) work[name].push(ms / seconds);
        }
      }
    }
    const wanted = new Float32Array(await (await fetch('/real/sound')).arrayBuffer()), { samples } = await tts.speak(TEXT);
    state.speed = { work: middle(work.own), best: work.own[0], first: middle(first) };
    state.ways = Object.fromEntries(['float', 'short'].map((name) => [name, { work: middle(work[name]), best: work[name][0] }]));
    state.same = samples.length === wanted.length ? samples.reduce((most, x, i) => Math.max(most, Math.abs(x - wanted[i])), 0) : `${samples.length} samples and not ${wanted.length}`;
  };
  /** ViVút Pro: its model comes from Hugging Face, as for everybody. The same seed gives the same sound here, and about that of Node. */
  let pro;
  window.measurePro = async () => {
    const MIXED = 'Chiều nay lớp mình họp lúc 3h, see you there!', begin = performance.now();
    pro = await ViVut.load({ edition: 'pro' });
    const seen = { load: performance.now() - begin, engine: pro.engine, voices: pro.voices.map(({ id }) => id) }, work = [], first = [];
    for (let round = 0; round < 8; round++) {
      const start = performance.now();
      let ms = 0, samples = 0;
      for await (const chunk of pro.stream(MIXED, { seed: round })) {
        if (!samples) first.push(performance.now() - start);
        ms += chunk.work;
        samples += chunk.length;
      }
      if (round) work.push((1000 * ms * pro.sampleRate) / samples / 1000);
    }
    const [a, b] = [await pro.speak(MIXED, { seed: 1 }), await pro.speak(MIXED, { seed: 1 })], middle = (list) => list.sort((x, y) => x - y)[list.length >> 1];
    state.pro = { ...seen, work: middle(work), first: middle(first), seconds: a.duration, words: a.words.map(({ text }) => text).join(' '), same: a.samples.length === b.samples.length && a.samples.every((x, i) => x === b.samples[i]) };
  };
  const sayPro = () => pro.play('[vui] Chào bạn! See you at 5 pm, hẹn gặp lại nhé. [cười]', { voice: 'gia-huy', seed: 2 });
  press('pro', (now) => (state.proSaid = follow(sayPro(), now)));
  /**
   * All steps by themselves: each begins with the next touch, wherever it lands, and every half second the server hears
   * what came of them. So no driver is needed, only somebody who touches the page whenever it `wants` that.
   */
  async function alone() {
    const touch = async () => {
      state.wants = true;
      const now = await new Promise((resolve) => addEventListener('click', () => resolve(performance.now()), { once: true, capture: true }));
      state.wants = false;
      return now;
    };
    const end = async (seen) => { while (seen.finished === null) await wait(50); };
    const heard = (name, speech, now) => end((state[name] = follow(tts.play(speech), now)));
    setInterval(() => fetch('/real/report', { method: 'POST', body: JSON.stringify(state) }), 500);
    for (const { id, style } of document.querySelectorAll('button')) style.cssText = id === 'nothing' ? 'position: fixed; inset: 0; width: 100%; height: 100%' : 'display: none';
    await window.measure();
    await window.measurePro();
    const early = heard('early', 'Vâng, xin chào các bạn.', performance.now()); // nobody has touched the page yet
    await wait(1000);
    state.silent = !state.early.started; // whether this browser wants a touch first
    if (state.silent) await touch();
    await early;
    let now = await touch();
    await wait(1500); // as if an answer had to be waited for: the touch does not count any more
    await heard('late', 'Xin chào các bạn.', now);
    await heard('say', TEXT, await touch());
    now = await touch();
    state.long = follow((playing = tts.play(long)), now);
    while (state.long.finished === null && state.long.words < 3) await wait(20);
    playing.stop();
    await wait(200);
    state.after = window.level();
    now = await touch();
    state.one = follow(tts.play(long), now);
    await wait(700);
    await heard('two', 'Xin chào các bạn.', performance.now());
    now = await touch();
    await heard('fetch', fetch('/real/events'), now);
    now = await touch();
    await end((state.proSaid = follow(sayPro(), now)));
    await heard('hidden', long, await touch()); // meanwhile somebody looks at something else
    state.done = true;
  }

  if (location.search === '?alone') alone().catch((error) => state.problems.push(String(error)));
  if (location.search === '?early') state.early = follow(tts.play('Vâng, xin chào các bạn.'), performance.now()); // before anybody has touched the page
  document.getElementById('state').textContent = 'Ready';
  state.ready = true;
}
