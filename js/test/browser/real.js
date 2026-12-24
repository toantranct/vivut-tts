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

  // What arrives of a touch, and where: a driver may say that it has clicked, and nothing was pressed.
  state.touches = [];
  for (const type of ['pointerdown', 'touchstart', 'touchend', 'click']) {
    addEventListener(type, (event) => {
      const { clientX: x, clientY: y } = event.changedTouches?.[0] ?? event;
      if (state.touches.length < 30) state.touches.push(`${type} at ${Math.round(x)}, ${Math.round(y)} on ${event.target.id || event.target.nodeName}`);
    }, true);
  }
  /** One button as large as the page, so that a touch that lands a little beside the place is one, too. */
  window.enlarge = (id) => {
    for (const { id: own, style } of document.querySelectorAll('button')) style.cssText = own === id ? 'position: fixed; inset: 0; width: 100%; height: 100%; font-size: 3em' : 'visibility: hidden';
    return `${innerWidth} x ${innerHeight}, page ${Math.round(visualViewport.offsetLeft)}, ${Math.round(visualViewport.offsetTop)}, scale ${visualViewport.scale}`;
  };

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
  window.measure = async () => { // nobody has to touch anything for this
    const work = [], first = [];
    for (let round = 0; round < 6; round++) {
      for (const text of [TEXT, 'Đơn hàng 1234 sẽ được giao ngày 25/12.', 'Vì sao bầu trời màu xanh? Mình không biết.']) {
        const start = performance.now();
        let ms = 0, seconds = 0;
        for await (const chunk of tts.stream(text)) {
          if (!seconds) first.push(performance.now() - start);
          ms += chunk.work;
          seconds += chunk.length / tts.sampleRate;
        }
        if (round) work.push(ms / seconds);
      }
    }
    const middle = (list) => list.sort((a, b) => a - b)[list.length >> 1];
    const wanted = new Float32Array(await (await fetch('/real/sound')).arrayBuffer()), { samples } = await tts.speak(TEXT);
    state.speed = { work: middle(work), best: work[0], first: middle(first) };
    state.same = samples.length === wanted.length ? samples.reduce((most, x, i) => Math.max(most, Math.abs(x - wanted[i])), 0) : `${samples.length} samples and not ${wanted.length}`;
  };
  if (location.search === '?early') state.early = follow(tts.play('Vâng, xin chào các bạn.'), performance.now()); // before anybody has touched the page
  document.getElementById('state').textContent = 'Ready';
  state.ready = true;
}
