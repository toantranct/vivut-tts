/**
 * For pages without modules: <script src="https://cdn.jsdelivr.net/npm/vivut"></script> makes `ViVut.load()`
 * and `ViVut.normalize()` known to the scripts after it. The rest is loaded when it is needed.
 */
(() => {
  const here = document.currentScript.src, folder = /\.js(?:[?#]|$)/.test(here) ? new URL('.', here).href : `${here}/src/`;
  const all = () => import(`${folder}index.js`);
  globalThis.ViVut = {
    load: async (options) => (await all()).ViVut.load(options),
    normalize: async (text) => (await all()).normalize(text),
  };
})();
