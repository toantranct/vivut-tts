/** Listens to everything that goes to the loudspeaker of this page: `level()` tells how loud it is just now. */
globalThis.AudioNode && (() => { // `node --test` runs every file of this folder
  const { connect } = AudioNode.prototype, ears = new Map(); // context -> analyser
  AudioNode.prototype.connect = function (to, ...more) {
    if (to === this.context.destination) {
      if (!ears.has(this.context)) ears.set(this.context, Object.assign(this.context.createAnalyser(), { fftSize: 1024 }));
      connect.call(this, ears.get(this.context));
    }
    return connect.call(this, to, ...more);
  };
  window.level = () => Math.max(0, ...Array.from(ears.values(), (ear) => {
    const x = new Float32Array(ear.fftSize);
    ear.getFloatTimeDomainData(x);
    return Math.sqrt(x.reduce((sum, value) => sum + value * value, 0) / x.length);
  }));
})();
