"use strict";
// The network from net.py, line for line: 24 digits in, 256 neurons, 10 digits out.
// Every digit is guessed first. After each 1,000 guesses the weights take one Adam step.
const SEES = 24, NEURONS = 256, STEP = 0.002, BATCH = 1000;
const INPUTS = SEES * 10, BIAS = INPUTS * NEURONS, OUT = BIAS + NEURONS, CONST = OUT + NEURONS * 10, SIZE = CONST + 10;

class Net {
  // weights: Float32Array(SIZE) from net.py, or nothing for a fresh net
  constructor(weights) {
    this.w = weights ? Float32Array.from(weights) : fresh();
    this.m = new Float32Array(SIZE);
    this.v = new Float32Array(SIZE);
    this.g = new Float32Array(SIZE);
    this.steps = 0;
    this.fired = new Uint32Array(NEURONS); // how often each neuron fired, until someone clears it
    this.h = new Float32Array(NEURONS);
    this.z = new Float64Array(10);
    this.on = new Uint16Array(NEURONS);
    this.back = new Float32Array(NEURONS);
    this.said = new Uint8Array(BATCH); // its last guesses
  }

  // Looks at d[at .. at + 23] and fills h, on and z. Returns how many neurons fired.
  look(d, at) {
    const { w, h, z, on } = this;
    for (let j = 0; j < NEURONS; j++) h[j] = w[BIAS + j];
    for (let i = 0; i < SEES; i++) {
      const row = (i * 10 + d[at + i]) * NEURONS;
      for (let j = 0; j < NEURONS; j++) h[j] += w[row + j];
    }
    let n = 0;
    for (let j = 0; j < NEURONS; j++) if (h[j] > 0) on[n++] = j;
    for (let k = 0; k < 10; k++) z[k] = w[CONST + k];
    for (let a = 0; a < n; a++) {
      const hj = h[on[a]], o = OUT + on[a] * 10;
      for (let k = 0; k < 10; k++) z[k] += hj * w[o + k];
    }
    return n;
  }

  // d holds 24 digits of history and then BATCH new ones. Returns how many it guessed right.
  read(d, from = 0) {
    const { w, m, v, g, h, z, on, back, fired } = this;
    let right = 0;
    g.fill(0);
    for (let e = from; e < from + BATCH; e++) {
      const n = this.look(d, e), y = d[e + SEES];
      let best = 0, sum = 0;
      for (let k = 1; k < 10; k++) if (z[k] > z[best]) best = k;
      if (best === y) right++;
      this.said[e - from] = best;
      const top = z[best];
      for (let k = 0; k < 10; k++) sum += z[k] = Math.exp(z[k] - top);
      for (let k = 0; k < 10; k++) g[CONST + k] += z[k] = (z[k] / sum - (k === y ? 1 : 0)) / BATCH;
      for (let a = 0; a < n; a++) {
        const j = on[a], o = OUT + j * 10, hj = h[j];
        let s = 0;
        for (let k = 0; k < 10; k++) { s += z[k] * w[o + k]; g[o + k] += z[k] * hj; }
        g[BIAS + j] += back[a] = s;
        fired[j]++;
      }
      if (n) for (let i = 0; i < SEES; i++) {
        const row = (i * 10 + d[e + i]) * NEURONS;
        for (let a = 0; a < n; a++) g[row + on[a]] += back[a];
      }
    }
    const rate = STEP * Math.sqrt(1 - 0.999 ** ++this.steps) / (1 - 0.9 ** this.steps);
    for (let q = 0; q < SIZE; q++) {
      const x = g[q];
      m[q] += 0.1 * (x - m[q]);
      v[q] += 0.001 * (x * x - v[q]);
      w[q] -= rate * m[q] / (Math.sqrt(v[q]) + 1e-8);
    }
    return right;
  }

  // Which neurons fired on the last digit it read.
  get lit() { return Uint8Array.from(this.h, x => x > 0); }

  // Gives some neurons a new start: random weights in, nothing going out yet.
  wake(howMany) {
    const { w, m, v } = this, dice = fresh();
    for (const j of some(howMany)) {
      for (let r = 0; r < INPUTS; r++) { const q = r * NEURONS + j; w[q] = dice[q]; m[q] = v[q] = 0; }
      for (let q = OUT + j * 10; q < OUT + j * 10 + 10; q++) w[q] = m[q] = v[q] = 0;
      w[BIAS + j] = m[BIAS + j] = v[BIAS + j] = 0;
    }
  }
}

const some = n => Array.from({ length: NEURONS }, (_, j) => [Math.random(), j]).sort((a, b) => a[0] - b[0]).slice(0, n).map(x => x[1]);

function fresh() {
  const w = new Float32Array(SIZE), scale = 1 / Math.sqrt(SEES);
  for (let q = 0; q < BIAS; q++) w[q] = Math.sqrt(-2 * Math.log(1 - Math.random())) * Math.cos(2 * Math.PI * Math.random()) * scale;
  return w;
}

// 0.123456789101112...
function* counting() { for (let n = 1; ; n++) for (const c of String(n)) yield +c; }

// The same thing with the inner loops in WebAssembly (net.wat), many times faster.
class FastNet {
  constructor(module, weights) {
    const { memory, look, back, step } = new WebAssembly.Instance(module).exports;
    const b = memory.buffer;
    Object.assign(this, { look, back, step, steps: 0 });
    this.f = new Float32Array(b, 0, 3 * 64268); // weights, then the two moments of Adam
    this.g = new Float32Array(b, 771216 + 257024, 10);
    this.z = new Float32Array(b, 1031360, 10);
    this.fired = new Uint32Array(b, 1030336, NEURONS);
    this.h = new Float32Array(b, 1029312, NEURONS);
    this.d = new Uint8Array(b, 1031424, SEES + BATCH);
    this.said = new Uint8Array(BATCH);
    const w = weights || fresh();
    this.f.set(w.subarray(0, OUT)); // the ten answers are stored as rows here, as columns in net.py
    for (let j = 0; j < NEURONS; j++) for (let k = 0; k < 10; k++) this.f[OUT + k * NEURONS + j] = w[OUT + j * 10 + k];
    this.f.set(w.subarray(CONST, SIZE), CONST);
  }

  get w() {
    const w = Float32Array.from(this.f.subarray(0, SIZE));
    for (let j = 0; j < NEURONS; j++) for (let k = 0; k < 10; k++) w[OUT + j * 10 + k] = this.f[OUT + k * NEURONS + j];
    return w;
  }

  read(d, from = 0) {
    const { look, back, z, g } = this, at = this.d.byteOffset;
    this.d.set(d.subarray(from, from + SEES + BATCH));
    let right = 0;
    for (let e = 0; e < BATCH; e++) {
      const any = look(at + e), y = this.d[e + SEES];
      let best = 0, sum = 0;
      for (let k = 1; k < 10; k++) if (z[k] > z[best]) best = k;
      if (best === y) right++;
      this.said[e] = best;
      const top = z[best];
      for (let k = 0; k < 10; k++) sum += z[k] = Math.exp(z[k] - top);
      for (let k = 0; k < 10; k++) g[k] += z[k] = (z[k] / sum - (k === y ? 1 : 0)) / BATCH;
      if (any) back(at + e);
    }
    this.step(STEP * Math.sqrt(1 - 0.999 ** ++this.steps) / (1 - 0.9 ** this.steps));
    return right;
  }

  get lit() { return Uint8Array.from(this.h, x => x > 0); }

  wake(howMany) {
    const dice = fresh(), one = 257072 / 4;
    for (const j of some(howMany)) for (const part of [0, one, 2 * one]) { // weights and both moments
      for (let r = 0; r < INPUTS; r++) this.f[part + r * NEURONS + j] = part ? 0 : dice[r * NEURONS + j];
      this.f[part + BIAS + j] = 0;
      for (let k = 0; k < 10; k++) this.f[part + OUT + k * NEURONS + j] = 0;
    }
  }
}
