"use strict";
importScripts("net.js?2");

const FILES = 10, PER_FILE = 111112 * 9; // digits of pi in one file, nine to a 32-bit word

let net, id, feed, places, started, since, budget, on = false, held = false, waking = [], turn = 0;
const buffer = new Uint8Array(SEES + BATCH);

// SIMD is in every browser since 2023. Without it the plain version runs, only slower.
const fast = fetch("net.wasm?2").then(r => r.arrayBuffer()).then(b => WebAssembly.compile(b)).catch(() => null);

// ---- the things it can read ----

const pages = new Map();
const page = i => {
  if (!pages.has(i)) pages.set(i, fetch(`data/pi/${i}.bin`).then(r => r.ok ? r.arrayBuffer() : Promise.reject(r.status)).then(b => {
    const words = new Uint32Array(b), d = new Uint8Array(words.length * 9);
    for (let w = 0; w < words.length; w++) for (let x = words[w], k = 8; k >= 0; k--) { d[w * 9 + k] = x % 10; x = x / 10 | 0; }
    return d;
  }));
  return pages.get(i);
};

// Each one puts the next n digits at the end of the buffer. Pi says false when it has run out.
const read = {
  async pi(n) {
    if (places.pi + n > FILES * PER_FILE) return false;
    for (let got = 0; got < n;) {
      const i = places.pi / PER_FILE | 0, from = places.pi - i * PER_FILE, d = await page(i), some = Math.min(n - got, PER_FILE - from);
      buffer.set(d.subarray(from, from + some), buffer.length - n + got);
      places.pi += some;
      got += some;
      if (from > PER_FILE / 2 && i + 1 < FILES) page(i + 1); // fetch ahead
    }
    return true;
  },
  // 1 2 3 4 5 6 7 8 9 10 11 12 ...
  async counting(n) {
    for (let at = buffer.length - n; at < buffer.length; at++) {
      if (places.letter >= places.number.length) { places.number = String(++places.last); places.letter = 0; }
      buffer[at] = places.number.charCodeAt(places.letter++) - 48;
    }
    places.counting += n;
    return true;
  },
  async random(n) {
    for (let at = buffer.length - n; at < buffer.length; at++) buffer[at] = Math.random() * 10;
    places.random += n;
    return true;
  },
};

// ---- its life ----

const report = more => postMessage({
  id,
  read: { pi: places.pi, counting: places.counting, random: places.random },
  shown: Array.from(buffer.subarray(BATCH)),
  said: Array.from(net.said.subarray(BATCH - SEES)),
  ...more,
});

const go = async mine => {
  while (on && mine === turn) {
    const t = performance.now();
    let n = 0, right = 0, dry = false;
    net.fired.fill(0);
    // After every change it starts slowly, so that you can watch, and then goes as fast as your machine can.
    budget += 1000 + ((t - since) / 1000) ** 2 * 400;
    while (budget >= BATCH && performance.now() - t < 60) {
      if (started) buffer.copyWithin(0, BATCH); // the last 24 digits stay in view
      if (!await read[feed](started ? BATCH : SEES + BATCH)) { dry = true; break; }
      if (mine !== turn) return;
      started = true;
      right += net.read(buffer);
      n += BATCH;
      budget -= BATCH;
    }
    budget = Math.min(budget, 50000);
    if (n) report({ feed, n, right, lit: Array.from(net.lit), fired: Array.from(net.fired, x => x / n) });
    if (dry) { on = false; report({ dry: true }); return; }
    await new Promise(next => setTimeout(next, Math.max(0, 80 - (performance.now() - t))));
  }
};

const stop = () => { on = false; turn++; };
const run = () => {
  if (!net || held) return;
  since = performance.now();
  budget = 0;
  if (!on) { on = true; go(++turn); }
};

onmessage = async ({ data }) => {
  try {
    if (data.begin) {
      stop();
      net = null;
      held = false;
      waking = [];
      ({ id, feed } = data);
      const [module, weights] = await Promise.all([fast, data.begin === "ours" ? fetch("data/burnt-out.bin").then(r => r.ok ? r.arrayBuffer() : Promise.reject(r.status)) : null]);
      if (id !== data.id) return; // another button was pressed meanwhile
      const w = weights && new Float32Array(weights);
      net = module ? new FastNet(module, w) : new Net(w);
      places = { pi: 0, counting: 0, random: 0, last: 0, number: "", letter: 0 };
      started = false; // the first 24 digits are only looked at
      for (const n of waking) net.wake(n);
      run();
    } else { // a button pressed while the net is still loading counts too
      held = Boolean(data.pause);
      if (data.feed) feed = data.feed;
      if (data.wake) net ? net.wake(data.wake) : waking.push(data.wake);
      held ? stop() : run();
    }
  } catch (e) { postMessage({ error: String(e) }); }
};
