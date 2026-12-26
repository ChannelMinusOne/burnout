"use strict";
const $ = id => document.getElementById(id);
const comma = n => Math.round(n).toLocaleString("en-US");
const NAME = { pi: "π", counting: "counting", random: "random" };
const COLOR = { pi: "#8a949e", counting: "#f5c542", random: "#5b8def" };
const BUCKET = 20000; // digits per point on the life line
const still = matchMedia("(prefers-reduced-motion: reduce)");
const phone = matchMedia("(max-width: 560px)");

const worker = new Worker("worker.js?3");
const glow = new Float32Array(256);
let life, feed, paused, wrote = 0, born = 0;

const begin = which => {
  feed = which === "ours" ? "counting" : "pi";
  paused = false;
  life = { ours: which === "ours", woken: 0, points: [], near: [], read: { pi: 0, counting: 0, random: 0 }, firing: 0, right: 0 };
  $("note").textContent = life.ours ? "It has already read 100 million digits of π. Now it is trying to count." : "";
  worker.postMessage({ begin: which, feed, id: ++born });
  buttons();
};

const eat = what => {
  feed = what;
  paused = false;
  $("note").textContent = "";
  worker.postMessage({ feed });
  buttons();
};

const buttons = () => {
  for (const b of ["pi", "counting", "random"]) $(b).setAttribute("aria-pressed", String(!paused && feed === b));
  $("pause").textContent = paused ? "Go on" : "Pause";
};

// ---- drawing ----

const DARK = [32, 37, 43], LIT = [245, 197, 66];

// two dots of canvas per pixel of the page
const fit = (c, shape) => {
  const w = c.clientWidth * 2, h = Math.round(w * shape);
  if (c.width !== w || c.height !== h) { c.width = w; c.height = h; }
  return c.getContext("2d");
};

const lights = () => {
  const c = $("lights"), wide = phone.matches ? 16 : 32, g = fit(c, 256 / wide / wide), s = c.width / wide;
  g.clearRect(0, 0, c.width, c.height);
  g.shadowColor = "rgba(245,197,66,.6)";
  for (let j = 0; j < 256; j++) {
    const t = glow[j];
    g.shadowBlur = t > .6 ? s * (t - .6) : 0;
    g.fillStyle = `rgb(${DARK.map((x, i) => Math.round(x + (LIT[i] - x) * t))})`;
    g.beginPath();
    g.arc((j % wide + .5) * s, (Math.floor(j / wide) + .5) * s, s * .34, 0, 7);
    g.fill();
  }
};

const line = () => {
  const c = $("life"), g = fit(c, phone.matches ? .24 : .17), { points } = life, W = c.width - 110, top = 16, low = c.height - 16;
  const all = Math.max(points.reduce((t, p) => t + p.n, 0), 1e6), y = v => low - v * (low - top);
  g.clearRect(0, 0, c.width, c.height);
  g.strokeStyle = "#59626c";
  g.fillStyle = "#8a949e";
  g.font = "26px system-ui, sans-serif";
  g.textBaseline = "middle";
  g.lineWidth = 2;
  g.setLineDash([3, 9]);
  for (const [v, text] of [[1, "100%"], [.1, "10%"]]) {
    g.beginPath(); g.moveTo(0, y(v)); g.lineTo(W, y(v)); g.stroke();
    g.fillText(text, W + 18, y(v));
  }
  g.setLineDash([]);
  g.lineWidth = 5;
  g.lineJoin = "round";
  let at = 0, last = null;
  for (const p of points) {
    const here = [(at + p.n / 2) / all * W, y(p.right / p.n)];
    if (last) { g.strokeStyle = COLOR[p.feed]; g.beginPath(); g.moveTo(...last); g.lineTo(...here); g.stroke(); }
    last = here;
    at += p.n;
  }
};

const row = (where, digits, other) => where.replaceChildren(...digits.map((d, i) => {
  const s = document.createElement(d === other[i] ? "b" : "span");
  s.textContent = d;
  return s;
}));

// ---- news from the worker ----

worker.onmessage = ({ data }) => {
  if (data.error) return void ($("note").textContent = `Something went wrong: ${data.error}. Reload the page.`);
  if (data.id !== born) return; // a last word from the net before
  life.read = data.read;
  if (data.dry) {
    $("note").textContent = "That was all the π we packed, ten million digits. Random digits never run out, and they do the same to it.";
    paused = true;
    return buttons();
  }
  const { points, near } = life, p = points[points.length - 1];
  if (p && p.feed === data.feed && p.n < BUCKET) { p.n += data.n; p.right += data.right; }
  else points.push({ feed: data.feed, n: data.n, right: data.right });

  // the numbers are averages over the last 50,000 digits
  near.push(data);
  while (near[0].feed !== data.feed || near.reduce((t, x) => t + x.n, 0) - near[0].n >= 50000) near.shift();
  const n = near.reduce((t, x) => t + x.n, 0);
  life.firing = near.reduce((t, x) => t + x.n * x.fired.reduce((a, b) => a + b), 0) / n;
  life.right = near.reduce((t, x) => t + x.right, 0) / n;

  // bright: fired on the last digit. dim: how often it fires these days.
  for (let j = 0; j < 256; j++) {
    const often = Math.min(1, data.fired[j]) ** .45;
    glow[j] = still.matches ? glow[j] + (often - glow[j]) * .4 : Math.max(data.lit[j] ? 1 : often * .45, glow[j] * .75);
  }

  $("read").textContent = comma(life.ours * 1e8 + data.read.pi + data.read.counting + data.read.random);
  $("firing").textContent = life.firing >= 9.95 || !life.firing ? Math.round(life.firing) : life.firing >= .05 ? life.firing.toFixed(1) : "almost 0";
  $("right").textContent = (life.right * 100).toFixed(1) + "%";
  $("what").textContent = NAME[data.feed];
  if (performance.now() - wrote > 350) {
    wrote = performance.now();
    row($("said"), data.said, data.shown);
    row($("shown"), data.shown, data.said);
  }
  lights();
  line();
};

// ---- buttons ----

for (const b of ["pi", "counting", "random"]) $(b).onclick = () => eat(b);
$("fresh").onclick = () => begin("fresh");
$("ours").onclick = () => begin("ours");
$("wake").onclick = () => {
  life.woken += 26;
  paused = false;
  worker.postMessage({ wake: 26 });
  buttons();
  $("note").textContent = "26 neurons, picked at random, just got new random weights. The other 230 are as they were.";
};
$("pause").onclick = () => { paused = !paused; worker.postMessage({ pause: paused }); buttons(); };
$("post").onclick = () => {
  const { pi, counting, random } = life.read, some = Math.round(life.firing), text = [];
  if (life.ours) text.push("This neural net read 100 million digits of π.");
  const fed = [pi && `${comma(pi)} digits of π`, random && `${comma(random)} random digits`].filter(Boolean).join(" and ");
  if (fed) text.push(life.ours ? `I gave it ${fed} more.` : `I made a neural net read ${fed}.`);
  if (life.woken) text.push(`I woke ${life.woken} of its neurons up.`);
  if (counting) text.push(`${fed || life.ours ? "Then I asked it to count" : "I asked a new neural net to count"}. ${feed === "counting" ? `It gets ${(life.right * 100).toFixed(0)}% right.` : ""}`.trim());
  text.push(some ? `${some} of its 256 neurons ${some === 1 ? "fires" : "fire"} on a typical digit.` : "On a typical digit none of its 256 neurons fire.");
  open("https://x.com/intent/post?" + new URLSearchParams({ text: text.join(" "), url: "https://channelminusone.github.io/burnout/" }), "_blank", "noopener");
};
document.addEventListener("visibilitychange", () => { if (!paused) worker.postMessage({ pause: document.hidden }); });

begin("fresh");
lights();
line();
