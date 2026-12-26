"""A small net reads digits in order. It guesses each one first and learns from it second,
so its score only ever comes from digits it has not seen.

    python net.py pi.npy burnt-out.npz --n 100000000 --keep 1 3 10 30
    python net.py counting.npy ours.npz --n 100000000 --start burnt-out.npz
    python net.py counting.npy new.npz --n 10000000
    python net.py counting.npy cured.npz --n 10000000 --start burnt-out.npz --reset 26

The net: the last 24 digits, one-hot, into 256 ReLU neurons, into 10 outputs. 64,266 weights.
Adam, learning rate 0.002, one step for every 1,000 digits. No setting was tuned.

The output file holds
    right    how many of each 1,000 digits it guessed
    read     digits read at each record: every 10,000 up to two million, every 100,000 after that
    fired    one row per record: the share of digits since the last record on which each neuron fired
    first    how many digits had been read when each neuron first fired, -1 if it never did
    p0-p3    the weights at the end"""
import argparse
import os
import time

os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")  # before numpy; the same seed gives the same net only with the same threads
import numpy as np

SEES, NEURONS, BATCH = 24, 256, 1000


class Net:
    def __init__(self, seed, rate=.002):
        r = np.random.default_rng(seed)
        self.rate, self.steps = rate, 0
        self.p = [(r.standard_normal((10 * SEES, NEURONS)) / SEES ** .5).astype(np.float32), np.zeros(NEURONS, np.float32),
                  np.zeros((NEURONS, 10), np.float32), np.zeros(10, np.float32)]
        self.m, self.v = [np.zeros_like(x) for x in self.p], [np.zeros_like(x) for x in self.p]

    def guess(self, x):
        """x holds one row of 24 digits per guess. Returns the chances, the inputs and what the neurons said."""
        X = np.zeros((len(x), SEES * 10), np.float32)
        X[np.arange(len(x))[:, None], np.arange(SEES) * 10 + x] = 1
        h = np.maximum(X @ self.p[0] + self.p[1], 0)
        z = h @ self.p[2] + self.p[3]
        z -= z.max(1, keepdims=True)
        e = np.exp(z)
        return e / e.sum(1, keepdims=True), X, h

    def learn(self, chances, X, h, y):
        d = chances.copy()
        d[np.arange(len(y)), y] -= 1
        d /= len(y)
        dh = (d @ self.p[2].T) * (h > 0)  # a neuron that didn't fire gets no correction
        self.steps += 1
        k = self.rate * (1 - .999 ** self.steps) ** .5 / (1 - .9 ** self.steps)
        for p, m, v, g in zip(self.p, self.m, self.v, (X.T @ dh, dh.sum(0), h.T @ d, d.sum(0))):
            m += .1 * (g - m)
            v += .001 * (g * g - v)
            p -= k * m / (np.sqrt(v) + 1e-8)

    def reset(self, how_many, seed):
        """New random weights into some neurons, nothing out of them yet. The others stay as they are."""
        r = np.random.default_rng([seed, 99])
        these = np.sort(r.choice(NEURONS, how_many, replace=False))
        self.p[0][:, these] = (r.standard_normal((10 * SEES, len(these))) / SEES ** .5).astype(np.float32)
        self.p[1][these] = 0
        self.p[2][these] = 0
        return these.tolist()


def weights(path):
    with np.load(path) as f:
        return [f[f"p{i}"].copy() for i in range(4)]


if __name__ == "__main__":
    a = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    a.add_argument("digits")
    a.add_argument("out")
    a.add_argument("--n", type=int, help="stop after this many digits")
    a.add_argument("--seed", type=int, default=1)
    a.add_argument("--start", help="go on from these weights")
    a.add_argument("--reset", type=int, default=0, help="first give this many random neurons a fresh start")
    a.add_argument("--keep", type=int, nargs="*", default=[], help="also save the weights at these millions of digits")
    o = a.parse_args()

    d = np.load(o.digits, mmap_mode="r")[:o.n]
    net = Net(o.seed)
    if o.start:
        net.p = weights(o.start)
    if o.reset:
        print("fresh start for neurons", net.reset(o.reset, o.seed))
    batches = (len(d) - SEES) // BATCH
    right, read, fired = np.zeros(batches, np.uint16), [], []
    count, first, since, t = np.zeros(NEURONS, np.int64), np.full(NEURONS, -1), 0, time.time()

    def save(path, k, **more):
        np.savez(path, **more, **{f"p{i}": p for i, p in enumerate(net.p)})

    for k in range(1, batches + 1):
        at = SEES + (k - 1) * BATCH
        some = np.asarray(d[at - SEES:at + BATCH])
        x, y = np.lib.stride_tricks.sliding_window_view(some[:-1], SEES), some[SEES:].astype(np.int64)
        chances, X, h = net.guess(x)
        right[k - 1] = (chances.argmax(1) == y).sum()
        on = h > 0
        count += on.sum(0)
        new = on.any(0) & (first < 0)
        first[new] = at + on.argmax(0)[new]
        net.learn(chances, X, h, y)
        if k % (10 if k <= 2000 else 100) == 0 or k == batches:
            read.append(k * BATCH)
            fired.append((count / ((k - since) * BATCH)).astype(np.float32))
            count[:], since = 0, k
        if k % 1000 == 0 and k // 1000 in o.keep:
            save(o.out.replace(".npz", f"-{k // 1000}M.npz"), k)
        if k % 1000 == 0 or k == batches:
            save(o.out, k, right=right[:k], read=read, fired=np.array(fired), first=first)
            print(f"{k * BATCH / 1e6:.0f}M digits | {right[max(0, k - 1000):k].mean() / BATCH:.3%} of the last million right | "
                  f"{fired[-1].sum():.3f} neurons fire per digit | {time.time() - t:.0f} s", flush=True)
