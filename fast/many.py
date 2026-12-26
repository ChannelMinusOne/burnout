"""Twenty nets instead of one. Each job takes one net from its first digit to its last. Files that are already there are skipped.

    python many.py pi.npy counting.npy out --seeds 101 102 103 --jobs new pi random long mixed rate

new      10 million digits of the easy number, nothing before
pi       100 million digits of pi. After 1, 3, 10, 30 and 100 million a copy goes on to the easy number for 10 million digits.
         One more copy of the last one first gets 26 random neurons reset. At the end the net itself reads the easy number too,
         with its optimizer as it is.
random   100 million random digits, different ones for every net, then the easy number
long     the burnt-out net of the pi job, on the easy number for 100 million digits instead of 10
mixed    100 million digits in blocks of 1,000. Every 10th, 100th or 1,000th block is the easy number, the others are pi. Then the easy number.
fresh    100 million digits of the easy number, nothing before
billion  1,000 million digits of pi. After 100, 300 and 1,000 million a copy goes on to the easy number for 100 million digits.
practice like mixed, with every 10th or every 2nd block from the easy number. Also counts what was right by place in the number:
         the first digit, the second and so on.
said     practice with every 10th block once more, keeping every guess on the easy number, and the weights every ten million digits
cure     1,000 million digits of pi, then 26 random neurons get reset, then the easy number for 100 million digits
slow     1,000 million digits of pi with a learning rate of 0.0003. After 100, 300 and 1,000 million a copy goes on to the easy number.
rate     100 million digits of pi with a learning rate of 0.0003, 0.001 or 0.005 instead of 0.002, then the easy number at the same rate

A copy keeps the weights and starts with a fresh optimizer. "Frozen" means learning off, on digits 100,000,001 to 102,000,000."""
import argparse
import os
import time

import numpy as np
from net_fast import NEURONS, STEP, WINDOW, Net

M = 1000  # blocks in a million digits
ALL = 100 * M - 1  # what fits in the first 100 million


def block(d, k):
    return d[k * STEP:k * STEP + STEP + WINDOW]


class Lights:
    """How often each neuron fired since the last look: every 10,000 digits up to two million, every 100,000 up to 100 million, then every million."""

    def __init__(self):
        self.at, self.fired, self.silent = [], [], []

    def look(self, net, k):
        if k % (10 if k <= 2 * M else 100 if k <= 100 * M else M) == 0:
            n = k * STEP - (self.at[-1] if self.at else 0)
            self.at.append(k * STEP)
            self.fired.append(np.ceil(net.fired / n * 65535).astype(np.uint16))  # rounded up, so one firing never becomes none
            self.silent.append(net.silent / n)
            net.fired[:], net.silent = 0, 0

    def out(self, name=""):
        return {f"lights_at{name}": np.array(self.at), f"lights_fired{name}": np.array(self.fired), f"lights_silent{name}": np.array(self.silent, np.float32)}


def read(net, d, blocks, start=0, lights=None):
    """Guess, then learn, block after block. How many of each 1,000 were right."""
    right = np.zeros(blocks, np.uint16)
    for k in range(blocks):
        some = block(d, start + k)
        net.guess(some)
        right[k] = net.learn(some)
        if lights:
            lights.look(net, start + k + 1)
    return right


def copy(net, seed, reset=0):
    new = Net(seed, net.rate)
    w = net.get()
    if reset:
        r = np.random.default_rng([seed, 99])
        these = np.sort(r.choice(NEURONS, reset, replace=False))
        w[0][:, these] = (r.standard_normal((10 * WINDOW, reset)) / WINDOW ** .5).astype(np.float32)
        w[1][these], w[2][these] = 0, 0
    new.set(*w)
    return new


def frozen(net, d, blocks=2 * M):
    net = copy(net, 0)
    said, right = np.zeros(10, np.int64), 0
    for k in range(100 * M, 100 * M + blocks):
        some = d[k * STEP - WINDOW:k * STEP + STEP]
        best = net.guess(some).argmax(1)[net.slot]
        said += np.bincount(best, minlength=10)
        right += int((best == some[WINDOW:]).sum())
    return dict(frozen_right=right, frozen_fired=net.fired.copy(), frozen_silent=net.silent, frozen_said=said)


def new(seed, pi, easy):
    return dict(easy_0=read(Net(seed), easy, 10 * M))


def on_pi(seed, pi, easy):
    net, out, lights, at = Net(seed), {}, Lights(), 0
    right = []
    for stop in (1, 3, 10, 30, 100):
        to = min(stop * M, ALL)
        right.append(read(net, pi, to - at, at, lights))
        at = to
        out |= {f"{k}_{stop}": v for k, v in frozen(net, pi).items()}
        out[f"easy_{stop}"] = read(copy(net, seed), easy, 10 * M)
    out["easy_reset"] = read(copy(net, seed, 26), easy, 10 * M)
    out |= dict(right=np.concatenate(right), **lights.out(), **{f"p{i}": p for i, p in enumerate(net.get())})
    out["easy_same_optimizer"] = read(net, easy, 10 * M)
    return out


def on_random(seed, pi, easy):
    d = np.random.default_rng([seed, 2026]).integers(0, 10, 102 * M * STEP, dtype=np.uint8)
    net, lights = Net(seed), Lights()
    right = read(net, d, ALL, 0, lights)
    return dict(right=right, **lights.out(), easy=read(copy(net, seed), easy, 10 * M), **frozen(net, d))


def on_and_on(seed, pi, easy):
    with np.load(os.path.join(OUT, f"pi-{seed}.npz")) as f:
        net, before = Net(seed), f["easy_100"]
        net.set(*(f[f"p{i}"] for i in range(4)))
    lights = Lights()
    right = read(net, easy, ALL, 0, lights)
    assert (right[:len(before)] == before).all()  # the first ten million are the ones we already have
    return dict(easy_long=right, **lights.out())


def fresh(seed, pi, easy):
    lights = Lights()
    return dict(easy_long=read(Net(seed), easy, ALL, 0, lights), **lights.out())


def billion(seed, pi, easy):
    net, out, lights, at, right = Net(seed), {}, Lights(), 0, []
    for stop in (100, 300, 1000):
        to = stop * M - 1  # one block short, as everywhere else
        right.append(read(net, pi, to - at, at, lights))
        at = to
        new, seen = copy(net, seed), Lights()
        out |= {f"easy_{stop}": read(new, easy, ALL, 0, seen), **seen.out(f"_easy_{stop}")}
    return dict(right=np.concatenate(right), **lights.out(), **out)


def mixed(seed, pi, easy):
    out = {}
    for every in (10, 100, 1000):
        net, lights, right, given = Net(seed), Lights(), np.zeros(ALL, np.uint16), 0
        for k in range(ALL):
            if (k + 1) % every:
                some = block(pi, k)
            else:
                some = block(easy, given)
                given += 1
            net.guess(some)
            right[k] = net.learn(some)
            lights.look(net, k + 1)
        out |= {f"right_{every}": right, **lights.out(f"_{every}"), f"easy_{every}": read(copy(net, seed), easy, 10 * M, given)}
        out |= {f"{k}_{every}": v for k, v in frozen(net, pi).items()}
    return out


def places(first, count):
    """For digits of the easy number: how many digits their number has, and which of them this one is, both from 0."""
    i, long, place, start = np.arange(first, first + count), np.zeros(count, np.int64), np.zeros(count, np.int64), 0
    for n in range(1, 9):
        end = start + 9 * 10 ** (n - 1) * n
        these = (i >= start) & (i < end)
        long[these], place[these], start = n - 1, (i[these] - start) % n, end
    return long, place


def practice(seed, pi, easy):
    out = {}
    for every in (10, 2):
        net, lights, right, given = Net(seed), Lights(), np.zeros(ALL, np.uint16), 0
        ok, all_ = np.zeros((100, 8, 8), np.int64), np.zeros((100, 8, 8), np.int64)  # million digits read, length of the number, place
        for k in range(ALL):
            if (k + 1) % every:
                some = block(pi, k)
                net.guess(some)
                right[k] = net.learn(some)
            else:
                some = block(easy, given)
                hit = net.guess(some).argmax(1)[net.slot] == some[WINDOW:]
                right[k] = net.learn(some)
                assert hit.sum() == right[k]
                where = (k // M, *places(given * STEP + WINDOW, STEP))
                np.add.at(ok, where, hit)
                np.add.at(all_, where, 1)
                given += 1
            lights.look(net, k + 1)
        out |= {f"right_{every}": right, **lights.out(f"_{every}"), f"place_right_{every}": ok, f"place_all_{every}": all_}
    return out


def said(seed, pi, easy):
    net, right, given, words, w = Net(seed), np.zeros(ALL, np.uint16), 0, np.zeros((ALL // 10, STEP), np.uint8), []
    for k in range(ALL):
        some = block(pi, k) if (k + 1) % 10 else block(easy, given)
        z = net.guess(some)
        if (k + 1) % 10 == 0:
            words[given] = z.argmax(1)[net.slot]
            given += 1
        right[k] = net.learn(some)
        if (k + 1) % (10 * M) == 0 or k + 1 == ALL:
            w.append(net.get())
    return dict(right_10=right, said_10=words, **{f"p{i}": np.array([x[i] for x in w]) for i in range(4)})


def cure(seed, pi, easy):
    net, lights = Net(seed), Lights()
    right = read(net, pi, 1000 * M - 1)
    out = dict(right=right, easy_none=read(copy(net, seed), easy, 10 * M), **{f"p{i}": p for i, p in enumerate(net.get())})
    return out | dict(easy_reset=read(copy(net, seed, 26), easy, ALL, 0, lights), **lights.out())


def slow(seed, pi, easy):
    net, out, right, at = Net(seed, .0003), {}, [], 0
    for stop in (100, 300, 1000):
        to = stop * M - 1
        right.append(read(net, pi, to - at, at))
        at = to
        out[f"easy_{stop}"] = read(copy(net, seed), easy, 10 * M)
    return dict(right=np.concatenate(right), **out)


def rates(seed, pi, easy):
    out = {}
    for rate in (.0003, .001, .005):
        net, lights = Net(seed, rate), Lights()
        out |= {f"right_{rate}": read(net, pi, ALL, 0, lights), **lights.out(f"_{rate}"), f"easy_{rate}": read(copy(net, seed), easy, 10 * M)}
        out |= {f"{k}_{rate}": v for k, v in frozen(net, pi).items()}
        out[f"new_{rate}"] = read(Net(seed, rate), easy, 10 * M)
    return out


if __name__ == "__main__":
    a = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    a.add_argument("pi")
    a.add_argument("easy")
    a.add_argument("out")
    a.add_argument("--seeds", type=int, nargs="+", required=True)
    a.add_argument("--jobs", nargs="+", default=["new", "pi", "random"])
    o = a.parse_args()
    pi, easy = (np.asarray(np.load(p, mmap_mode="r")) for p in (o.pi, o.easy))
    OUT = o.out
    os.makedirs(OUT, exist_ok=True)
    for job in o.jobs:
        for seed in o.seeds:
            path, t = os.path.join(o.out, f"{job}-{seed}.npz"), time.time()
            if os.path.exists(path):
                continue
            r = {"new": new, "pi": on_pi, "random": on_random, "long": on_and_on, "mixed": mixed, "rate": rates, "fresh": fresh, "billion": billion, "practice": practice, "said": said, "cure": cure, "slow": slow}[job](seed, pi, easy)
            np.savez_compressed(path + ".tmp.npz", **r)
            os.replace(path + ".tmp.npz", path)
            second = {k: round(float(v[M:2 * M].mean()) / 10, 2) for k, v in r.items() if k.startswith("easy")}
            print(f"{job} {seed} | second million of the easy number, % right: {second} | {time.time() - t:.0f} s", flush=True)
