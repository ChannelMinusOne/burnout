"""Learning off: shows a net digits it has not read, counts how often its neurons fire and what it says.

    python frozen.py burnt-out.npz pi.npy 100000000 2000000

reads digits 100,000,001 to 102,000,000. With a fifth argument it also writes every firing to a csv file."""
import os
import sys

os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
import numpy as np

from net import NEURONS, SEES, Net, weights

path, digits, start, n = sys.argv[1], sys.argv[2], int(sys.argv[3]), int(sys.argv[4])
net = Net(1)
net.p = weights(path)
d = np.load(digits, mmap_mode="r")[start - SEES:start + n]
fired, said, right, rows = np.zeros(NEURONS, np.int64), np.zeros(10, np.int64), 0, []
for i in range(0, n, 20_000):
    some = np.asarray(d[i:i + SEES + 20_000])
    x, y = np.lib.stride_tricks.sliding_window_view(some[:-1], SEES), some[SEES:]
    chances, _, h = net.guess(x)
    best = chances.argmax(1)
    fired += (h > 0).sum(0)
    said += np.bincount(best, minlength=10)
    right += int((best == y).sum())
    for j in np.flatnonzero((h > 0).any(1)):
        rows.append((start + i + j + 1, "".join(map(str, x[j])), best[j], y[j], (h[j] > 0).sum()))
print(f"{n:,} digits, {right / n:.3%} right")
print(f"firings: {fired.sum():,} by {np.count_nonzero(fired)} of {NEURONS} neurons")
print("it said", {k: int(v) for k, v in enumerate(said) if v})
if len(sys.argv) > 5:
    with open(sys.argv[5], "w", newline="\n") as f:
        f.write("position,last_24_digits,said,was,neurons_firing\n")
        f.writelines(",".join(map(str, r)) + "\n" for r in rows)
