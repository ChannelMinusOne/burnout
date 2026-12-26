"""Does net.c do exactly what net.py does? Runs both side by side and compares every probability and every weight, bit for bit.

    python check.py pi.npy 500                     500 steps with a new net
    python check.py counting.npy 500 burnt.npz     500 steps from these weights

On a CPU without AVX-512 numpy adds the thousand examples up in other pieces, so a difference in the last digits is normal there."""
import os
import sys
import time

sys.path[:0] = [os.path.dirname(os.path.abspath(__file__)), os.path.join(os.path.dirname(os.path.abspath(__file__)), "..")]
import net_fast
import numpy as np
from net import Net, weights

d, steps = np.asarray(np.load(sys.argv[1], mmap_mode="r")), int(sys.argv[2])
slow, fast = Net(1), net_fast.Net(1)
if len(sys.argv) > 3:
    slow.p = weights(sys.argv[3])
    fast.set(*slow.p)
took, first, gap, other = [0, 0], None, 0.0, 0
for k in range(steps):
    some = d[k * 1000:k * 1000 + 1024]
    t = time.perf_counter()
    x, y = np.lib.stride_tricks.sliding_window_view(some[:-1], 24), some[24:].astype(np.int64)
    a, X, h = slow.guess(x)
    slow.learn(a, X, h, y)
    u = time.perf_counter()
    b = fast.guess(some)
    right = fast.learn(some)
    took[0] += u - t
    took[1] += time.perf_counter() - u
    other += (a.argmax(1) == y).sum() != right
    same = [np.array_equal(a, b[fast.slot])] + [np.array_equal(p, q) for p, q in zip(slow.p, fast.get())]
    if not all(same):
        gap = max(gap, max(float(np.abs(p - q).max()) for p, q in zip(slow.p, fast.get())))
        if first is None:
            first = k + 1
            print(f"step {first} is the first that differs (probabilities, four sets of weights: {same})")
print(f"{steps} steps: " + ("identical bit for bit" if first is None else f"NOT identical, largest gap in a weight {gap:.2g}, another score in {other} steps")
      + f" | per step: net.py {took[0] / steps * 1e3:.2f} ms, net.c {took[1] / steps * 1e3:.2f} ms")
