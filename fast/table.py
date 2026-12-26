"""Turns the files of many.py into one table and checks what PROTOCOL.md predicted for the twenty nets.

    python table.py out ../results/twenty-nets.csv"""
import csv
import glob
import os
import sys

import numpy as np

M = 1000


def share(right, first, last):
    """% right from this million to that one, counted from 1."""
    return float(right[(first - 1) * M:last * M].mean()) / 10


def mann_whitney(a, b):
    """Exact two-sided p for two groups without ties; ties count half."""
    n, m = len(a), len(b)
    u = sum((x > y) + .5 * (x == y) for x in a for y in b)
    ways = np.zeros((n + 1, n * m + 1), object)
    ways[0, 0] = 1
    for j in range(1, n + m + 1):  # how many ways to pick ranks with each U
        for i in range(min(j, n), 0, -1):
            for v in range(n * m, -1, -1):
                w = v - (j - i)
                if 0 <= w and ways[i - 1, w]:
                    ways[i, v] += ways[i - 1, w]
    total = sum(ways[n])
    low = min(u, n * m - u)
    return min(1.0, float(2 * sum(ways[n][:int(low) + 1]) / total))


folder, out = sys.argv[1], sys.argv[2]
rows, two = [], {}
for path in sorted(glob.glob(os.path.join(folder, "*-*.npz"))):
    job, seed = os.path.basename(path)[:-4].rsplit("-", 1)
    with np.load(path) as f:
        f = {k: f[k] for k in f.files}
    for key in [k for k in f if k.startswith("easy") or k.startswith("new_")]:
        r, tail = f[key], key.split("_", 1)[1] if "_" in key else ""
        name = {"new": "new", "random": "random", "long": "pi 100M, long", "mixed": f"mixed 1 in {tail}", "rate": f"rate {tail}" + (" new" if key.startswith("new_") else "")}.get(job) or {
            "reset": "pi 100M, 26 reset", "same_optimizer": "pi 100M, same optimizer"}.get(tail, f"pi {tail}M")
        silent = {"new": None, "random": f.get("frozen_silent"), "pi": f.get(f"frozen_silent_{tail}")}.get(job, f.get(f"frozen_silent_{tail}"))
        fired = {"new": None, "random": f.get("frozen_fired"), "pi": f.get(f"frozen_fired_{tail}")}.get(job, f.get(f"frozen_fired_{tail}"))
        if key.startswith("new_"):
            silent = fired = None
        row = dict(before=name, seed=seed, **{f"million_{i}": round(share(r, i, i), 3) for i in range(1, 11)})
        row["last_ten_million"] = round(share(r, 91, 100), 3) if len(r) > 90 * M else ""
        row["frozen_no_neuron_fires_%"] = "" if silent is None else round(float(silent) / 2e4, 4)
        row["frozen_firings"] = "" if fired is None else int(fired.sum())
        row["frozen_neurons_that_fired"] = "" if fired is None else int(np.count_nonzero(fired))
        if job == "mixed":
            every = int(tail)
            r = f[f"right_{tail}"]
            these = np.arange(every - 1, len(r), every)
            row["easy_blocks_in_last_ten_million"] = round(float(r[these[these >= 90 * M]].mean()) / 10, 3)
        rows.append(row)
        two.setdefault(name, []).append(row)
names = ["before", "seed"] + [f"million_{i}" for i in range(1, 11)] + ["last_ten_million", "frozen_no_neuron_fires_%", "frozen_firings", "frozen_neurons_that_fired", "easy_blocks_in_last_ten_million"]
os.makedirs(os.path.dirname(os.path.abspath(out)), exist_ok=True)
with open(out, "w", newline="", encoding="utf-8") as f:
    w = csv.DictWriter(f, names, restval="", lineterminator="\n")
    w.writeheader()
    w.writerows(sorted(rows, key=lambda r: (r["before"], r["seed"])))
print(f"{'read before':26} nets   second million of the easy number: median, lowest, highest | no neuron fires on (median) | last ten million | easy blocks")
for name, r in sorted(two.items()):
    v = np.array([x["million_2"] for x in r])
    s, t, e = ([x[k] for x in r if x.get(k, "") != ""] for k in ("frozen_no_neuron_fires_%", "last_ten_million", "easy_blocks_in_last_ten_million"))
    print(f"{name:26} {len(v):4}   {np.median(v):7.2f} {v.min():7.2f} {v.max():7.2f} | under 90%: {(v < 90).sum():2} | " + " | ".join(f"{np.median(q):.2f}" if q else "-" for q in (s, t, e)))
if "pi 100M" in two and "random" in two:
    a, b = ([x["million_2"] for x in two[k]] for k in ("pi 100M", "random"))
    print(f"pi against random digits: Mann-Whitney p = {mann_whitney(a, b):.3f}")
