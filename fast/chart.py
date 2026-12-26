"""Draws the twenty nets as dots, from the table of table.py.

    python chart.py ../results/twenty-nets.csv ../twenty.svg"""
import csv
import statistics
import sys

rows = list(csv.DictReader(open(sys.argv[1], encoding="utf-8")))
groups = [("0", "new"), ("1", "pi 1M"), ("3", "pi 3M"), ("10", "pi 10M"), ("30", "pi 30M"), ("100", "pi 100M")]
W, H, left, top, low = 700, 520, 66, 34, 420
step = (W - left - 10) / len(groups)
y = lambda v: low - v / 100 * (low - top)
out = [f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {W} {H}" font-family="system-ui, Segoe UI, Roboto, sans-serif" font-size="20" fill="#a3abb4">',
       "<title>Share of the easy number guessed right in its second million digits, by how much π the net had read before</title>"]
for v in (0, 50, 100):
    out.append(f'<path d="M{left} {y(v):.0f}H{W - 10}" stroke="#2b3138" stroke-width="2"/><text x="{left - 10}" y="{y(v) + 7:.0f}" text-anchor="end">{v}%</text>')
for i, (label, name) in enumerate(groups):
    v = [float(r["million_2"]) for r in sorted(rows, key=lambda r: r["seed"]) if r["before"] == name]
    x = left + step * (i + .5)
    for k, one in enumerate(v):
        out.append(f'<circle cx="{x + (k + .5 - len(v) / 2) * step * .72 / max(len(v), 1):.1f}" cy="{y(one):.1f}" r="5" fill="#f5c542" fill-opacity=".75"/>')
    if v:
        m = statistics.median(v)
        out.append(f'<path d="M{x - step * .42:.1f} {y(m):.1f}H{x + step * .42:.1f}" stroke="#eceff1" stroke-width="3"/>')
    out.append(f'<text x="{x:.1f}" y="{low + 34}" text-anchor="middle" font-size="24" fill="#eceff1">{label}</text>')
out.append(f'<text x="{(left + W) / 2:.0f}" y="{low + 72}" text-anchor="middle">million digits of π read before</text></svg>')
open(sys.argv[2], "w", encoding="utf-8", newline="\n").write("\n".join(out) + "\n")
