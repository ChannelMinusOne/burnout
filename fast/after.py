"""Tables for questions 17 to 23, from the files of many.py.

    python after.py out ../results [coming_back practice last_digit first_digit asleep]

coming-back.csv   one line for every net and every amount of π before the easy number
practice.csv      the nets that got every 10th or every 2nd block from the easy number: right in each million digits, by place in the number
last-digit.csv    the same nets (every 10th block): in which hundred thousand they got the last digit of the numbers right again, and after how many numbers
counting-up.csv   the same nets: right on the first five digits and on the last one while they count from 100,000 to 999,999, medians
first-digit.csv   the same nets at five moments, learning off: right on the last digit and on the first five, when only the first digit of the numbers is another one
asleep.csv        the same nets at ten moments, learning off: on how many digits of π, and of the counting, not one of the 256 neurons fires"""
import csv
import glob
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(HERE))
from digits import counting
from net_fast import STEP, WINDOW, Net

M, EIGHT = 1000, 68_888_889  # blocks in a million digits; where the numbers with eight digits start
folder, out = sys.argv[1:3]
os.makedirs(out, exist_ok=True)


def files(job):
    return {int(p[-7:-4]): p for p in sorted(glob.glob(os.path.join(folder, f"{job}-*.npz")))}


def back(right, start=0):
    """After how many digits 100,000 in a row were at least 99% right."""
    w = np.convolve(right[start:].astype(int), np.ones(100, int), "valid")
    i = np.flatnonzero(w >= 99_000)
    return int(start + i[0] + 100) * 1000 if len(i) else None


def line(before, seed, right, lights):
    eight = EIGHT // 1000 + 1  # the first block with nothing but eight-digit numbers
    first, again = back(right), back(right, eight)
    lights = lights.astype(float) / 65535
    return dict(before=before, seed=seed, back_above_99_after=first or "", after_the_eighth_digit=again - EIGHT if again else "", neurons_at_work_at_the_end=int((lights[-1] > .01).sum()),
                neurons_that_never_fired=int((lights.max(0) == 0).sum()), best_100000=round(np.convolve(right, np.ones(100), "valid").max() / 1000, 3),
                **{f"million_{i}": round(right[(i - 1) * M:i * M].mean() / 10, 3) for i in (1, 2, 5, 10, 20, 50)}, last_ten_million=round(right[-10 * M:].mean() / 10, 4))


def write(name, rows):
    with open(os.path.join(out, name), "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, list(rows[0]), lineterminator="\n")
        w.writeheader()
        w.writerows(rows)
    print(name, len(rows))


def coming_back():
    rows = []
    for seed, p in files("fresh").items():
        with np.load(p) as f:
            rows.append(line("nothing", seed, f["easy_long"], f["lights_fired"]))
    for stop in (100, 300, 1000):
        for seed, p in files("billion").items():
            with np.load(p) as f:
                rows.append(line(f"pi {stop}M", seed, f[f"easy_{stop}"], f[f"lights_fired_easy_{stop}"]))
    for seed, p in files("cure").items():
        with np.load(p) as f:
            rows.append(line("pi 1000M, 26 reset", seed, f["easy_reset"], f["lights_fired"]))
    write("coming-back.csv", rows)
    for name in dict.fromkeys(r["before"] for r in rows):
        r = [x for x in rows if x["before"] == name]
        a, b = ([x[k] / 1e6 for x in r if x[k] != ""] for k in ("back_above_99_after", "after_the_eighth_digit"))
        print(f"{name:20} back {len(a)} of {len(r)}, median {np.median(a):.2f} million ({min(a):.2f} to {max(a):.2f}) | after the eighth digit {len(b)} of {len(r)}, median {np.median(b):.2f} ({min(b):.2f} to {max(b):.2f})"
              f" | at work at the end: median {np.median([x['neurons_at_work_at_the_end'] for x in r]):.0f}, {min(x['neurons_at_work_at_the_end'] for x in r)} to {max(x['neurons_at_work_at_the_end'] for x in r)}"
              f" | no neuron ever fired: {sum(x['neurons_that_never_fired'] == 256 for x in r)}")


def practice():
    rows, nets = [], files("practice")
    for every in (10, 2):
        ok, seen = [], []
        for p in nets.values():
            with np.load(p) as f:
                ok.append(f[f"place_right_{every}"])
                seen.append(f[f"place_all_{every}"])
        ok, seen = np.array(ok, float), np.array(seen, float)
        for m in range(100):
            long = int(seen[0, m].sum(1).argmax())  # the length most of the numbers in this million have
            places = 100 * ok[:, m, long, :long + 1] / seen[:, m, long, :long + 1]
            every_net = 100 * ok[:, m].sum((1, 2)) / seen[:, m].sum((1, 2))
            rows.append(dict(easy_block=f"1 in {every}", million=m + 1, digits_in_the_number=long + 1, right_median=round(np.median(every_net), 2), right_lowest=round(every_net.min(), 2), right_highest=round(every_net.max(), 2),
                             **{f"place_{i + 1}": round(np.median(places[:, i]), 2) if i <= long else "" for i in range(8)}))
    write("practice.csv", rows)


def last_digit():
    six, rows, lines, nets = 488_889, [], [], files("said")  # where the six-digit numbers start; every net has seen all of them after 58.9 million digits
    easy = counting(10 * M * STEP + WINDOW)
    for seed, p in nets.items():
        with np.load(p) as f:
            said = f["said_10"].ravel()
        all_six = (said[six - WINDOW:][:5_400_000] == easy[six:][:5_400_000]).reshape(-1, 6)  # 100,000 to 999,999
        lines.append([all_six[:, :5].mean(1).reshape(-1, 2500).mean(1), all_six[:, 5].reshape(-1, 2500).mean(1)])
        hit = all_six[:, 5].astype(int)
        for k in range(9):
            w = np.convolve(hit[k * 100_000:(k + 1) * 100_000], np.ones(1000, int), "valid")
            i = np.flatnonzero(w >= 990)
            rows.append(dict(seed=seed, first_digit=k + 1, best_1000_in_a_row=w.max() / 10, first_1000=w[0] / 10, numbers_until_99=int(i[0]) + 1000 if len(i) else "", last_2500=round(hit[(k + 1) * 100_000 - 2500:(k + 1) * 100_000].mean() * 100, 1)))
    write("last-digit.csv", rows)
    for k in range(1, 10):
        r = [x for x in rows if x["first_digit"] == k]
        v = [x["numbers_until_99"] for x in r if x["numbers_until_99"] != ""]
        print(f"{k}00,000s: {len(v)} of {len(r)} got the last digit back" + (f", after {np.median(v):,.0f} numbers (median)" if v else "") + f" | in the first 1,000: {np.median([x['first_1000'] for x in r]):.1f}%")

    middle = np.median(lines, 0) * 100
    write("counting-up.csv", [{"from": 100_000 + 2500 * i, "first_five_right": round(a, 2), "last_digit_right": round(b, 2)} for i, (a, b) in enumerate(middle.T)])


def first_digit():
    rows, nets = [], files("said")
    for seed, p in nets.items():
        with np.load(p) as f:
            w = [f[f"p{i}"] for i in range(4)]
        for at, now in ((10, 1), (20, 3), (30, 5), (40, 6), (50, 8)):
            net = Net(seed)
            net.set(*(x[at // 10 - 1] for x in w))
            for first in range(1, 10):  # the other five digits are the same in all nine
                d = np.concatenate([np.frombuffer(b"%d" % (first * 100_000 + 40_000 + i), np.uint8) - 48 for i in range(-4, 1000)])
                hit = np.concatenate([net.guess(d[k:k + STEP + WINDOW]).argmax(1)[net.slot] == d[k + WINDOW:k + STEP + WINDOW] for k in range(0, 6000, STEP)]).reshape(-1, 6).mean(0) * 100
                rows.append(dict(seed=seed, million_digits_read=at, counting_in=now * 100_000, first_digit=first, last_digit_right=round(hit[5], 2), first_five_right=round(hit[:5].mean(), 2)))
    write("first-digit.csv", rows)
    for at in (10, 20, 30, 40, 50):
        print(f"{at} million, medians for first digit 1 to 9:", *(f"{np.median([x['last_digit_right'] for x in rows if x['million_digits_read'] == at and x['first_digit'] == k]):.0f}%" for k in range(1, 10)))


def asleep():
    words = np.fromfile(os.path.join(os.path.dirname(HERE), "data", "pi", "5.bin"), "<u4")  # a million digits of π that all of them had read, nine to a word
    pi, easy = np.stack([words // 10 ** k % 10 for k in range(8, -1, -1)], 1).ravel(), counting(10 * M * STEP + WINDOW)
    dice, rows, million = np.random.default_rng(1), [], M * STEP

    def look(d, at):
        x = np.zeros((len(at), WINDOW * 10), np.float32)
        for k in range(WINDOW):
            x[np.arange(len(at)), k * 10 + d[at + k]] = 1
        return x

    on_pi = look(pi, dice.integers(0, len(pi) - WINDOW, 20_000))
    on_easy = [look(easy, dice.integers(i * million, (i + 1) * million, 20_000)) for i in range(10)]  # the last million digits of counting it had seen
    for seed, p in files("said").items():
        with np.load(p) as f:
            w, b = f["p0"], f["p1"]
        for i in range(10):
            fires = [(x @ w[i] + b[i] > 0) for x in (on_pi, on_easy[i])]
            work = [f.mean(0) > .01 for f in fires]
            rows.append(dict(seed=seed, million_digits_read=10 * (i + 1), pi_none_firing=round((~fires[0].any(1)).mean() * 100, 2), counting_none_firing=round((~fires[1].any(1)).mean() * 100, 2),
                             neurons_at_work_on_pi=int(work[0].sum()), neurons_at_work_on_counting=int(work[1].sum())))
    write("asleep.csv", rows)
    for at in range(10, 101, 10):
        m = {k: np.median([x[k] for x in rows if x["million_digits_read"] == at]) for k in rows[0]}
        print(f"{at} million: no neuron fires on {m['pi_none_firing']:.1f}% of π and {m['counting_none_firing']:.1f}% of the counting | neurons at work: {m['neurons_at_work_on_pi']:.0f} and {m['neurons_at_work_on_counting']:.0f} (medians)")


for part in sys.argv[3:] or ["coming_back", "practice", "last_digit", "first_digit", "asleep"]:
    globals()[part]()
