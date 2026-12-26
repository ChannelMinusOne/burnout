"""Draws the two charts of the page from the tables of after.py, each in a wide version and in one for phones.

    python chart.py ../results .."""
import csv
import math
import os
import statistics
import sys

tables, out = sys.argv[1:3]
YELLOW, WHITE, GREY, LINE, DARK = "#f5c542", "#eceff1", "#a3abb4", "#2b3138", "#626b75"
HEAD = '<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {} {}" font-family="system-ui, Segoe UI, Roboto, sans-serif" font-size="{}" fill="{}">'


def read(name):
    return list(csv.DictReader(open(os.path.join(tables, name), encoding="utf-8")))


def save(name, lines):
    with open(os.path.join(out, name), "w", encoding="utf-8", newline="\n") as f:
        f.write("\n".join(lines) + "\n</svg>\n")


def text(x, y, words, **more):
    return f'<text x="{x:.1f}" y="{y:.1f}"' + "".join(f' {k.replace("_", "-")}="{v}"' for k, v in more.items()) + f">{words}</text>"


def back(name, W, left, right, never, top, step, r, big, normal, small, columns):
    """One dot for every net: how many digits of the easy number it needed until 100,000 in a row were 99% right."""
    rows = read("coming-back.csv")
    names = [("nothing", "no π at all", ""), ("pi 100M", "100 million", "digits of π"), ("pi 300M", "300 million", "digits of π"), ("pi 1000M", "1 billion", "digits of π"),
             ("pi 1000M, 26 reset", "1 billion, then", "26 new neurons")]
    low, high = math.log10(.3), 2
    x = lambda v: left + (math.log10(v) - low) / (high - low) * (right - left)
    foot = top + step * (len(names) - 1) + step * .52
    s = [HEAD.format(W, round(foot + 3.6 * small), normal, GREY), "<title>How many digits of the easy number each net needed until it got 99% of them right, by how much π it had read before</title>"]
    for v, label in ((1, "1 million"), (10, "10"), (100, "100")) if W < 500 else ((1, "1 million"), (10, "10 million"), (100, "100 million")):
        s.append(f'<path d="M{x(v):.1f} {top * .2:.0f}V{foot:.0f}" stroke="{LINE}" stroke-width="2"/>' + text(x(v), foot + 1.5 * small, label, text_anchor="middle", font_size=small))
    s.append(text(never, foot + 1.5 * small, "didn't", text_anchor="middle", font_size=small))
    for j, (before, one, two) in enumerate(names):
        these = [q for q in rows if q["before"] == before]
        took = sorted(x(float(q["back_above_99_after"]) / 1e6) for q in these if q["back_above_99_after"])
        y, lost = top + j * step, len(these) - len(took)
        s += [text(0, y - normal * .5, f"{len(took)} of {len(these)}", font_size=big, font_weight=600, fill=YELLOW), text(0, y + normal * .8, one), text(0, y + normal * 2, two)]
        groups = []
        for v in took:  # dots closer than a dot is wide go into one stack
            if groups and v - statistics.mean(groups[-1]) < 2 * r + 1:
                groups[-1].append(v)
            else:
                groups.append([v])
        for g in groups:
            wide, middle = 1 + (len(g) > 7) + (len(g) > 14), statistics.mean(g)
            for q in range(len(g)):
                cx, cy = middle + (q % wide - (wide - 1) / 2) * (2 * r + 1), y + (q // wide - (len(g) - 1) // wide / 2) * (2 * r + 1)
                s.append(f'<circle cx="{cx:.1f}" cy="{cy:.1f}" r="{r}" fill="{YELLOW}" fill-opacity=".85"/>')
        for q in range(lost):
            cx, cy = never + (q % columns - (min(columns, lost) - 1) / 2) * (2 * r + 3), y + (q // columns - (lost - 1) // columns / 2) * (2 * r + 3)
            s.append(f'<circle cx="{cx:.1f}" cy="{cy:.1f}" r="{r - 1}" fill="none" stroke="{DARK}" stroke-width="{2 if r > 5 else 1.5}"/>')
    s.append(text(left if W > 500 else 0, foot + 3.2 * small, "digits it needed until it got 99% of them right", font_size=small))
    save(name, s)


def practice(name, W, left, foot, normal, small, big):
    """The nets that got a thousand digits of counting after every nine thousand of π: the last digit of a number, the first five, and how many nets got the last one back."""
    rows, back_again, phone = read("counting-up.csv"), [0] * 9, W < 500
    for q in read("last-digit.csv"):
        back_again[int(q["first_digit"]) - 1] += q["numbers_until_99"] != ""
    right, top = W - 8, 16
    x = lambda n: left + (n - 100_000) / 900_000 * (right - left)
    y = lambda v: foot - v / 100 * (foot - top)
    under = foot + 1.9 * small + (1.7 * small if phone else 0)
    s = [HEAD.format(W, round(under + 2.6 * normal + big), normal, GREY), "<title>Share of the digits of six-digit numbers guessed right while practicing: the first five stay near 100%, the last one collapses at every new first digit and comes back less and less</title>"]
    for v in (0, 50, 100):
        s.append(f'<path d="M{left} {y(v):.0f}H{right}" stroke="{LINE}" stroke-width="2"/>' + text(left - 8, y(v) + normal * .35, f"{v}%", text_anchor="end"))
    for k in range(10):
        s.append(f'<path d="M{x((k + 1) * 100_000):.1f} {foot - 6}v12" stroke="{DARK}" stroke-width="2"/>')
    if phone:
        s.append(text(left, foot + 3.2 * small, "first digit of the numbers", font_size=small))
    for k in range(9):
        middle = x((k + 1) * 100_000 + 50_000)
        s += [text(middle, foot + 1.6 * small, k + 1 if phone else f"{k + 1}00,000s", text_anchor="middle", font_size=small),
              text(middle, under + 1.9 * normal + big, back_again[k], text_anchor="middle", font_size=big, font_weight=600, fill=YELLOW if back_again[k] else DARK)]
    s.append(text(0 if phone else left, under + 1.7 * normal, "of the twenty nets, this many got the last digit back:"))
    for key, colour in (("first_five_right", WHITE), ("last_digit_right", YELLOW)):
        points = " L".join(f"{x(int(q['from']) + 1250):.1f} {y(float(q[key])):.1f}" for q in rows)
        s.append(f'<path d="M{points}" fill="none" stroke="{colour}" stroke-width="{2 if phone else 3}" stroke-linejoin="round" stroke-linecap="round"/>')
    s += [text(right, y(100) + 1.6 * normal, "first five digits: copy", text_anchor="end", fill=WHITE), text(right, y(66), "last digit: add 1", text_anchor="end", fill=YELLOW)]
    save(name, s)


back("back.svg", 700, 214, 560, 636, 74, 118, 5.6, 32, 20, 18, 5)
back("back-phone.svg", 400, 122, 322, 374, 50, 88, 3.6, 22, 14.5, 13.5, 4)
practice("practice.svg", 700, 66, 350, 18, 15, 28)
practice("practice-phone.svg", 400, 48, 250, 14.5, 13.5, 20)
