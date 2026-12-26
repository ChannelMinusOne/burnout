"""The three things our nets read, as arrays of digits.

    python digits.py pi 102000000 pi.npy          downloads 43 MB from Google's 100 trillion digit run
    python digits.py counting 100000000 counting.npy
    python digits.py random 100000000 random.npy
    python digits.py check pi.npy                 works out the first digits of pi again (needs gmpy2) and compares

All of them start right after the decimal point."""
import sys
import urllib.request

import numpy as np

GOOGLE = "https://storage.googleapis.com/pi100t/Pi%20-%20Dec%20-%20Chudnovsky/Pi%20-%20Dec%20-%20Chudnovsky%20-%200.ycd"


def pi(n):
    """The file is y-cruncher's compressed format: a text header, a zero byte, then 19 digits in every 8 bytes."""
    words = -(-n // 19)
    ask = urllib.request.Request(GOOGLE, headers={"Range": f"bytes=0-{8 * words + 4095}"})
    with urllib.request.urlopen(ask) as r:
        raw = r.read()
    start = raw.index(b"\0", raw.index(b"EndHeader")) + 1
    w, d = np.frombuffer(raw, "<u8", words, start), np.empty((words, 19), np.uint8)
    for i in range(18, -1, -1):
        w, d[:, i] = w // np.uint64(10), (w % np.uint64(10)).astype(np.uint8)
    return d.ravel()[:n]


def counting(n):
    """0.123456789101112..., every whole number in a row."""
    parts, have, length = [], 0, 1
    while have < n:
        first = 10 ** (length - 1)
        x = np.arange(first, first + min(9 * first, (n - have) // length + 1), dtype=np.int64)
        d = np.empty((len(x), length), np.uint8)
        for i in range(length - 1, -1, -1):
            x, d[:, i] = np.divmod(x, 10)
        parts.append(d.ravel())
        have += d.size
        length += 1
    return np.concatenate(parts)[:n]


def random(n):
    return np.random.default_rng(20261225).integers(0, 10, n, dtype=np.uint8)


def check(path, n=10_000_000):
    """Chudnovsky's formula with binary splitting."""
    from gmpy2 import isqrt, mpz

    def split(a, b):
        if b - a == 1:
            p = mpz(1) if a == 0 else mpz((6 * a - 5) * (2 * a - 1) * (6 * a - 1))
            q = mpz(1) if a == 0 else mpz(10939058860032000) * a ** 3
            t = p * (13591409 + 545140134 * a)
            return p, q, -t if a & 1 else t
        m = (a + b) // 2
        (p1, q1, t1), (p2, q2, t2) = split(a, m), split(m, b)
        return p1 * p2, q1 * q2, q2 * t1 + p1 * t2

    d = np.load(path, mmap_mode="r")[:n]
    _, q, t = split(0, len(d) // 14 + 2)
    ours = (q * 426880 * isqrt(mpz(10005) * mpz(10) ** (2 * (len(d) + 20)))) // t
    ours = np.frombuffer(ours.digits()[1:len(d) + 1].encode(), np.uint8) - 48
    print(f"first {len(d):,} digits:", "the same" if (ours == d).all() else "DIFFERENT")


if __name__ == "__main__":
    what, n = sys.argv[1], sys.argv[2]
    if what == "check":
        check(n)
    else:
        np.save(sys.argv[3], {"pi": pi, "counting": counting, "random": random}[what](int(n)))
