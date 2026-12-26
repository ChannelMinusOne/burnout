"""The network of net.py, with the arithmetic in net.c. Same numbers, much faster."""
import ctypes
import os
import sys

os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
lib = ctypes.CDLL(os.path.join(HERE, "net.dll" if sys.platform == "win32" else "net.so"))
WINDOW, NEURONS, STEP, TILES, ROWS = 24, 256, 1000, 16, 251
CUT = np.array([448, 288, 264], np.int32)  # how OpenBLAS splits 1000 inputs on a CPU with AVX-512


def at(a):
    return ctypes.c_void_p(a.ctypes.data)


class Net:
    def __init__(s, seed=1, rate=.002):
        r = np.random.default_rng(seed)
        s.rate, s.silent = rate, 0
        s.h, s.on = np.zeros((TILES, STEP, 16), np.float32), np.zeros((TILES, STEP), np.uint16)
        s.z, s.slot, s.fired = np.zeros((STEP + 1, 10), np.float32), np.zeros(STEP, np.int32), np.zeros(NEURONS, np.int32)
        s.set((r.standard_normal((10 * WINDOW, NEURONS)) / WINDOW ** .5).astype(np.float32), np.zeros(NEURONS, np.float32),
              np.zeros((NEURONS, 10), np.float32), np.zeros(10, np.float32))

    def set(s, w1, b1, w2, b2):
        """Takes the weights in net.py's shapes and forgets everything the optimizer knew."""
        rows = np.concatenate([w1, b1[None], w2.T]).astype(np.float32)  # 251 rows, 256 neurons wide
        s.p = np.concatenate([rows.reshape(ROWS, TILES, 16).transpose(1, 0, 2).ravel(), b2, np.zeros(6)]).astype(np.float32)
        assert len(s.p) == lib.size()
        s.m, s.v, s.steps = np.zeros_like(s.p), np.zeros_like(s.p), 0
        s.a = {k: at(getattr(s, k)) for k in ("p", "m", "v", "h", "on", "z", "slot", "fired")}

    def get(s):
        rows = s.p[:-16].reshape(TILES, ROWS, 16).transpose(1, 0, 2).reshape(ROWS, NEURONS)
        return rows[:-11].copy(), rows[-11].copy(), rows[-10:].T.copy(), s.p[-16:-6].copy()

    def guess(s, digits):
        """digits: 1,024 in a row. Probabilities for the last 1,000, each from the 24 before it. All the inputs on which
        no neuron fires get the same ones, so they share the last row; s.slot has the row of every input.
        The answer is overwritten by the next call."""
        a = s.a
        n = lib.forward(a["p"], at(digits), a["h"], a["on"], a["z"], a["slot"], a["fired"])
        lib.softmax(a["z"], n + 1)
        s.silent += STEP - n
        return s.z[:n + 1]

    def learn(s, digits):
        """One step of Adam from the last guess, which must have been about these digits. Returns how many of the 1,000 were right."""
        a = s.a
        s.steps += 1
        k = s.rate * (1 - .999 ** s.steps) ** .5 / (1 - .9 ** s.steps)
        return lib.learn(a["p"], a["m"], a["v"], at(digits), a["h"], a["on"], a["z"], a["slot"], ctypes.c_float(k), at(CUT))
