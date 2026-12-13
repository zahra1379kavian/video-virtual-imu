"""Prescribed peak lateral displacements, frequencies, and exposure times."""

from paths import WORK
import numpy as np

FPS, SECONDS = 30, 12
W, H = 960, 720
DIST = 3.45
F = np.hypot(W, H)
TIMES = np.arange(FPS * SECONDS) / FPS
AMPS = [1, 5, 20]
FREQS = [0.25, 0.5, 1.0, 1.5]
CASES = [
    (WORK / f"a{a}_f{f:g}", a, f)
    for a, f in [(0, 0)] + [(a, f) for a in AMPS for f in FREQS]
]
