"""Stage 2F scenario generators.

Design note (critical for reproducing the S2 phenomenon in 2-D): the base
signal depends on x1 ONLY - x2 has no main effect, exactly like the inert
features of the 10-D study. The hidden +/-1.5 factor inside the region is
mean-zero. Consequently the tree-on-y candidate has a reason to split x1
(main effect) and no mean-visible reason to split x2: the corner blindness
transfers to 2-D and can be watched directly on the diagnostic sheets.

Data is seeded by (scenario, rep) only, so every cell-maker sees identical
datasets - all comparisons are paired.
"""

import numpy as np
import config as C

_SCEN_INDEX = {s: i for i, s in enumerate(C.SCENARIOS)}


def _base(X):
    return 1.2 * X[:, 0] + 0.5 * np.sin(2 * X[:, 0])


def region_mask(scenario, X):
    if scenario == "axis":
        return X[:, 0] > 0.2
    if scenario == "corner":
        return (X[:, 0] > 0.2) & (X[:, 1] > 0.2)
    if scenario == "diagonal":
        return X[:, 0] + X[:, 1] > 0.8
    return np.zeros(len(X), bool)


def gen(scenario, rep):
    rng = np.random.default_rng(
        [C.MASTER_SEED, 101, _SCEN_INDEX[scenario], rep])
    X = rng.uniform(-1, 1, (C.N_POINTS, C.N_FEATURES))
    y = _base(X)
    region = region_mask(scenario, X)
    hidden = np.zeros(C.N_POINTS)
    if region.any():
        hidden = np.where(rng.random(C.N_POINTS) < 0.5, -1.0, 1.0) * region
        y = y + C.LUMP_D * hidden
    if scenario == "smooth_hetero":
        sd = C.NOISE_SD * (1.0 + 1.0 * (X[:, 1] + 1) / 2)   # varies along x2
        y = y + sd * rng.standard_normal(C.N_POINTS)
    else:
        y = y + C.NOISE_SD * rng.standard_normal(C.N_POINTS)
    return X, y, region, hidden
