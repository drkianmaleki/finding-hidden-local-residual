"""10-D scenario generators (D5).

Data generation is seeded by (scenario, rep) ONLY, so every model in the zoo
sees the identical dataset for a given cell - model comparisons are paired
(D9/D10). The base signal is smooth; hidden structure adds +/- LUMP_D inside
the region from a binary factor absent from X.
"""

import numpy as np
import config as C

_SCEN_INDEX = {s: i for i, s in enumerate(C.SCENARIOS)}


def data_rng(scenario, rep):
    return np.random.default_rng(
        [C.MASTER_SEED, 101, _SCEN_INDEX[scenario], rep])


def _base(X):
    return 1.2 * X[:, 0] - 0.8 * X[:, 3] + 0.5 * np.sin(2 * X[:, 4])


def region_mask(scenario, X):
    if scenario == "axis":
        return X[:, 0] > 0.2
    if scenario == "corner":
        return (X[:, 0] > 0.2) & (X[:, 1] > 0.2)
    if scenario == "diagonal":
        return X[:, 0] + X[:, 1] > 0.8
    return np.zeros(len(X), bool)


def gen(scenario, rep):
    rng = data_rng(scenario, rep)
    X = rng.uniform(-1, 1, (C.N_POINTS, C.N_FEATURES))
    y = _base(X)
    region = region_mask(scenario, X)
    if region.any():
        hidden = np.where(rng.random(C.N_POINTS) < 0.5, -1.0, 1.0)
        y = y + C.LUMP_D * hidden * region
    if scenario == "smooth_hetero":
        sd = C.NOISE_SD * (1.0 + 1.0 * (X[:, 2] + 1) / 2)
        y = y + sd * rng.standard_normal(C.N_POINTS)
    else:
        y = y + C.NOISE_SD * rng.standard_normal(C.N_POINTS)
    return X, y, region
