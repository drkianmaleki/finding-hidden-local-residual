"""Window-level trigger statistics for the S1 calibration study.

Every statistic is computed on a 1-D array of residuals from one window/sbin.
Windows are standardized internally (mean 0, sd 1) before shape statistics;
the same per-window standardization is used in every stage of this study.

Statistic registry (name -> two-lump tail, heavy-tail tail):
    'lower'  fires when the statistic is unusually SMALL vs the Gaussian null
    'upper'  fires when unusually LARGE
    None     not used in that direction
"""

import numpy as np
import config as C

try:
    import diptest as _diptest
    HAVE_DIPTEST = True
except ImportError:
    HAVE_DIPTEST = False

_R_GRID = np.linspace(C.LAMDEG_R_GRID_START, C.LAMDEG_R_GRID_STOP,
                      C.LAMDEG_R_GRID_NUM)
_T_GRID = np.linspace(C.PHI_T_GRID_START, C.PHI_T_GRID_STOP,
                      C.PHI_T_GRID_NUM)

# name -> (two-lump direction, heavy-tail direction)
REGISTRY = {
    "det_H":       ("lower", "upper"),
    "lamdeg_min":  ("lower", None),
    "rephi_min":   ("lower", None),
    "kurtosis":    ("lower", "upper"),
    "skewness":    (None,    None),   # recorded, not a fire direction here
    "sig_mad":     ("lower", "upper"),
    "jarque_bera": ("upper", "upper"),
    "dip":         ("upper", None),
}

STAT_NAMES = list(REGISTRY.keys())


def standardize(x):
    x = np.asarray(x, dtype=float)
    mu = x.mean()
    sd = x.std()
    if sd == 0:
        return np.zeros_like(x)
    return (x - mu) / sd


def compute_stats(x):
    """Return dict of all statistics for one window of residuals."""
    n = len(x)
    z = standardize(x)

    m3 = np.mean(z ** 3)
    m4 = np.mean(z ** 4)
    kurt = m4
    skew = m3
    det_h = m4 - m3 ** 2 - 1.0        # Hankel determinant, standardized data

    # sigma / MAD (raw ratio; ~1.4826 for Gaussian)
    med = np.median(x)
    mad = np.median(np.abs(x - med))
    sig_mad = (x.std() / mad) if mad > 0 else np.inf

    # lambda_deg(r) = a - sqrt(b c) from bin counts of width DELTA around
    # 0, +r, -r (z already centered/scaled). Density estimates via counts/(n*D).
    D = C.LAMDEG_DELTA
    a = np.count_nonzero(np.abs(z) < D / 2) / (n * D)
    lam_vals = np.empty(len(_R_GRID))
    for i, r in enumerate(_R_GRID):
        b = np.count_nonzero(np.abs(z - r) < D / 2) / (n * D)
        c = np.count_nonzero(np.abs(z + r) < D / 2) / (n * D)
        lam_vals[i] = a - np.sqrt(b * c)
    lamdeg_min = float(lam_vals.min())
    r_star = float(_R_GRID[int(lam_vals.argmin())])

    # Empirical characteristic function, real part, min over t grid
    rephi = np.array([np.cos(t * z).mean() for t in _T_GRID])
    rephi_min = float(rephi.min())

    jb = n * (skew ** 2 / 6.0 + (kurt - 3.0) ** 2 / 24.0)

    if HAVE_DIPTEST:
        dip = float(_diptest.dipstat(x))
    else:
        dip = np.nan

    return {
        "det_H": det_h,
        "lamdeg_min": lamdeg_min,
        "rephi_min": rephi_min,
        "kurtosis": kurt,
        "skewness": skew,
        "sig_mad": sig_mad,
        "jarque_bera": jb,
        "dip": dip,
        "r_star": r_star,          # auxiliary; not a firing statistic
    }


def compute_stats_batch(windows):
    """windows: 2-D array (reps, n). Returns dict of 1-D arrays per statistic."""
    out = {k: np.empty(windows.shape[0]) for k in STAT_NAMES + ["r_star"]}
    for i in range(windows.shape[0]):
        s = compute_stats(windows[i])
        for k in out:
            out[k][i] = s[k]
    return out


def det_h_only(z):
    """Fast det H for pre-standardized z (used in Exp 3 permutation loops)."""
    m3 = np.mean(z ** 3)
    m4 = np.mean(z ** 4)
    return m4 - m3 ** 2 - 1.0
