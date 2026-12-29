"""Data generators for the S1 calibration study.

Window-level generators return arrays of shape (reps, n).
Map-level generators return (K, n_sbin) residual matrices plus metadata.
All take a numpy Generator; no global random state.
"""

import numpy as np
import config as C


# --------------------------- window-level ------------------------------------

def gen_null(rng, reps, n):
    """Pure Gaussian windows."""
    return rng.standard_normal((reps, n))


def gen_two_lump(rng, reps, n, d, w=0.5, s0=1.0):
    """w N(-d', s0^2) + (1-w) N(+d'', s0^2) with weighted mean zero, unit
    component sd; NOT pre-standardized (compute_stats standardizes per window).
    d is the half-separation between component means."""
    comp = rng.random((reps, n)) < w
    mu_a, mu_b = -d, d
    # shift so the weighted mean is 0
    m = w * mu_a + (1 - w) * mu_b
    x = np.where(comp, mu_a - m, mu_b - m) + s0 * rng.standard_normal((reps, n))
    return x


def gen_hetero(rng, reps, n, gamma):
    """In-window scale mixture: per-point sd Uniform[1-gamma, 1+gamma]."""
    scales = rng.uniform(1 - gamma, 1 + gamma, (reps, n))
    return scales * rng.standard_normal((reps, n))


def gen_contam(rng, reps, n, eps, kappa=None):
    """(1-eps) N(0,1) + eps N(0, kappa^2)."""
    if kappa is None:
        kappa = C.CONTAM_KAPPA
    is_out = rng.random((reps, n)) < eps
    x = rng.standard_normal((reps, n))
    x = np.where(is_out, kappa * x, x)
    return x


# --------------------------- map-level (Exp 3) --------------------------------

def _sbin_edges_centers():
    edges = np.linspace(-2.0, 2.0, C.N_SBINS + 1)
    centers = 0.5 * (edges[:-1] + edges[1:])
    return edges, centers


def _point_positions(rng, n_sbin):
    """Per-point feature positions, uniform within each sbin interval."""
    edges, centers = _sbin_edges_centers()
    pos = rng.uniform(edges[:-1, None], edges[1:, None],
                      (C.N_SBINS, n_sbin))
    return pos, centers


def gen_map_null(rng, n_sbin):
    _, centers = _sbin_edges_centers()
    return rng.standard_normal((C.N_SBINS, n_sbin)), centers


def gen_map_structure(rng, n_sbin):
    """Two-lump residuals whose half-separation grows with each POINT's |x1|
    beyond a knee, zero near the center - the pattern a model leaves behind
    when it misses an interaction - varying continuously within sbins."""
    pos, centers = _point_positions(rng, n_sbin)
    d = np.clip(np.abs(pos) - C.STRUCT_KNEE, 0.0, None) \
        * (C.STRUCT_DMAX / (2.0 - C.STRUCT_KNEE))
    sign = np.where(rng.random(pos.shape) < 0.5, -1.0, 1.0)
    x = sign * d + rng.standard_normal(pos.shape)
    return x, centers


def gen_map_smooth_hetero(rng, n_sbin):
    """Gaussian residuals with sd varying smoothly with each POINT's x1:
    sd = 1 + AMP*(x1/2)^2. Spatially coherent variance, no lumps; because sd
    varies WITHIN sbins too, per-sbin standardization cannot fully remove it
    (residual within-sbin scale mixture -> kurtosis pushed slightly UP).
    This is the honest adversarial case for coherence-based inference."""
    pos, centers = _point_positions(rng, n_sbin)
    sd = 1.0 + C.SMOOTH_HET_AMP * (pos / 2.0) ** 2
    x = sd * rng.standard_normal(pos.shape)
    return x, centers


def gen_map_incoherent_hetero(rng, n_sbin):
    """Gaussian residuals with iid per-sbin sd Uniform[1-a, 1+a]:
    spatially incoherent noise-level fluctuation. Per-sbin-constant scale is
    removed by per-sbin standardization - by design; this case documents that
    invariance."""
    _, centers = _sbin_edges_centers()
    a = C.INCOH_HET_AMP
    sds = rng.uniform(1 - a, 1 + a, C.N_SBINS)
    x = sds[:, None] * rng.standard_normal((C.N_SBINS, n_sbin))
    return x, centers


MAP_CASES = {
    "null": gen_map_null,
    "smooth_structure": gen_map_structure,
    "smooth_hetero": gen_map_smooth_hetero,
    "incoherent_hetero": gen_map_incoherent_hetero,
}
