"""Inference pipeline for the S2 study.

Frozen S1 rules throughout:
  Rule 1 - permutation nulls act on per-sbin STANDARDIZED residuals.
  Rule 2 - the cluster statistic is MASS (summed threshold-deficit).

Multiplicity (D2): both schemes are computed from the SAME permutation draws,
so their comparison is paired and the max-statistic null captures the true
dependence between directions / feature maps:
  bonferroni - per-direction (per-map) null quantile at 1 - alpha/d
  max-stat   - null quantile of the per-permutation maximum across
               directions (maps) at 1 - alpha
"""

import numpy as np
import config as C
import partition as P


# ---------------- per-group det H ----------------------------------------------

def det_h_by_group(vals, gid, L):
    """Standardize within each group, then det H per group.
    Returns (dh (L,), z (n,)) with z the per-group standardized values."""
    cnt = np.bincount(gid, minlength=L).astype(float)
    cnt[cnt == 0] = np.nan
    mean = np.bincount(gid, weights=vals, minlength=L) / cnt
    z0 = vals - mean[gid]
    var = np.bincount(gid, weights=z0 * z0, minlength=L) / cnt
    sd = np.sqrt(var)
    sd[sd == 0] = np.nan
    z = z0 / sd[gid]
    z2 = z * z
    m3 = np.bincount(gid, weights=z2 * z, minlength=L) / cnt
    m4 = np.bincount(gid, weights=z2 * z2, minlength=L) / cnt
    return m4 - m3 * m3 - 1.0, z


# ---------------- firing thresholds (frozen layer, D6) ---------------------------

def null_threshold_table(rng):
    table = {}
    for n in C.NULL_CAL_SIZES:
        w = rng.standard_normal((C.NULL_CAL_REPS, n))
        z = (w - w.mean(1, keepdims=True)) / w.std(1, keepdims=True)
        z2 = z * z
        dh = (z2 * z2).mean(1) - (z2 * z).mean(1) ** 2 - 1.0
        table[n] = float(np.quantile(dh, C.FIRE_ALPHA))
    return table


def interp_thresholds(table, sizes):
    ns = np.array(sorted(table))
    vals = np.array([table[k] for k in ns])
    s = np.clip(sizes, ns[0], ns[-1])
    return np.interp(np.log(s), np.log(ns), vals)


# ---------------- cluster statistics --------------------------------------------

def union_mass(dh, thr, adj_all):
    """C2: max cluster mass on the union graph. Returns (mass, fired_idx)."""
    fired = np.where(dh < thr)[0]
    if len(fired) == 0:
        return 0.0, fired
    deficit = thr - dh
    best = 0.0
    for comp in P.clusters_of(fired, adj_all):
        m = float(deficit[comp].sum())
        if m > best:
            best = m
    return best, fired


def directional_masses(dh, thr, adj_dim):
    """C3: per-direction (max cluster mass, size of that cluster)."""
    fired = np.where(dh < thr)[0]
    d = len(adj_dim)
    masses = np.zeros(d)
    sizes = np.zeros(d, int)
    if len(fired) == 0:
        return masses, sizes, fired
    deficit = thr - dh
    for k in range(d):
        best, bsize = 0.0, 0
        for comp in P.clusters_of(fired, adj_dim[k]):
            m = float(deficit[comp].sum())
            if m > best:
                best, bsize = m, len(comp)
        masses[k], sizes[k] = best, bsize
    return masses, sizes, fired


# ---------------- directional gradient (Option A culprit readout) ---------------

def edges_by_dim(edges, d):
    """Per-direction edge index arrays for vectorized gradient evaluation."""
    out = []
    for k in range(d):
        ek = [(i, j) for (i, j, kk) in edges if kk == k]
        if ek:
            ei = np.array([e[0] for e in ek])
            ej = np.array([e[1] for e in ek])
        else:
            ei = ej = np.empty(0, int)
        out.append((ei, ej))
    return out


def grad_energy(dh, ebd):
    """G_k = mean (dh_i - dh_j)^2 over direction-k edges; the discrete
    directional derivative energy of the shape map. Per-edge normalization
    makes directions with different edge counts comparable."""
    d = len(ebd)
    G = np.zeros(d)
    counts = np.zeros(d, int)
    for k, (ei, ej) in enumerate(ebd):
        counts[k] = len(ei)
        if len(ei):
            diff = dh[ei] - dh[ej]
            G[k] = float(np.mean(diff * diff))
    return G, counts


def boundary_grad(dh, fired_idx, ebd):
    """Secondary readout (recorded for study, not primary): mean |dh_i-dh_j|
    over direction-k edges crossing the firing boundary (one endpoint fired,
    one not)."""
    fired = np.zeros(len(dh), bool)
    fired[fired_idx] = True
    d = len(ebd)
    Gb = np.zeros(d)
    for k, (ei, ej) in enumerate(ebd):
        if len(ei) == 0:
            continue
        cross = fired[ei] != fired[ej]
        if cross.any():
            Gb[k] = float(np.mean(np.abs(dh[ei[cross]] - dh[ej[cross]])))
    return Gb


MIN_DIR_EDGES = 5   # validity guard: a direction needs this many edges


def culprit_from_gradient(G_obs, grad_null, counts):
    """Culprit = direction with the smallest permutation p-value of the
    gradient energy, among directions with >= MIN_DIR_EDGES edges.
    Returns (dir, p_value, valid)."""
    B = grad_null.shape[0]
    valid_dirs = np.where(counts >= MIN_DIR_EDGES)[0]
    if len(valid_dirs) == 0:
        return -1, np.nan, False
    p = (1.0 + (grad_null[:, valid_dirs] >= G_obs[valid_dirs]).sum(0)) \
        / (B + 1.0)
    order = np.argsort(p, kind="stable")
    best = valid_dirs[order[0]]
    return int(best), float(p[order[0]]), True




def leaf_permutation_null(z, gid, L, thr, adj_all, adj_dim, ebd, rng):
    """One permutation loop serves C2 detection, both C3 schemes, and the
    Option-A gradient culprit null (all paired on the same draws, D2).
    Returns dict of null quantiles + the raw gradient null matrix."""
    d = len(adj_dim)
    c2 = np.empty(C.N_PERMUTATIONS)
    dirm = np.empty((C.N_PERMUTATIONS, d))
    gnull = np.empty((C.N_PERMUTATIONS, d))
    n = len(z)
    for b in range(C.N_PERMUTATIONS):
        zp = z[rng.permutation(n)]
        dh, _ = det_h_by_group(zp, gid, L)
        c2[b], _ = union_mass(dh, thr, adj_all)
        dm, _, _ = directional_masses(dh, thr, adj_dim)
        dirm[b] = dm
        gnull[b], _ = grad_energy(dh, ebd)
    q = 1.0 - C.CLUSTER_ALPHA
    return {
        "c2": float(np.quantile(c2, q)),
        "c3_max": float(np.quantile(dirm.max(1), q)),
        "c3_bonf": np.quantile(dirm, 1.0 - C.CLUSTER_ALPHA / d, axis=0),
        "grad_null": gnull,
    }


# ---------------- C1 axis slabs (both schemes, shared permutations) --------------

def slab_setup(resid, X, thr_table):
    """Per-feature slab groupings, per-slab-standardized residual vectors,
    observed per-map run-mass, and per-map fired flags."""
    n, d = X.shape
    slab_n = n // C.N_SLABS
    thr = interp_thresholds(thr_table, np.full(C.N_SLABS, slab_n))
    gids, zs, obs, fired_maps = [], [], np.zeros(d), []
    for f in range(d):
        ranks = np.argsort(np.argsort(X[:, f]))
        gid = np.minimum((ranks * C.N_SLABS) // n, C.N_SLABS - 1)
        dh, z = det_h_by_group(resid, gid, C.N_SLABS)
        obs[f], fired = _run_mass_1d(dh, thr)
        gids.append(gid)
        zs.append(z)
        fired_maps.append(fired)
    return gids, zs, obs, fired_maps, thr


def _run_mass_1d(dh, thr):
    fired = dh < thr
    deficit = thr - dh
    best, cur = 0.0, 0.0
    for k in range(len(dh)):
        if fired[k]:
            cur += deficit[k]
            best = max(best, cur)
        else:
            cur = 0.0
    return best, fired


def slab_permutation_null(gids, zs, thr, rng):
    """Shared permutation indices across all d maps per iteration (captures
    inter-map dependence for the max-stat scheme)."""
    d = len(gids)
    n = len(zs[0])
    masses = np.empty((C.N_PERMUTATIONS, d))
    for b in range(C.N_PERMUTATIONS):
        pi = rng.permutation(n)
        for f in range(d):
            dh, _ = det_h_by_group(zs[f][pi], gids[f], C.N_SLABS)
            masses[b, f], _ = _run_mass_1d(dh, thr)
    q = 1.0 - C.CLUSTER_ALPHA
    return {
        "max": float(np.quantile(masses.max(1), q)),
        "bonf": np.quantile(masses, 1.0 - C.CLUSTER_ALPHA / d, axis=0),
    }


# ---------------- metrics (D7) ---------------------------------------------------

def point_iou(mask_a, mask_b):
    union = np.count_nonzero(mask_a | mask_b)
    if union == 0:
        return np.nan
    return np.count_nonzero(mask_a & mask_b) / union
