"""Stage 2F shared analysis: one function runs the full frozen inference for
one (dataset, cell-maker) pair and returns both the CSV record and the rich
objects the diagnostic sheets draw. Sheets and sweep share this code path,
so the pictures ARE the statistics.
"""

import numpy as np
import config as C
import partition as P
import pipeline as PL
import cellmakers as CM


def analyze(cellmaker, X, y, resid, region, truth, thr_table, rep, rng):
    boxes, gid, edges, r_inf, meta = CM.make(cellmaker, X, y, resid, rep, rng)
    L = len(boxes)
    adj_all, adj_dim = P.build_graphs(edges, L, C.N_FEATURES)
    ebd = PL.edges_by_dim(edges, C.N_FEATURES)
    sizes = np.bincount(gid, minlength=L)
    thr = PL.interp_thresholds(thr_table, np.maximum(sizes, 1))
    dh, z = PL.det_h_by_group(r_inf, gid, L)
    dh = np.where(sizes >= 8, dh, np.nan)          # ignore near-empty cells
    thr_eff = np.where(np.isfinite(dh), thr, -np.inf)

    obs_c2, fired = PL.union_mass(np.nan_to_num(dh, nan=np.inf),
                                  thr_eff, adj_all)
    dmass, dsize, _ = PL.directional_masses(np.nan_to_num(dh, nan=np.inf),
                                            thr_eff, adj_dim)
    G_obs, ecounts = PL.grad_energy(np.nan_to_num(dh, nan=2.0), ebd)

    det_c2 = det_c3 = False
    cdir, cp, cvalid = -1, np.nan, False
    sig_cells = np.array([], int)
    if obs_c2 > 0:
        q = PL.leaf_permutation_null(z, gid, L, thr_eff, adj_all, adj_dim,
                                     ebd, rng)
        det_c2 = obs_c2 > q["c2"]
        det_dirs = [k for k in range(C.N_FEATURES)
                    if dmass[k] > q["c3_max"]]
        det_c3 = bool(det_dirs)
        if det_c3:
            cdir, cp, cvalid = PL.culprit_from_gradient(
                G_obs, q["grad_null"], ecounts)
            deficit = thr_eff - dh
            best_mass, best_comp = 0.0, []
            for comp in P.clusters_of(fired, adj_all):
                m = float(np.nansum(deficit[comp]))
                if m > best_mass:
                    best_mass, best_comp = m, comp
            sig_cells = np.array(best_comp, int)

    # localization on the points used for inference
    if cellmaker == "cart_r2_split":
        reg_inf = region[meta["B_index"]]
    else:
        reg_inf = region
    iou = np.nan
    if det_c3 and reg_inf.any():
        iou = PL.point_iou(np.isin(gid, fired), reg_inf)
    c_ok = int(cvalid and cdir in truth) if truth else 0

    record = dict(det_c2=int(det_c2), det_c3=int(det_c3),
                  iou=iou, culprit_dir=cdir, culprit_ok=c_ok,
                  culprit_valid=int(cvalid), n_cells=L,
                  n_fired=len(fired))
    extras = dict(boxes=boxes, gid=gid, dh=dh, thr=thr_eff, fired=fired,
                  sig_cells=sig_cells, meta=meta)
    return record, extras


def analyze_strips(X, resid, region, truth, thr_table, rng):
    """C1 strips baseline (max-stat scheme, frozen from S2)."""
    gids, zs, obs, fired_maps, thr_s = PL.slab_setup(resid, X, thr_table)
    nulls = PL.slab_permutation_null(gids, zs, thr_s, rng)
    sig = [f for f in range(C.N_FEATURES) if obs[f] > nulls["max"]]
    det = bool(sig)
    mask = np.zeros(len(X), bool)
    for f in sig:
        mask |= fired_maps[f][gids[f]]
    iou = PL.point_iou(mask, region) if det and region.any() else np.nan
    cdir = int(np.argmax(obs)) if det else -1
    c_ok = int(cdir in truth) if truth and det else 0
    record = dict(det_c2=int(det), det_c3=int(det), iou=iou,
                  culprit_dir=cdir, culprit_ok=c_ok,
                  culprit_valid=int(det), n_cells=C.N_SLABS * 2,
                  n_fired=int(sum(fm.sum() for fm in fired_maps)))
    extras = dict(sig_maps=sig, fired_maps=fired_maps, gids=gids)
    return record, extras
