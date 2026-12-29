"""S2 main experiment (full factorial, D1-D10).

Loop structure:
  for scenario x rep: generate ONE dataset (shared by all models)
    for model: fit, take training residuals
      C1 slabs: observed masses + shared-permutation null -> bonf & max-stat
      for partition variant (cart100/cart200/cart400/kd200):
        build partition + directional adjacency
        per-leaf det H, firing
        one permutation loop -> C2, C3-bonf, C3-max detections
        metrics: IoU, culprit axis (guarded), graph health, diagnostics

Outputs:
  outputs/s2_c1.csv     one row per (scenario, model, rep)
  outputs/s2_leaf.csv   one row per (scenario, model, rep, variant)
  outputs/s2_summary_*.csv  aggregates
"""

import os
import time
import numpy as np
import config as C
import scenarios10d as S
import models as M
import partition as P
import pipeline as PL


def variant_name(kind, size):
    return f"{kind}{size}"


def run():
    os.makedirs(C.OUTPUT_DIR, exist_ok=True)
    rng_thr = np.random.default_rng([C.MASTER_SEED, 7])
    thr_table = PL.null_threshold_table(rng_thr)
    print("[s2] firing thresholds: " +
          ", ".join(f"n={k}:{v:.3f}" for k, v in thr_table.items()))

    c1_path = os.path.join(C.OUTPUT_DIR, "s2_c1.csv")
    leaf_path = os.path.join(C.OUTPUT_DIR, "s2_leaf.csv")
    t0 = time.time()
    with open(c1_path, "w") as f1, open(leaf_path, "w") as f2:
        f1.write("scenario,model,rep,det_bonf,det_max,iou_bonf,iou_max,"
                 "resid_sd\n")
        f2.write("scenario,model,rep,variant,det_c2,det_c3_bonf,det_c3_max,"
                 "iou_c2,iou_c3max,culprit_dir,culprit_p,culprit_ok,"
                 "culprit_valid,bnd_dir,bnd_ok,"
                 "n_leaves,mean_degree,max_degree,n_components,n_fired,"
                 "region_dh_mean\n")
        for scen in C.SCENARIOS:
            truth = C.CULPRIT_TRUTH.get(scen, set())
            for rep in range(C.N_REPS):
                X, y, region = S.gen(scen, rep)
                for model in C.MODELS:
                    rng = np.random.default_rng(
                        [C.MASTER_SEED, 11,
                         C.SCENARIOS.index(scen), rep,
                         C.MODELS.index(model)])
                    resid = M.fit_residuals(model, X, y, seed=rep)
                    resid_sd = float(resid.std())

                    # ---------- C1 axis slabs --------------------------------
                    gids, zs, obs, fired_maps, thr_s = PL.slab_setup(
                        resid, X, thr_table)
                    nulls = PL.slab_permutation_null(gids, zs, thr_s, rng)
                    sig_bonf = [f for f in range(C.N_FEATURES)
                                if obs[f] > nulls["bonf"][f]]
                    sig_max = [f for f in range(C.N_FEATURES)
                               if obs[f] > nulls["max"]]
                    det_b, det_m = bool(sig_bonf), bool(sig_max)
                    mask_b = np.zeros(C.N_POINTS, bool)
                    for f in sig_bonf:
                        mask_b |= fired_maps[f][gids[f]]
                    mask_m = np.zeros(C.N_POINTS, bool)
                    for f in sig_max:
                        mask_m |= fired_maps[f][gids[f]]
                    iou_b = PL.point_iou(mask_b, region) if det_b else np.nan
                    iou_m = PL.point_iou(mask_m, region) if det_m else np.nan
                    f1.write(f"{scen},{model},{rep},{int(det_b)},{int(det_m)},"
                             f"{iou_b:.4g},{iou_m:.4g},{resid_sd:.4g}\n")

                    # ---------- leaf-partition candidates --------------------
                    for kind, size in C.PARTITION_VARIANTS:
                        vn = variant_name(kind, size)
                        boxes, gid = P.make_partition(kind, size, X, y,
                                                      seed=rep)
                        L = len(boxes)
                        edges = P.face_adjacency(boxes)
                        adj_all, adj_dim = P.build_graphs(edges, L,
                                                          C.N_FEATURES)
                        ebd = PL.edges_by_dim(edges, C.N_FEATURES)
                        g = P.graph_stats(adj_all)
                        sizes = np.bincount(gid, minlength=L)
                        thr = PL.interp_thresholds(thr_table, sizes)
                        dh, z = PL.det_h_by_group(resid, gid, L)

                        # diagnostic: mean det H over high-purity region leaves
                        if region.any():
                            purity = np.bincount(
                                gid, weights=region.astype(float),
                                minlength=L) / np.maximum(sizes, 1)
                            hp = purity >= 0.8
                            region_dh = float(dh[hp].mean()) if hp.any() \
                                else np.nan
                        else:
                            region_dh = np.nan

                        obs_c2, fired = PL.union_mass(dh, thr, adj_all)
                        dmass, dsize, _ = PL.directional_masses(dh, thr,
                                                                adj_dim)
                        G_obs, ecounts = PL.grad_energy(dh, ebd)
                        Gb_obs = PL.boundary_grad(dh, fired, ebd)

                        if obs_c2 > 0:
                            q = PL.leaf_permutation_null(
                                z, gid, L, thr, adj_all, adj_dim, ebd, rng)
                            det_c2 = obs_c2 > q["c2"]
                            det_dirs_b = [k for k in range(C.N_FEATURES)
                                          if dmass[k] > q["c3_bonf"][k]]
                            det_dirs_m = [k for k in range(C.N_FEATURES)
                                          if dmass[k] > q["c3_max"]]
                            cdir, cp, cvalid = PL.culprit_from_gradient(
                                G_obs, q["grad_null"], ecounts)
                        else:
                            det_c2, det_dirs_b, det_dirs_m = False, [], []
                            cdir, cp, cvalid = -1, np.nan, False
                        det_c3b, det_c3m = bool(det_dirs_b), bool(det_dirs_m)

                        # culprit is only reported when structure was detected
                        if not det_c3m:
                            cdir, cvalid = -1, False
                        c_ok = int(cvalid and cdir in truth) if truth else 0

                        # secondary boundary-gradient readout (for study)
                        bdir = int(np.argmax(Gb_obs)) if Gb_obs.any() else -1
                        if not det_c3m:
                            bdir = -1
                        b_ok = int(bdir in truth) if truth and bdir >= 0 \
                            else 0

                        iou_c2 = np.nan
                        if det_c2:
                            iou_c2 = PL.point_iou(np.isin(gid, fired), region)
                        iou_c3m = np.nan
                        if det_c3m:
                            iou_c3m = PL.point_iou(np.isin(gid, fired),
                                                   region)

                        f2.write(
                            f"{scen},{model},{rep},{vn},{int(det_c2)},"
                            f"{int(det_c3b)},{int(det_c3m)},{iou_c2:.4g},"
                            f"{iou_c3m:.4g},{cdir},{cp:.4g},{c_ok},"
                            f"{int(cvalid)},{bdir},{b_ok},"
                            f"{g['n_leaves']},{g['mean_degree']:.3g},"
                            f"{g['max_degree']},{g['n_components']},"
                            f"{len(fired)},{region_dh:.4g}\n")
                f1.flush()
                f2.flush()
            print(f"[s2] {scen} complete ({(time.time()-t0)/60:.1f} min "
                  f"elapsed)")
    _summaries()
    print(f"[s2] done in {(time.time()-t0)/60:.1f} min")


def _summaries():
    import csv

    def read(p):
        with open(os.path.join(C.OUTPUT_DIR, p)) as f:
            return list(csv.DictReader(f))

    def agg(rows, keys, cols):
        out = {}
        for r in rows:
            k = tuple(r[x] for x in keys)
            out.setdefault(k, []).append(r)
        lines = []
        for k, rs in sorted(out.items()):
            vals = []
            for c in cols:
                v = np.array([float(r[c]) for r in rs])
                good = np.isfinite(v)
                vals.append(float(np.nanmean(v[good])) if good.any()
                            else np.nan)
            lines.append((k, vals))
        return lines

    c1 = read("s2_c1.csv")
    leaf = read("s2_leaf.csv")
    with open(os.path.join(C.OUTPUT_DIR, "s2_summary_c1.csv"), "w") as f:
        f.write("scenario,model,det_bonf,det_max,iou_bonf,iou_max\n")
        for k, v in agg(c1, ["scenario", "model"],
                        ["det_bonf", "det_max", "iou_bonf", "iou_max"]):
            f.write(",".join(k) + "," +
                    ",".join(f"{x:.4g}" for x in v) + "\n")
    with open(os.path.join(C.OUTPUT_DIR, "s2_summary_leaf.csv"), "w") as f:
        f.write("scenario,model,variant,det_c2,det_c3_bonf,det_c3_max,"
                "iou_c2,iou_c3max,culprit_acc,culprit_valid,bnd_acc,"
                "n_leaves,mean_degree,n_components,region_dh_mean\n")
        for k, v in agg(leaf, ["scenario", "model", "variant"],
                        ["det_c2", "det_c3_bonf", "det_c3_max", "iou_c2",
                         "iou_c3max", "culprit_ok", "culprit_valid",
                         "bnd_ok", "n_leaves", "mean_degree",
                         "n_components", "region_dh_mean"]):
            f.write(",".join(k) + "," +
                    ",".join(f"{x:.4g}" for x in v) + "\n")


if __name__ == "__main__":
    run()
