"""Experiment 2: operating curves.

Firing rates at Exp-1 null-calibrated thresholds under:
    two-lump structure (separation sweep, 50/50 and 70/30 weights)
    in-window heteroscedasticity (scale-mixture width sweep)
    epsilon-contamination (eps sweep, kappa = 4)

Two firing directions per statistic (from the registry):
    'lump'  = two-lump direction  (the structure alarm)
    'tail'  = heavy-tail direction (the contamination alarm)

The headline deliverable is the SEPARATION: firing rate in the lump direction
should be high on lump windows and near the nominal alpha on hetero windows.

Outputs:
    outputs/exp2_operating_curves.csv
        columns: scenario, param, weight, n, stat, direction, alpha, fire_rate
"""

import os
import time
import numpy as np
import config as C
import scenarios as S
import stats_triggers as T


def load_thresholds():
    path = os.path.join(C.OUTPUT_DIR, "exp1_thresholds.csv")
    thr = {}
    with open(path) as f:
        next(f)
        for line in f:
            n, stat, q, val = line.strip().split(",")
            thr[(int(n), stat, float(q))] = float(val)
    return thr


def fire_rate(values, n, stat, direction, alpha, thr):
    """direction: 'lower' or 'upper'."""
    v = values[np.isfinite(values)]
    if len(v) == 0:
        return np.nan
    if direction == "lower":
        key = (n, stat, alpha)
        if key not in thr:
            return np.nan
        return float(np.mean(v <= thr[key]))
    else:
        key = (n, stat, 1.0 - alpha)
        if key not in thr:
            return np.nan
        return float(np.mean(v >= thr[key]))


def cells():
    for d in C.LUMP_SEPARATIONS:
        for w in C.LUMP_WEIGHTS:
            yield ("two_lump", d, w)
    for g in C.HETERO_GAMMAS:
        yield ("hetero", g, None)
    for e in C.CONTAM_EPS:
        yield ("contam", e, None)


def run():
    thr = load_thresholds()
    rng = np.random.default_rng(C.MASTER_SEED + 2)
    out_path = os.path.join(C.OUTPUT_DIR, "exp2_operating_curves.csv")
    t0 = time.time()
    with open(out_path, "w") as f:
        f.write("scenario,param,weight,n,stat,direction,alpha,fire_rate\n")
        for scenario, param, w in cells():
            for n in C.WINDOW_SIZES:
                if scenario == "two_lump":
                    x = S.gen_two_lump(rng, C.N_POWER_REPS, n, d=param, w=w)
                elif scenario == "hetero":
                    x = S.gen_hetero(rng, C.N_POWER_REPS, n, gamma=param)
                else:
                    x = S.gen_contam(rng, C.N_POWER_REPS, n, eps=param)
                stats = T.compute_stats_batch(x)
                for stat, (lump_dir, tail_dir) in T.REGISTRY.items():
                    for label, direction in (("lump", lump_dir),
                                             ("tail", tail_dir)):
                        if direction is None:
                            continue
                        for alpha in C.ALPHAS:
                            fr = fire_rate(stats[stat], n, stat, direction,
                                           alpha, thr)
                            wstr = "" if w is None else f"{w}"
                            f.write(f"{scenario},{param},{wstr},{n},{stat},"
                                    f"{label},{alpha},{fr}\n")
            print(f"[exp2] {scenario} param={param} w={w} done "
                  f"({time.time()-t0:.1f}s elapsed)")
    print(f"[exp2] operating curves written to {out_path}")


if __name__ == "__main__":
    run()
