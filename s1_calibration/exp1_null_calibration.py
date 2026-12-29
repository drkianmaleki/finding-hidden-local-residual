"""Experiment 1: null calibration.

For each window size n, draw N_NULL_REPS pure-Gaussian windows, compute every
trigger statistic, and save (a) the full null sample and (b) a quantile /
threshold table. Thresholds feed Experiment 2.

Outputs:
    outputs/exp1_null_samples_n{n}.csv     (one row per replicate)
    outputs/exp1_thresholds.csv            (long format: n, stat, quantile, value)
"""

import os
import time
import numpy as np
import config as C
import scenarios as S
import stats_triggers as T


def run():
    os.makedirs(C.OUTPUT_DIR, exist_ok=True)
    rng = np.random.default_rng(C.MASTER_SEED + 1)
    rows = []
    t0 = time.time()
    for n in C.WINDOW_SIZES:
        windows = S.gen_null(rng, C.N_NULL_REPS, n)
        stats = T.compute_stats_batch(windows)

        # full null sample per n
        path = os.path.join(C.OUTPUT_DIR, f"exp1_null_samples_n{n}.csv")
        names = T.STAT_NAMES
        arr = np.column_stack([stats[k] for k in names])
        np.savetxt(path, arr, delimiter=",", header=",".join(names), comments="")

        for stat in names:
            v = stats[stat]
            v = v[np.isfinite(v)]
            if len(v) == 0:
                continue
            for q in C.NULL_QUANTILES:
                rows.append((n, stat, q, float(np.quantile(v, q))))
        print(f"[exp1] n={n} done ({time.time()-t0:.1f}s elapsed)")

    thr_path = os.path.join(C.OUTPUT_DIR, "exp1_thresholds.csv")
    with open(thr_path, "w") as f:
        f.write("n,stat,quantile,value\n")
        for n, stat, q, val in rows:
            f.write(f"{n},{stat},{q},{val:.8g}\n")
    print(f"[exp1] thresholds written to {thr_path}")
    if not T.HAVE_DIPTEST:
        print("[exp1] WARNING: diptest not installed; dip statistic skipped "
              "(pip install diptest)")


if __name__ == "__main__":
    run()
