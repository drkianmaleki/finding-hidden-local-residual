"""Experiment 3: inter-sbin coherence calibration.

Four map cases (null / smooth structure / smooth hetero / incoherent hetero),
K = 36 sbins along one axis, per-sbin det H maps, firing at the Exp-1
lower-tail threshold (FIRE_ALPHA), and cluster-level inference via the
max-run and max-cluster-mass statistics against a per-map permutation null
(residuals shuffled across sbins).

Detection rule: declare signal when the observed max statistic exceeds the
permutation null's (1 - RUN_ALPHA) quantile.

Key questions answered:
    - null: cluster-level false alarm rate ~ RUN_ALPHA?  (calibration)
    - smooth_structure: detection rate (power) at small n/sbin
    - incoherent_hetero: does coherence reject it?  (should: firing is iid)
    - smooth_hetero: the hard case - variance is spatially coherent, but it
      pushes det H UP (heavy-tail direction), not down; the lower-tail,
      sign-consistent firing rule should not fire. This is the sign-consistency
      claim under its most adversarial configuration.

Outputs:
    outputs/exp3_intersbin.csv
        columns: case, n_sbin, rep, n_fired, max_run, max_mass,
                 null95_run, null95_mass, detect_run, detect_mass
    outputs/exp3_summary.csv
        columns: case, n_sbin, mean_fired, detect_rate_run, detect_rate_mass
"""

import os
import time
import numpy as np
import config as C
import scenarios as S
import stats_triggers as T


def load_fire_threshold():
    """Per-sbin det H lower-tail threshold at FIRE_ALPHA for each sbin size."""
    path = os.path.join(C.OUTPUT_DIR, "exp1_thresholds.csv")
    thr = {}
    with open(path) as f:
        next(f)
        for line in f:
            n, stat, q, val = line.strip().split(",")
            if stat == "det_H" and abs(float(q) - C.FIRE_ALPHA) < 1e-9:
                thr[int(n)] = float(val)
    return thr


def interp_threshold(thr, n):
    """Exp 1 covers WINDOW_SIZES; interpolate log-linearly for other n."""
    ns = np.array(sorted(thr))
    vals = np.array([thr[k] for k in ns])
    return float(np.interp(np.log(n), np.log(ns), vals))


def det_h_map(x):
    """x: (K, n) residual matrix -> per-sbin det H array (K,)."""
    z = (x - x.mean(axis=1, keepdims=True)) / x.std(axis=1, keepdims=True)
    m3 = np.mean(z ** 3, axis=1)
    m4 = np.mean(z ** 4, axis=1)
    return m4 - m3 ** 2 - 1.0


def max_run_and_mass(dh, threshold):
    """Fired = det H below threshold (two-lump direction).
    Coherence/sign-consistency holds by construction of the one-sided rule:
    only below-threshold, same-direction deviations join a run.
    Mass of a run = sum of (threshold - det H) over its sbins."""
    fired = dh < threshold
    max_run, max_mass = 0, 0.0
    run, mass = 0, 0.0
    for k in range(len(dh)):
        if fired[k]:
            run += 1
            mass += threshold - dh[k]
            if run > max_run:
                max_run = run
            if mass > max_mass:
                max_mass = mass
        else:
            run, mass = 0, 0.0
    return max_run, max_mass, int(fired.sum())


def permutation_null(x, threshold, rng):
    """Shuffle residuals across sbins, recompute map statistics.

    CRITICAL: residuals are standardized PER SBIN before pooling. Shuffling
    raw residuals is anti-conservative whenever marginal scale varies across
    sbins (each permuted sbin becomes a scale mixture -> kurtosis inflated ->
    det H pushed up -> the null's max-run distribution deflates and null-like
    observed maps 'detect'). Per-sbin standardization restores exchangeability
    of SHAPE, which is what the map statistics measure. This is a design rule
    of the method: permute standardized residuals, never raw ones."""
    K, n = x.shape
    xs = (x - x.mean(axis=1, keepdims=True)) / x.std(axis=1, keepdims=True)
    flat = xs.ravel().copy()
    runs = np.empty(C.N_PERMUTATIONS)
    masses = np.empty(C.N_PERMUTATIONS)
    for b in range(C.N_PERMUTATIONS):
        rng.shuffle(flat)
        xp = flat.reshape(K, n)
        dh = det_h_map(xp)
        r, m, _ = max_run_and_mass(dh, threshold)
        runs[b] = r
        masses[b] = m
    q = 1.0 - C.RUN_ALPHA
    return float(np.quantile(runs, q)), float(np.quantile(masses, q))


def run():
    thr_table = load_fire_threshold()
    rng = np.random.default_rng(C.MASTER_SEED + 3)
    out_path = os.path.join(C.OUTPUT_DIR, "exp3_intersbin.csv")
    sum_path = os.path.join(C.OUTPUT_DIR, "exp3_summary.csv")
    t0 = time.time()
    summary = []
    with open(out_path, "w") as f:
        f.write("case,n_sbin,rep,n_fired,max_run,max_mass,"
                "null95_run,null95_mass,detect_run,detect_mass\n")
        for case, gen in S.MAP_CASES.items():
            for n_sbin in C.SBIN_SIZES:
                threshold = interp_threshold(thr_table, n_sbin)
                det_r = np.zeros(C.N_MAP_REPS, dtype=bool)
                det_m = np.zeros(C.N_MAP_REPS, dtype=bool)
                fired_counts = np.zeros(C.N_MAP_REPS)
                for rep in range(C.N_MAP_REPS):
                    x, _ = gen(rng, n_sbin)
                    dh = det_h_map(x)
                    mr, mm, nf = max_run_and_mass(dh, threshold)
                    n95r, n95m = permutation_null(x, threshold, rng)
                    dr = mr > n95r
                    dm = mm > n95m
                    det_r[rep], det_m[rep], fired_counts[rep] = dr, dm, nf
                    f.write(f"{case},{n_sbin},{rep},{nf},{mr},{mm:.6g},"
                            f"{n95r:.6g},{n95m:.6g},{int(dr)},{int(dm)}\n")
                summary.append((case, n_sbin, fired_counts.mean(),
                                det_r.mean(), det_m.mean()))
                print(f"[exp3] {case} n_sbin={n_sbin}: "
                      f"detect(run)={det_r.mean():.3f} "
                      f"detect(mass)={det_m.mean():.3f} "
                      f"({time.time()-t0:.1f}s elapsed)")
    with open(sum_path, "w") as f:
        f.write("case,n_sbin,mean_fired,detect_rate_run,detect_rate_mass\n")
        for row in summary:
            f.write(f"{row[0]},{row[1]},{row[2]:.4g},{row[3]:.4g},{row[4]:.4g}\n")
    print(f"[exp3] written to {out_path} and {sum_path}")


if __name__ == "__main__":
    run()
