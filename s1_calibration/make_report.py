"""Condense all S1 outputs into one plain-text report.

Run after the experiments:  python make_report.py > report.txt
"""

import os
import csv
import numpy as np
import config as C
import stats_triggers as T

KEY_STATS = ["det_H", "lamdeg_min", "rephi_min", "kurtosis", "sig_mad",
             "jarque_bera", "dip"]


def _read(path):
    with open(path) as f:
        return list(csv.DictReader(f))


def section(title):
    print("\n" + "=" * 70)
    print(title)
    print("=" * 70)


def report_config():
    section("CONFIG")
    print(f"QUICK={C.QUICK}  MASTER_SEED={C.MASTER_SEED}")
    print(f"window sizes={C.WINDOW_SIZES}")
    print(f"null reps={C.N_NULL_REPS}  power reps={C.N_POWER_REPS}")
    print(f"exp3: K={C.N_SBINS} sbins, sizes={C.SBIN_SIZES}, "
          f"maps/cell={C.N_MAP_REPS}, perms={C.N_PERMUTATIONS}, "
          f"fire_alpha={C.FIRE_ALPHA}, run_alpha={C.RUN_ALPHA}")
    print(f"diptest installed: {T.HAVE_DIPTEST}")


def report_exp1():
    path = os.path.join(C.OUTPUT_DIR, "exp1_thresholds.csv")
    if not os.path.exists(path):
        print("\n[exp1 missing]")
        return
    rows = _read(path)
    section("EXP 1: NULL THRESHOLDS (5% and 95% quantiles)")
    print(f"{'stat':<12}" + "".join(f"{'n='+str(n):>22}" for n in C.WINDOW_SIZES))
    for stat in KEY_STATS:
        line = f"{stat:<12}"
        for n in C.WINDOW_SIZES:
            lo = [r["value"] for r in rows if r["stat"] == stat
                  and int(r["n"]) == n and float(r["quantile"]) == 0.05]
            hi = [r["value"] for r in rows if r["stat"] == stat
                  and int(r["n"]) == n and float(r["quantile"]) == 0.95]
            lo = float(lo[0]) if lo else np.nan
            hi = float(hi[0]) if hi else np.nan
            line += f"  [{lo:8.3g},{hi:8.3g}]"
        print(line)


def report_exp2():
    path = os.path.join(C.OUTPUT_DIR, "exp2_operating_curves.csv")
    if not os.path.exists(path):
        print("\n[exp2 missing]")
        return
    rows = _read(path)

    def get(scenario, param, weight, n, stat, direction, alpha):
        for r in rows:
            if (r["scenario"] == scenario and float(r["param"]) == param
                    and r["weight"] == weight and int(r["n"]) == n
                    and r["stat"] == stat and r["direction"] == direction
                    and float(r["alpha"]) == alpha):
                if r["fire_rate"] in ("nan", ""):
                    return np.nan
                return float(r["fire_rate"])
        return np.nan

    section("EXP 2a: POWER vs LUMP SEPARATION (50/50, lump dir, alpha=.05)")
    for n in C.WINDOW_SIZES:
        print(f"\n  n = {n}")
        print(f"  {'stat':<12}" + "".join(f"{'d='+str(d):>8}"
                                          for d in C.LUMP_SEPARATIONS))
        for stat in KEY_STATS:
            vals = [get("two_lump", d, "0.5", n, stat, "lump", 0.05)
                    for d in C.LUMP_SEPARATIONS]
            print(f"  {stat:<12}" + "".join(f"{v:8.3f}" for v in vals))

    section("EXP 2b: POWER, UNEQUAL LUMPS (70/30, lump dir, alpha=.05)")
    for n in (C.WINDOW_SIZES[0], C.WINDOW_SIZES[-1]):
        print(f"\n  n = {n}")
        print(f"  {'stat':<12}" + "".join(f"{'d='+str(d):>8}"
                                          for d in C.LUMP_SEPARATIONS))
        for stat in KEY_STATS:
            vals = [get("two_lump", d, "0.7", n, stat, "lump", 0.05)
                    for d in C.LUMP_SEPARATIONS]
            print(f"  {stat:<12}" + "".join(f"{v:8.3f}" for v in vals))

    section("EXP 2c: SEPARATION - lump-dir fire rate on HETERO (alpha=.05; "
            "want ~0.05)")
    for n in C.WINDOW_SIZES:
        print(f"\n  n = {n}")
        print(f"  {'stat':<12}" + "".join(f"{'g='+str(g):>8}"
                                          for g in C.HETERO_GAMMAS))
        for stat in KEY_STATS:
            vals = [get("hetero", g, "", n, stat, "lump", 0.05)
                    for g in C.HETERO_GAMMAS]
            print(f"  {stat:<12}" + "".join(f"{v:8.3f}" for v in vals))

    section("EXP 2d: CONTAMINATION - tail-dir fire rate (alpha=.05)")
    for n in (C.WINDOW_SIZES[0], C.WINDOW_SIZES[-1]):
        print(f"\n  n = {n}")
        print(f"  {'stat':<12}" + "".join(f"{'eps='+str(e):>10}"
                                          for e in C.CONTAM_EPS))
        for stat in KEY_STATS:
            vals = [get("contam", e, "", n, stat, "tail", 0.05)
                    for e in C.CONTAM_EPS]
            print(f"  {stat:<12}" + "".join(f"{v:10.3f}" for v in vals))


def report_exp3():
    path = os.path.join(C.OUTPUT_DIR, "exp3_summary.csv")
    if not os.path.exists(path):
        print("\n[exp3 missing]")
        return
    rows = _read(path)
    section("EXP 3: INTER-SBIN CLUSTER DETECTION RATES")
    print(f"{'case':<20}{'n/sbin':>8}{'mean fired':>12}"
          f"{'detect(run)':>13}{'detect(mass)':>14}")
    for r in rows:
        print(f"{r['case']:<20}{r['n_sbin']:>8}{float(r['mean_fired']):>12.2f}"
              f"{float(r['detect_rate_run']):>13.3f}"
              f"{float(r['detect_rate_mass']):>14.3f}")
    print(f"\n(nominal cluster-level alpha = {C.RUN_ALPHA}; "
          f"null / hetero cases should be at or below it)")


if __name__ == "__main__":
    report_config()
    report_exp1()
    report_exp2()
    report_exp3()
    print("\n[end of report]")
