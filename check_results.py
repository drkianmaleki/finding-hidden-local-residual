#!/usr/bin/env python3
"""Recompute the summary tables and the three text reports from the per-run
CSV files and compare them with the files in this repository.

    python check_results.py

Needs the packages in requirements.txt. Takes a few seconds and changes no
files. Exit status 0 means everything matched.
"""
import csv
import math
import os
import subprocess
import sys

import numpy as np

ROOT = os.path.dirname(os.path.abspath(__file__))
S1 = os.path.join(ROOT, "s1_calibration")
S2 = os.path.join(ROOT, "s2_adjacency")
S3 = os.path.join(ROOT, "s2f_two_feature")
FAILED = []


def read(*parts):
    with open(os.path.join(*parts), newline="") as f:
        return list(csv.DictReader(f))


def same(got, want, tol=0.0):
    """Is a recomputed number equal to a value written with 4 significant
    digits? tol covers values that the original run averaged before rounding
    and that can only be averaged after rounding here."""
    w = float(want)
    if math.isnan(got) or math.isnan(w):
        return math.isnan(got) and math.isnan(w)
    return float(f"{got:.4g}") == w or abs(got - w) <= tol


def check(label, ok, note=""):
    print(("  ok    " if ok else "  FAIL  ") + label
          + (f"  ({note})" if note else ""))
    if not ok:
        FAILED.append(label)


def means(runs, keys, cols):
    """Mean over the finite values of each column, per group of runs."""
    groups = {}
    for r in runs:
        groups.setdefault(tuple(r[k] for k in keys), []).append(r)
    out = {}
    for k, rs in groups.items():
        vals = []
        for c in cols:
            v = np.array([float(r[c]) for r in rs])
            v = v[np.isfinite(v)]
            vals.append(float(np.mean(v)) if len(v) else float("nan"))
        out[k] = vals
    return out


def check_summary(label, runs, summary, keys, run_cols, summary_cols, tol=0.0):
    got = means(runs, keys, run_cols)
    ok = len(got) == len(summary)
    for s in summary:
        k = tuple(s[c] for c in keys)
        ok = ok and k in got and all(
            same(g, s[c], tol) for g, c in zip(got[k], summary_cols))
    check(label, ok, f"{len(runs)} runs, {len(summary)} cells")


def check_report(stage, name):
    """Run the stage's make_report.py and compare its output with the file."""
    env = dict(os.environ, PYTHONDONTWRITEBYTECODE="1")
    run = subprocess.run([sys.executable, "make_report.py"], cwd=stage,
                         env=env, capture_output=True, text=True)
    with open(os.path.join(stage, name), encoding="utf-8", newline="") as f:
        want = f.read().replace("\r\n", "\n")
    got = run.stdout.replace("\r\n", "\n")
    check(f"{name} is exactly what make_report.py prints",
          run.returncode == 0 and got == want,
          f"{len(want.splitlines())} lines")
    if run.returncode != 0:
        print(run.stderr)


def stage1():
    print("Stage 1  s1_calibration")
    runs = read(S1, "outputs", "exp3_intersbin.csv")
    summary = read(S1, "outputs", "exp3_summary.csv")
    check_summary("exp3_summary.csv recomputed from exp3_intersbin.csv",
                  runs, summary, ["case", "n_sbin"],
                  ["n_fired", "detect_run", "detect_mass"],
                  ["mean_fired", "detect_rate_run", "detect_rate_mass"])

    thr = read(S1, "outputs", "exp1_thresholds.csv")
    sizes = sorted(set(int(r["n"]) for r in thr))
    paths = {n: os.path.join(S1, "outputs", f"exp1_null_samples_n{n}.csv")
             for n in sizes}
    if all(os.path.exists(p) for p in paths.values()):
        ok = True
        for n in sizes:
            data = np.genfromtxt(paths[n], delimiter=",", names=True)
            for r in thr:
                if int(r["n"]) == n:
                    v = data[r["stat"]]
                    v = v[np.isfinite(v)]
                    q = float(np.quantile(v, float(r["quantile"])))
                    ok = ok and f"{q:.8g}" == r["value"]
        check("exp1_thresholds.csv recomputed from the null-sample files",
              ok, f"{len(thr)} values")
    else:
        print("  skip  exp1_thresholds.csv: the null-sample files are not in "
              "the repository\n        (python exp1_null_calibration.py "
              "regenerates them; then this check runs)")
    check_report(S1, "report.txt")


def stage2():
    print("Stage 2  s2_adjacency")
    check_summary("s2_summary_c1.csv recomputed from s2_c1.csv",
                  read(S2, "outputs", "s2_c1.csv"),
                  read(S2, "outputs", "s2_summary_c1.csv"),
                  ["scenario", "model"],
                  ["det_bonf", "det_max", "iou_bonf", "iou_max"],
                  ["det_bonf", "det_max", "iou_bonf", "iou_max"])
    check_summary("s2_summary_leaf.csv recomputed from s2_leaf.csv",
                  read(S2, "outputs", "s2_leaf.csv"),
                  read(S2, "outputs", "s2_summary_leaf.csv"),
                  ["scenario", "model", "variant"],
                  ["det_c2", "det_c3_bonf", "det_c3_max", "iou_c2",
                   "iou_c3max", "culprit_ok", "culprit_valid", "bnd_ok",
                   "n_leaves", "mean_degree", "n_components",
                   "region_dh_mean"],
                  ["det_c2", "det_c3_bonf", "det_c3_max", "iou_c2",
                   "iou_c3max", "culprit_acc", "culprit_valid", "bnd_acc",
                   "n_leaves", "mean_degree", "n_components",
                   "region_dh_mean"])
    check_report(S2, "report_s2.txt")


def stage3():
    print("Stage 3  s2f_two_feature")
    check_summary("s2f_summary.csv recomputed from s2f_results.csv",
                  read(S3, "outputs", "s2f_results.csv"),
                  read(S3, "outputs", "s2f_summary.csv"),
                  ["scenario", "cellmaker"],
                  ["det_c3", "iou", "culprit_ok", "n_cells"],
                  ["det_c3", "iou", "culprit_acc", "mean_cells"], tol=1e-3)
    check_report(S3, "report_2f.txt")


def headline():
    print("Headline numbers, read from the CSV files")
    for r in read(S1, "outputs", "exp2_operating_curves.csv"):
        if (r["scenario"], r["weight"], r["n"], r["stat"], r["direction"]) \
                == ("two_lump", "0.5", "100", "det_H", "lump") \
                and float(r["param"]) == 1.5 and float(r["alpha"]) == 0.05:
            print("  stage 1  det H power, 100 points per window, 50/50 lumps"
                  f" at half-separation 1.5, alpha 0.05: {r['fire_rate']}")

    leaf = read(S2, "outputs", "s2_leaf.csv")
    models = list(dict.fromkeys(r["model"] for r in leaf))

    def s2(scenario, variant):
        out = []
        for m in models:
            rs = [r for r in leaf if (r["scenario"], r["model"], r["variant"])
                  == (scenario, m, variant)]
            out.append(f"{sum(int(r['det_c3_max']) for r in rs)}/{len(rs)}")
        return ", ".join(out)
    print(f"  stage 2  detections (C3 max) for {', '.join(models)}")
    for variant in ("cart100", "cart200", "cart400"):
        print(f"           corner, tree on outcome, {variant}: "
              f"{s2('corner', variant)}")
    print(f"           null,   tree on outcome, cart200: {s2('null', 'cart200')}")

    res = read(S3, "outputs", "s2f_results.csv")

    def s3(cellmaker):
        out = []
        for s in ("null", "smooth_hetero", "axis", "corner", "diagonal"):
            rs = [r for r in res
                  if (r["scenario"], r["cellmaker"]) == (s, cellmaker)]
            out.append(f"{sum(int(r['det_c3']) for r in rs)}/{len(rs)}")
        return ", ".join(out)
    print("  stage 3  detections for null, smooth_hetero, axis, corner, "
          "diagonal")
    print(f"           tree on squared residuals: {s3('cart_r2')}")
    print(f"           tree on outcome:           {s3('cart_y')}")


if __name__ == "__main__":
    stage1()
    stage2()
    stage3()
    headline()
    print("\nALL CHECKS PASSED" if not FAILED
          else f"\n{len(FAILED)} CHECK(S) FAILED")
    sys.exit(1 if FAILED else 0)
