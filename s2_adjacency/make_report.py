"""Condense S2 outputs into one plain-text report:
    python make_report.py > report_s2.txt
"""
import os, csv
import numpy as np
import config as C

def read(p):
    with open(os.path.join(C.OUTPUT_DIR, p)) as f:
        return list(csv.DictReader(f))

def sec(t):
    print("\n" + "=" * 78 + "\n" + t + "\n" + "=" * 78)

print("S2 ADJACENCY SETTLEMENT REPORT")
print(f"QUICK={C.QUICK} seed={C.MASTER_SEED} reps={C.N_REPS} "
      f"perms={C.N_PERMUTATIONS} models={C.MODELS}")

c1 = read("s2_summary_c1.csv")
lf = read("s2_summary_leaf.csv")
leaf_runs = read("s2_leaf.csv")    # per-run rows, for detected-only counts

def g1(scen, model, col):
    for r in c1:
        if r["scenario"] == scen and r["model"] == model:
            return float(r[col])
    return np.nan

def gl(scen, model, var, col):
    for r in lf:
        if (r["scenario"] == scen and r["model"] == model
                and r["variant"] == var):
            return float(r[col])
    return np.nan

PV = "cart200"
sec(f"A. DETECTION BY METHOD (primary variant {PV}); rows=scenario, "
    "cols=model")
for meth, src, col in [("C1 slab (bonf)", "c1", "det_bonf"),
                       ("C1 slab (max)", "c1", "det_max"),
                       ("C2 union graph", "lf", "det_c2"),
                       ("C3 dir (bonf)", "lf", "det_c3_bonf"),
                       ("C3 dir (max)", "lf", "det_c3_max")]:
    print(f"\n  {meth}")
    print("  " + f"{'scenario':<15}" +
          "".join(f"{m:>9}" for m in C.MODELS))
    for s in C.SCENARIOS:
        row = f"  {s:<15}"
        for m in C.MODELS:
            v = g1(s, m, col) if src == "c1" else gl(s, m, PV, col)
            row += f"{v:>9.3f}"
        print(row)

sec("B. LOCALIZATION IoU (structured scenarios, cart200, detected reps)")
print("  " + f"{'scenario':<12}{'model':<8}{'C1 bonf':>9}{'C1 max':>9}"
      f"{'C2':>9}{'C3 max':>9}")
for s in ["axis", "corner", "diagonal"]:
    for m in C.MODELS:
        print(f"  {s:<12}{m:<8}{g1(s,m,'iou_bonf'):>9.3f}"
              f"{g1(s,m,'iou_max'):>9.3f}{gl(s,m,PV,'iou_c2'):>9.3f}"
              f"{gl(s,m,PV,'iou_c3max'):>9.3f}")

sec("C. CULPRIT-AXIS READOUT (cart200; gradient | boundary variant)")
print("  Correct = the winning direction is in the true culprit set (validity")
print("  guard >= 5 edges). A culprit is only reported when C3 max detected,")
print("  so a run without a detection can never be correct.")

print("\n  C1. Correct culprit as a share of ALL runs (no detection = miss)")
print("  " + f"{'scenario':<12}" + "".join(f"{m:>10}" for m in C.MODELS)
      + "   (gradient | boundary variant)")
for s in ["axis", "corner", "diagonal"]:
    row = f"  {s:<12}"
    for m in C.MODELS:
        row += f"{gl(s,m,PV,'culprit_acc'):>5.2f}|" \
               f"{gl(s,m,PV,'bnd_acc'):<4.2f}"
    print(row)

print("\n  C2. Correct culprit as a share of DETECTED runs (correct/detected)")
print("  " + f"{'scenario':<10}{'model':<7}{'detected':>9}"
      f"{'gradient':>17}{'boundary':>17}")
for s in ["axis", "corner", "diagonal"]:
    for m in C.MODELS:
        rs = [r for r in leaf_runs if r["scenario"] == s
              and r["model"] == m and r["variant"] == PV]
        det = sum(int(r["det_c3_max"]) for r in rs)
        cells = []
        for col in ("culprit_ok", "bnd_ok"):
            ok = sum(int(r[col]) for r in rs)
            cells.append(f"{ok / det:.2f} ({ok}/{det})" if det
                         else "n/a (0/0)")
        dn = f"{det}/{len(rs)}"
        print(f"  {s:<10}{m:<7}{dn:>9}{cells[0]:>17}{cells[1]:>17}")

sec("D. SBIN-SIZE SWEEP + PARTITION TARGET (C3 max detection, gbm1)")
print("  " + f"{'scenario':<15}" +
      "".join(f"{v:>9}" for v in ["cart100", "cart200", "cart400", "kd200"]))
for s in C.SCENARIOS:
    print(f"  {s:<15}" + "".join(
        f"{gl(s,'gbm1',v,'det_c3_max'):>9.3f}"
        for v in ["cart100", "cart200", "cart400", "kd200"]))

sec("E. GRAPH HEALTH + RESIDUAL DIAGNOSTICS (cart200, mean over cells)")
print("  " + f"{'model':<8}{'n_leaves':>9}{'degree':>8}{'comps':>7}"
      f"{'region detH':>12}")
for m in C.MODELS:
    nl = np.nanmean([gl(s, m, PV, "n_leaves") for s in C.SCENARIOS])
    dg = np.nanmean([gl(s, m, PV, "mean_degree") for s in C.SCENARIOS])
    nc = np.nanmean([gl(s, m, PV, "n_components") for s in C.SCENARIOS])
    rd = np.nanmean([gl(s, m, PV, "region_dh_mean")
                     for s in ["axis", "corner", "diagonal"]])
    print(f"  {m:<8}{nl:>9.0f}{dg:>8.1f}{nc:>7.1f}{rd:>12.3f}")

print("\nSettlement checklist (D8): calibration rows (null, smooth_hetero)")
print("must be <= 0.05 for a candidate to survive; rank survivors on")
print("corner+diagonal detection and IoU; culprit accuracy breaks ties.")
print("[end of report]")
