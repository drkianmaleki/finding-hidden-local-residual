"""Condense Stage 2F results: python make_report.py > report_2f.txt"""
import os, csv
import numpy as np
import config as C

with open(os.path.join(C.OUTPUT_DIR, "s2f_summary.csv")) as f:
    rows = list(csv.DictReader(f))
with open(os.path.join(C.OUTPUT_DIR, "s2f_results.csv")) as f:
    runs = list(csv.DictReader(f))   # per-run rows, for detected-only counts

def g(scen, cm, col):
    for r in rows:
        if r["scenario"] == scen and r["cellmaker"] == cm:
            return float(r[col])
    return np.nan

print("STAGE 2F REPORT")
print(f"QUICK={C.QUICK} seed={C.MASTER_SEED} reps={C.N_REPS} "
      f"perms={C.N_PERMUTATIONS} N={C.N_POINTS}")
def head(title):
    print("\n" + "=" * 78 + f"\n{title}\n" + "=" * 78)
    print(f"{'scenario':<15}" + "".join(f"{cm:>14}" for cm in C.CELLMAKERS))

for col, title in [("det_c3", "A. DETECTION (C3 max)"),
                   ("iou", "B. LOCALIZATION IoU (detected reps)")]:
    head(title)
    for s in C.SCENARIOS:
        print(f"{s:<15}" + "".join(f"{g(s, cm, col):>14.3f}"
                                   for cm in C.CELLMAKERS))

# Culprit readout. A culprit is only reported when C3 max detected, so a run
# without a detection can never be correct. C1 therefore mixes detection with
# correctness; C2 divides by the detected runs only.
STRUCTURED = [s for s in C.SCENARIOS if s in C.CULPRIT_TRUTH]

def counts(scen, cm):
    """(runs with a correct culprit, detected runs) for one cell."""
    rs = [r for r in runs if r["scenario"] == scen and r["cellmaker"] == cm]
    return (sum(int(r["culprit_ok"]) for r in rs),
            sum(int(r["det_c3"]) for r in rs))

head("C1. CORRECT CULPRIT, SHARE OF ALL RUNS (no detection = miss)")
for s in STRUCTURED:
    print(f"{s:<15}" + "".join(f"{g(s, cm, 'culprit_acc'):>14.3f}"
                               for cm in C.CELLMAKERS))

head("C2. CORRECT CULPRIT, SHARE OF DETECTED RUNS")
for s in STRUCTURED:
    cells = []
    for cm in C.CELLMAKERS:
        ok, det = counts(s, cm)
        cells.append(f"{ok / det:.3f}" if det else "n/a")
    print(f"{s:<15}" + "".join(f"{c:>14}" for c in cells))
print("counts behind C2 (correct/detected):")
for s in STRUCTURED:
    cells = ["%d/%d" % counts(s, cm) for cm in C.CELLMAKERS]
    print(f"{s:<15}" + "".join(f"{c:>14}" for c in cells))
print("Only the axis row tests the readout. For corner and diagonal the truth")
print("set holds both features, so every valid answer counts as correct: C1")
print("repeats the detection rate and C2 carries no information.")
print("\nD12 check: compare cart_r2 vs cart_r2_split on null/smooth_hetero")
print("(no-split above nominal 0.05 while split at/below it = measured bias)")
print("[end of report - read it next to the sheets in outputs/sheets/]")
