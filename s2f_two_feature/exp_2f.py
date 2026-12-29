"""Stage 2F sweep: full factorial (scenario x rep x cell-maker) -> CSVs."""

import os
import time
import numpy as np
from sklearn.ensemble import GradientBoostingRegressor
import config as C
import scenarios2f as S
import pipeline as PL
import analysis as A


def fit_residuals(X, y, seed):
    m = GradientBoostingRegressor(random_state=seed, **C.GBM1)
    m.fit(X, y)
    return y - m.predict(X), m


def run():
    os.makedirs(C.OUTPUT_DIR, exist_ok=True)
    thr_table = PL.null_threshold_table(
        np.random.default_rng([C.MASTER_SEED, 7]))
    print("[2f] thresholds: " + ", ".join(f"n={k}:{v:.3f}"
                                          for k, v in thr_table.items()))
    out = os.path.join(C.OUTPUT_DIR, "s2f_results.csv")
    t0 = time.time()
    rows = []
    with open(out, "w") as f:
        f.write("scenario,rep,cellmaker,det_c2,det_c3,iou,culprit_dir,"
                "culprit_ok,culprit_valid,n_cells,n_fired\n")
        for scen in C.SCENARIOS:
            truth = C.CULPRIT_TRUTH.get(scen, set())
            for rep in range(C.N_REPS):
                X, y, region, hidden = S.gen(scen, rep)
                resid, _ = fit_residuals(X, y, seed=rep)
                for cm in C.CELLMAKERS:
                    rng = np.random.default_rng(
                        [C.MASTER_SEED, 11, C.SCENARIOS.index(scen),
                         rep, C.CELLMAKERS.index(cm)])
                    if cm == "strips":
                        rec, _ = A.analyze_strips(X, resid, region, truth,
                                                  thr_table, rng)
                    else:
                        rec, _ = A.analyze(cm, X, y, resid, region, truth,
                                           thr_table, rep, rng)
                    rows.append((scen, cm, rec))
                    f.write(f"{scen},{rep},{cm},{rec['det_c2']},"
                            f"{rec['det_c3']},{rec['iou']:.4g},"
                            f"{rec['culprit_dir']},{rec['culprit_ok']},"
                            f"{rec['culprit_valid']},{rec['n_cells']},"
                            f"{rec['n_fired']}\n")
                f.flush()
            print(f"[2f] {scen} done ({(time.time()-t0)/60:.1f} min)")

    sums = os.path.join(C.OUTPUT_DIR, "s2f_summary.csv")
    with open(sums, "w") as f:
        f.write("scenario,cellmaker,det_c3,iou,culprit_acc,mean_cells\n")
        for scen in C.SCENARIOS:
            for cm in C.CELLMAKERS:
                rs = [r for s, c, r in rows if s == scen and c == cm]
                det = np.mean([r["det_c3"] for r in rs])
                iou_v = [r["iou"] for r in rs if np.isfinite(r["iou"])]
                iou = np.mean(iou_v) if iou_v else np.nan
                acc = np.mean([r["culprit_ok"] for r in rs])
                nc = np.mean([r["n_cells"] for r in rs])
                f.write(f"{scen},{cm},{det:.4g},{iou:.4g},{acc:.4g},"
                        f"{nc:.4g}\n")
    print(f"[2f] results in {out} and {sums} "
          f"({(time.time()-t0)/60:.1f} min total)")


if __name__ == "__main__":
    run()
