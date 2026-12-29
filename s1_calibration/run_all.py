"""Run the full S1 calibration study: Exp 1 -> Exp 2 -> Exp 3 -> figures.

Usage:
    python run_all.py            # respects QUICK flag in config.py
    python make_report.py > report.txt   # afterwards: the condensed text report
"""

import time
import config as C
import exp1_null_calibration
import exp2_operating_curves
import exp3_intersbin
import plotting

if __name__ == "__main__":
    t0 = time.time()
    print(f"S1 calibration study  |  QUICK={C.QUICK}  seed={C.MASTER_SEED}")
    exp1_null_calibration.run()
    exp2_operating_curves.run()
    exp3_intersbin.run()
    plotting.run()
    print(f"\nAll done in {(time.time()-t0)/60:.1f} min. "
          f"Now run: python make_report.py > report.txt")
