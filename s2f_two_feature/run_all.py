"""Stage 2F: sheets first (fast, for eyes), then the sweep (for numbers)."""
import time
import config as C
import viz2f, exp_2f

if __name__ == "__main__":
    t0 = time.time()
    print(f"Stage 2F | QUICK={C.QUICK} seed={C.MASTER_SEED} "
          f"reps={C.N_REPS} perms={C.N_PERMUTATIONS}")
    viz2f.run()
    exp_2f.run()
    print(f"\nTotal {(time.time()-t0)/60:.1f} min. "
          "Inspect outputs/sheets/*.png, then run: "
          "python make_report.py > report_2f.txt")
