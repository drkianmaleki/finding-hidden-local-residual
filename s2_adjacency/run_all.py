"""Run the S2 adjacency settlement study (full factorial D1-D10)."""
import time
import config as C
import exp_s2

if __name__ == "__main__":
    t0 = time.time()
    print(f"S2 adjacency study | QUICK={C.QUICK} seed={C.MASTER_SEED}")
    print(f"scenarios={C.SCENARIOS}")
    print(f"models={C.MODELS}")
    print(f"variants={C.PARTITION_VARIANTS} reps={C.N_REPS} "
          f"perms={C.N_PERMUTATIONS}")
    exp_s2.run()
    print(f"\nTotal {(time.time()-t0)/60:.1f} min. "
          f"Now run: python make_report.py > report_s2.txt")
