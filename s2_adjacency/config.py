"""S2 adjacency settlement study - configuration.

Implements design decisions D1-D10, fixed before the run (Aug 2026); the
full list is in README.md:
  D1  candidates: C1 axis slabs, C2 undirected leaf graph, C3 directional
  D2  multiplicity: BOTH Bonferroni and max-statistic, for C1 and C3
  D3  partition target: CART-on-y primary; balanced KD run alongside
  D4  sbin sizes: {100, 200, 400}
  D5  scenarios: null, smooth_hetero, axis, corner, diagonal
  D6  thresholds frozen from S1 (fire alpha .10 lower-tail det H, cluster .05)
  D7  metrics: detection, point-mass IoU, graph health, culprit-axis accuracy
      (culprit counted only for clusters of >= 2 leaves)
  D8  settlement procedure: calibration gate -> corner/diagonal ranking ->
      culprit tiebreak
  D9  comprehensive full run; QUICK flag for smoke tests only
  D10 model zoo: gbm1 (reference model), xgb, rf, ridge - datasets are
      shared across models per (scenario, rep) for paired comparison

Switch QUICK = True for a smoke test (~10 min); False for the full run
(several hours - this is intentional per D9).
"""

QUICK = False

MASTER_SEED = 20260808

# --- Data ---------------------------------------------------------------------
N_POINTS = 12_000
N_FEATURES = 10                 # X ~ Uniform[-1, 1]^10
NOISE_SD = 1.0
LUMP_D = 1.5                    # hidden +/- amplitude inside the region

SCENARIOS = ["null", "smooth_hetero", "axis", "corner", "diagonal"]
# ground-truth culprit feature sets for the structured scenarios
CULPRIT_TRUTH = {"axis": {0}, "corner": {0, 1}, "diagonal": {0, 1}}

# --- Models (D10) --------------------------------------------------------------
MODELS = ["gbm1", "xgb", "rf", "ridge"]

GBM1 = dict(n_estimators=400, max_depth=1, learning_rate=0.1)
XGB = dict(n_estimators=250, max_depth=4, learning_rate=0.08,
           subsample=0.9, colsample_bytree=0.9, reg_lambda=1.0,
           tree_method="hist", n_jobs=1)
RF = dict(n_estimators=300, min_samples_leaf=5, n_jobs=-1)
RIDGE = dict(alpha=1.0)

# --- Partition variants (D3 + D4) ----------------------------------------------
# (kind, min_leaf): CART-on-y at three sizes + balanced KD at the middle size
PARTITION_VARIANTS = [("cart", 100), ("cart", 200), ("cart", 400),
                      ("kd", 200)]
PRIMARY_VARIANT = ("cart", 200)

# --- Frozen inference layer (D6) ------------------------------------------------
FIRE_ALPHA = 0.10               # per-sbin det H lower-tail firing
CLUSTER_ALPHA = 0.05            # family-wise cluster-level alpha

# --- Axis-slab baseline (C1) ----------------------------------------------------
N_SLABS = 24                    # equal-count slabs per feature axis

# --- Monte Carlo sizes ----------------------------------------------------------
N_REPS = 15 if QUICK else 150   # replicate datasets per (scenario, model)
N_PERMUTATIONS = 80 if QUICK else 300

# Null-threshold table for per-sbin firing, simulated once at startup:
NULL_CAL_REPS = 2000 if QUICK else 10000
NULL_CAL_SIZES = [50, 100, 200, 400, 800]

# Culprit validity guard (D7): directional info requires clusters of >= this
MIN_CLUSTER_LEAVES = 2

OUTPUT_DIR = "outputs"
