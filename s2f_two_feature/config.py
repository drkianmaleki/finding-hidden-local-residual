"""Stage 2F configuration - the two-feature visual settlement study.

Design (fixed Aug 2026): grid referee at 10x10 / 20x20 / 30x30; candidates
strips, tree-on-y, tree-on-r2 (no-split AND split variants - the D12 bias
measurement), KD; N = 12,000; model = the reference depth-1 GBM; three
diagnostic sheets per scenario; frozen S1/S2 inference layer imported
verbatim (fire alpha .10, cluster alpha .05, standardized permutation, mass
statistic, max-stat multiplicity, gradient culprit).
"""

QUICK = False

MASTER_SEED = 20260809

# --- Data ---------------------------------------------------------------------
N_POINTS = 12_000
N_FEATURES = 2                  # x1, x2 ~ Uniform[-1, 1]
NOISE_SD = 1.0
LUMP_D = 1.5

SCENARIOS = ["null", "smooth_hetero", "axis", "corner", "diagonal"]
CULPRIT_TRUTH = {"axis": {0}, "corner": {0, 1}, "diagonal": {0, 1}}

# --- Model (kept single so the sheets stay interpretable) -----------------------
GBM1 = dict(n_estimators=400, max_depth=1, learning_rate=0.1)

# --- Cell-makers ----------------------------------------------------------------
GRID_SIZES = [10, 20, 30]       # k x k equal-count grids; grid20 = referee
TREE_MIN_LEAF = 200
KD_TARGET = 200
N_SLABS = 24                    # strips baseline (per feature)

CELLMAKERS = ["grid10", "grid20", "grid30", "strips",
              "cart_y", "cart_r2", "cart_r2_split", "kd"]
REFEREE = "grid20"

# --- Frozen inference layer (S1/S2) ---------------------------------------------
FIRE_ALPHA = 0.10
CLUSTER_ALPHA = 0.05

# --- Monte Carlo ----------------------------------------------------------------
N_REPS = 20 if QUICK else 200
N_PERMUTATIONS = 80 if QUICK else 300
N_SHEETS = 3                    # diagnostic sheets per scenario (reps 0..2)

NULL_CAL_REPS = 2000 if QUICK else 10000
# grid30 cells hold ~13 points; extend the table into the tiny-n regime
NULL_CAL_SIZES = [15, 25, 50, 100, 200, 400, 800]

OUTPUT_DIR = "outputs"
