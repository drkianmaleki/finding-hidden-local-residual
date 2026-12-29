"""S1 calibration study - configuration.

Switch QUICK = True for a ~1-2 minute smoke test; False for the full run.
All randomness flows from MASTER_SEED; every experiment derives child seeds
deterministically, so results are exactly reproducible.
"""

QUICK = False

MASTER_SEED = 20260807

# Window sizes (n residuals per window/sbin) - the small-window regime.
WINDOW_SIZES = [50, 100, 250, 500]

# --- Experiment 1: null calibration -----------------------------------------
N_NULL_REPS = 2000 if QUICK else 20000     # replicates per window size
NULL_QUANTILES = [0.01, 0.05, 0.10, 0.90, 0.95, 0.99]

# --- Experiment 2: operating curves -----------------------------------------
N_POWER_REPS = 500 if QUICK else 5000      # replicates per (scenario, n) cell

# Two-lump structure: 0.5/0.5 and 0.7/0.3 mixtures of N(-d,s0^2), N(+d,s0^2),
# standardized to unit variance. d is the half-separation BEFORE standardizing,
# with component sd s0 = 1. Effective separation in sd units reported in output.
LUMP_SEPARATIONS = [0.5, 0.75, 1.0, 1.25, 1.5, 2.0, 2.5, 3.0]
# population values (50/50, s0=1): d=0.5 -> det H 1.92 (barely sub-Gaussian)
# ... d=1.5 -> 1.04 ... d=3.0 -> 0.38 (strong bimodality)
LUMP_WEIGHTS = [0.5, 0.7]

# Heteroscedasticity (in-window scale mixture): each point i has its own scale
# sigma_i drawn Uniform[1-g, 1+g]; g sweeps the severity. Gaussian at g=0.
HETERO_GAMMAS = [0.2, 0.4, 0.6, 0.8]

# Contamination: (1-eps) N(0,1) + eps N(0, kappa^2), standardized.
CONTAM_EPS = [0.02, 0.05, 0.10]
CONTAM_KAPPA = 4.0

ALPHAS = [0.05, 0.01]                       # firing thresholds from Exp 1 nulls

# --- Experiment 3: inter-sbin calibration -----------------------------------
N_SBINS = 36
SBIN_SIZES = [50, 150, 330]                 # n per sbin
N_MAP_REPS = 60 if QUICK else 400           # replicate maps per (case, n) cell
N_PERMUTATIONS = 100 if QUICK else 300      # permutation null per map
FIRE_ALPHA = 0.10          # per-sbin firing threshold (from Exp 1 null, det H lower tail)
RUN_ALPHA = 0.05           # cluster-level significance vs permutation null

# Smooth structure case: half-separation grows linearly with |x1| beyond a knee,
# mimicking a missed interaction (no structure near x1 = 0).
STRUCT_KNEE = 0.5          # |x1| below which separation = 0 (x1 in [-2, 2])
STRUCT_DMAX = 1.5          # half-separation at |x1| = 2

# Smooth hetero case: sd varies smoothly, sd(x1) = 1 + HET_AMP * (x1/2)^2
SMOOTH_HET_AMP = 1.0
# Incoherent hetero case: per-sbin sd drawn iid Uniform[1-a, 1+a]
INCOH_HET_AMP = 0.5

# --- Trigger internals -------------------------------------------------------
LAMDEG_R_GRID_START = 0.2
LAMDEG_R_GRID_STOP = 3.0
LAMDEG_R_GRID_NUM = 15
LAMDEG_DELTA = 0.4          # bin width (in sd units) for a, b(r), c(r) counts

PHI_T_GRID_START = 0.4
PHI_T_GRID_STOP = 6.0
PHI_T_GRID_NUM = 15

OUTPUT_DIR = "outputs"
