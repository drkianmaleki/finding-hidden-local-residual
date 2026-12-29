# Stage 2 (S2): ten features, four models

Part of [finding-hidden-local-residual](../README.md), which explains the idea and the method.

Stage 1 tested the cluster idea along a single line of bins. This stage moves it to ten features. It had two aims: to decide what "neighbouring cells" should mean in several dimensions, and to check that the result does not depend on the model that produced the residuals.

Its main outcome is negative. With cells taken from a tree grown on the outcome, the method finds a subgroup bounded by one feature every time and misses a subgroup bounded by two.

## Setup

- **Data.** 12,000 points, ten features, each uniform on [-1, 1]. The outcome is `1.2 x1 - 0.8 x4 + 0.5 sin(2 x5)` plus Gaussian noise of standard deviation 1. Features x2, x3 and x6 to x10 do not affect the mean.
- **Hidden factor.** Inside one region, every point is shifted by +1.5 or -1.5 with equal probability, independently of the features. No model can learn it.
- **Scenarios.**

  | name | region with the hidden factor |
  |---|---|
  | `null` | none |
  | `smooth_hetero` | none; the noise standard deviation rises from 1 to 2 along x3 |
  | `axis` | x1 > 0.2 |
  | `corner` | x1 > 0.2 and x2 > 0.2 |
  | `diagonal` | x1 + x2 > 0.8 |

- **Replicates.** 150 datasets per scenario. A dataset is seeded by its scenario and replicate number only, so all four models see the same data.

## Design decisions

These were fixed before the run. The codes D1 to D10 appear in the code comments.

- **D1, candidates for "neighbouring".**
  - C1, axis slabs: 24 equal-count slabs along each feature. Each feature gives a line of bins, tested as in stage 1.
  - C2, leaf graph: the cells are the leaves of a partition tree. Two leaves are neighbours when they share a face.
  - C3, directional leaf graph: the same leaves, but clusters are formed along one feature direction at a time.
- **D2, multiplicity.** C1 looks at ten maps and C3 at ten directions. Two corrections are computed from the same shuffles so that they can be compared pair by pair: Bonferroni, and the maximum statistic across maps or directions.
- **D3, partition.** A regression tree grown on the outcome (`cart`) is the primary choice. A KD tree, which splits at medians and ignores the outcome, runs alongside (`kd`).
- **D4, leaf sizes.** At least 100, 200 or 400 points per leaf for the regression tree, 200 for the KD tree. `cart200` is the primary variant.
- **D5, scenarios.** As listed above.
- **D6, inference.** Taken unchanged from stage 1: a cell fires when `det H` is below the 10% Gaussian null quantile for its size, clusters are scored by mass, the null comes from 300 shuffles of standardised residuals, and the cluster level is 5%.
- **D7, measures.** Detection rate, IoU between the points in fired cells and the true region, health of the neighbour graph, and culprit accuracy.
- **D8, how the candidates were to be judged.** First false alarms on `null` and `smooth_hetero` at or below 5%, then detection and IoU on `corner` and `diagonal`, then culprit accuracy as a tie-break.
- **D9, a full run.** The long run is intended. `QUICK` is for smoke tests only.
- **D10, models.** `gbm1`: gradient boosting with 400 trees of depth 1, the reference model of the study. It is additive, so it cannot represent an interaction between features. `xgb`: XGBoost, 250 trees of depth 4. `rf`: a random forest of 300 trees. `ridge`: linear, so it also misses the sine term. All residuals are training residuals.

**Culprit read-out.** The culprit is read from the directional gradient: for each direction k, the mean squared difference in `det H` between neighbouring leaves along k, with a p-value from the same shuffles. The winner is the direction with the smallest p-value among directions with at least 5 edges, and it is only reported when C3 (maximum statistic) detected. The direction in which the fired cluster extends is not used, because a region extends along the features that do not bound it. A second read-out, the mean jump in `det H` across the edge of the fired set, is recorded in the columns `bnd_dir` and `bnd_ok` for comparison.

## Results

All numbers are in `report_s2.txt`. Counts below are out of 150 datasets, in the order `gbm1`, `xgb`, `rf`, `ridge`.

**Detection with the primary variant (`cart200`, C3 with the maximum statistic):**

| scenario | gbm1 | xgb | rf | ridge |
|---|---:|---:|---:|---:|
| `null` | 4 | 11 | 7 | 4 |
| `smooth_hetero` | 1 | 6 | 1 | 5 |
| `axis` | 150 | 150 | 150 | 150 |
| `corner` | 12 | 10 | 14 | 10 |
| `diagonal` | 49 | 30 | 32 | 54 |

**The corner under every candidate** (`cart200` for C2 and C3):

| candidate | gbm1 | xgb | rf | ridge |
|---|---:|---:|---:|---:|
| C1 slabs, Bonferroni | 8 | 5 | 3 | 7 |
| C1 slabs, maximum statistic | 8 | 8 | 4 | 7 |
| C2 leaf graph | 8 | 9 | 14 | 10 |
| C3 directional, Bonferroni | 9 | 8 | 2 | 10 |
| C3 directional, maximum statistic | 12 | 10 | 14 | 10 |

No candidate reaches 10%. For comparison, the same candidates fire on 0 to 14 of the 150 `null` datasets.

**The corner under every partition** (C3 with the maximum statistic):

| partition | gbm1 | xgb | rf | ridge |
|---|---:|---:|---:|---:|
| `cart100` | 30 | 22 | 28 | 28 |
| `cart200` | 12 | 10 | 14 | 10 |
| `cart400` | 9 | 7 | 1 | 13 |
| `kd200` | 39 | 33 | 8 | 38 |

Leaves of at least 100 points give 15% to 20%. The KD tree gives 22% to 26% for three of the models and 5% for the random forest. Nothing comes close to the 150 of 150 for the axis region, and the KD tree pays elsewhere: it detects the axis region in only 81 to 84 of 150 datasets.

**The diagonal** is found in 30 to 54 datasets by C3 on `cart200`. The slabs with the maximum statistic find it more often for three of the models (114, 41 and 115 for `gbm1`, `xgb` and `ridge`) and less often for the random forest (17).

**Where the fired cells are** (IoU with the true region, `cart200`, C3 with the maximum statistic, detected datasets only): 0.71 to 0.74 for the axis region, 0.09 to 0.21 for the diagonal, 0.05 to 0.10 for the corner.

**How much signal the models leave.** The mean `det H` in leaves that lie at least 80% inside the region is 1.10 for `gbm1` and `ridge`, 1.19 for `xgb` and 1.44 for `rf`. Lower means a stronger two-lump shape. The random forest leaves the weakest one, which is consistent with it absorbing part of the hidden factor by fitting individual points.

### Why the corner is missed

Feature x2 does not move the outcome on average, so a tree grown on the outcome has no reason to split on it. Its leaves run the full length of x2, each one mixes corner and non-corner points, and the two lumps are diluted. `test_sanity.py` prints the number of neighbour pairs in each direction for one dataset: 87, 2, 2, 75, 67, 1, 1, 0, 0, 0. Almost all cell boundaries lie along x1, x4 and x5, the three features that carry the mean.

Stage 3 tests a fix: grow the tree on the squared residuals instead.

### The culprit read-out, and a corrected label

A culprit is only reported when C3 detected, so a run without a detection can never be "correct". The summary column `culprit_acc` (and `bnd_acc`) is the share of **all** runs with a correct culprit. Earlier versions of the report and of this README said that it counted detected runs only. That was wrong. `report_s2.txt` now shows both. For `cart200`, gradient read-out:

| scenario | model | detected | correct, share of all 150 runs | correct, share of detected runs |
|---|---|---:|---:|---:|
| `axis` | gbm1 | 150 | 0.98 | 0.98 (147/150) |
| `axis` | xgb | 150 | 0.99 | 0.99 (148/150) |
| `axis` | rf | 150 | 0.94 | 0.94 (141/150) |
| `axis` | ridge | 150 | 0.98 | 0.98 (147/150) |
| `corner` | gbm1 | 12 | 0.03 | 0.42 (5/12) |
| `corner` | xgb | 10 | 0.03 | 0.50 (5/10) |
| `corner` | rf | 14 | 0.03 | 0.29 (4/14) |
| `corner` | ridge | 10 | 0.02 | 0.30 (3/10) |
| `diagonal` | gbm1 | 49 | 0.21 | 0.65 (32/49) |
| `diagonal` | xgb | 30 | 0.11 | 0.53 (16/30) |
| `diagonal` | rf | 32 | 0.11 | 0.53 (17/32) |
| `diagonal` | ridge | 54 | 0.25 | 0.69 (37/54) |

For `corner` and `diagonal` either x1 or x2 counts as correct. The corner rows rest on 10 to 14 detections each and should not be read as more than that. The boundary read-out is right more often than the gradient on the detected corner datasets (9/12, 9/10, 7/14, 8/10) and less often on the axis (111 to 120 of 150). No chance-level baseline was computed for either.

## Reading `report_s2.txt`

- **A** Detection by candidate, `cart200`. The `null` and `smooth_hetero` rows are false-alarm rates and should be near or below 0.05.
- **B** IoU on detected datasets.
- **C** The culprit read-out: C1 over all runs, C2 over detected runs.
- **D** Leaf-size sweep and the KD tree, for `gbm1`.
- **E** The neighbour graph (45 leaves on average, 8.7 neighbours per leaf, always one connected component) and the `det H` left in the region by each model.

## How to run

```bash
pip install -r requirements.txt        # numpy scipy scikit-learn xgboost
python test_sanity.py                  # about 10 seconds
python run_all.py                      # the full run
python make_report.py > report_s2.txt
```

- The full run took about 2 hours 15 minutes on the laptop that produced the committed results: 5 scenarios x 150 datasets x 4 models, each evaluated under 4 partitions with 300 shuffles, plus the slab baseline.
- `QUICK = True` in `config.py` gives a smoke test with 15 datasets per scenario and 80 shuffles. It took about 11 minutes on a 4-core Linux VM, split over three parallel processes. It is for checking the install, not for conclusions.
- A run writes into `outputs/` and replaces the committed files. `git checkout -- .` restores them. The per-run files are flushed after every dataset, so an interrupted run still leaves usable rows.
- In Windows PowerShell 5, `>` writes UTF-16. Use `python make_report.py | Out-File -Encoding utf8 report_s2.txt` there.

## Outputs

| file | content |
|---|---|
| `outputs/s2_c1.csv` | one row per scenario, model and replicate: slab detections and IoU under both corrections, and the residual standard deviation |
| `outputs/s2_leaf.csv` | one row per scenario, model, replicate and partition: `det_c2`, `det_c3_bonf`, `det_c3_max`, the two IoUs, the gradient culprit (`culprit_dir`, `culprit_p`, `culprit_ok`, `culprit_valid`), the boundary read-out (`bnd_dir`, `bnd_ok`), graph statistics, the number of fired leaves, and `region_dh_mean` |
| `outputs/s2_summary_c1.csv`, `outputs/s2_summary_leaf.csv` | means per cell. `culprit_acc` and `bnd_acc` are shares of all runs |
| `report_s2.txt` | the condensed tables printed by `make_report.py` |

Directions are numbered from 0 in the files, so `culprit_dir = 0` is x1. A value of -1 means that no culprit was reported.

## Reproducibility

Each dataset and each model fit has its own seed, so any row can be recomputed alone. In December 2026, 78 of the 750 datasets were re-run on Linux (the first 30 `corner` datasets and the first 12 of each other scenario). For `gbm1`, `rf` and `ridge`, 1,146 of 1,170 rows were identical and no detection or culprit outcome differed. The `xgb` rows did not reproduce: 59 of 390 were identical and 49 changed a detection or culprit outcome. XGBoost 3.2.0, 3.3.0, 3.4.0, 3.4.1 and 3.5.0 all gave residual standard deviations that differ from the committed ones in the third decimal for most of the datasets tried. The version used for the committed run was not recorded and the cause was not established.
