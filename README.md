# Finding a hidden subgroup from the local shape of residuals

[![sanity checks](https://github.com/drkianmaleki/finding-hidden-local-residual/actions/workflows/sanity.yml/badge.svg)](https://github.com/drkianmaleki/finding-hidden-local-residual/actions/workflows/sanity.yml)
[![status: paused](https://img.shields.io/badge/status-paused%20since%20August%202026-lightgrey)](https://github.com/drkianmaleki/finding-hidden-local-residual#status)
[![license: MIT](https://img.shields.io/badge/license-MIT-blue)](https://github.com/drkianmaleki/finding-hidden-local-residual/blob/main/LICENSE)

A simulation study of one idea: **look at the shape of a model's residuals inside small regions of the feature space, and use it to find a subgroup the model cannot see.**

The repository holds three finished stages. Between them they contain one positive result, one negative result, a proposed fix that passed its first test, and a list of tests that were never run. The project has been paused since August 2026.

Everything here is simulated, so the true subgroup is always known. Nothing has been tried on real data.

## The question

A regression model can fit well on average and still be wrong for a subgroup that is defined by something missing from the data. Picture a region of the feature space where an unrecorded yes/no factor pushes the outcome up for half the cases and down for the other half. The model predicts the middle, so the residuals in that region still average zero and an ordinary residual plot shows nothing. What changes is their shape: instead of one bell-shaped lump there are two.

Three questions follow.

1. Can a two-lump shape be detected in windows of 50 to 500 points, and told apart from plain unequal noise?
2. With several features, can the method say where the subgroup is?
3. Does the answer depend on the model that produced the residuals?

## The method in plain words

1. Fit a model and take its residuals.
2. Cut the feature space into small cells: equal-count bins along one feature, a grid, or the leaves of a tree.
3. In each cell, standardise the residuals and compute one number, `det H = kurtosis - skewness^2 - 1`. It is 2 for Gaussian noise and falls toward 0 as the residuals split into two lumps. Unequal noise inside a cell pushes it up, not down, so it does not look like a subgroup.
4. A cell *fires* when its `det H` is in the lowest 10% of what Gaussian noise gives at that sample size. The thresholds are simulated.
5. Fired cells that touch each other form a cluster. The largest cluster is scored by its *mass*, the summed shortfall of its cells below the threshold, and compared with the same score after shuffling the standardised residuals across cells 300 times. Beating 95% of the shuffles counts as a detection.
6. A detection has two read-outs: how well the fired cells overlap the true region (intersection over union, IoU), and the feature along which `det H` changes most between neighbouring cells (the "culprit").

`det H` is the determinant of the 3x3 Hankel matrix of the first four moments. Stage 1 compares it with six other shape statistics.

## What the three stages showed

### Stage 1: the shape number works in small windows

Folder [`s1_calibration/`](s1_calibration/). Windows of 50, 100, 250 and 500 points; 20,000 Gaussian windows per size for the thresholds and 5,000 windows per setting for power.

- **Power.** With 100 points per window, `det H` flags a 50/50 two-lump mixture at half-separation 1.5 (lump means 3 component standard deviations apart) in **93.7%** of windows, at a 5% false-alarm level. With 50 points the figure is 72.6%, with 250 points 99.9%.
- **Unequal noise does not set it off.** On windows whose only peculiarity is unequal noise, the two-lump alarm of `det H` fires in at most 4.0% of windows, below the nominal 5%, and less often as the noise gets more unequal.
- **Unequal lumps.** For a 70/30 mixture `det H` keeps power where plain kurtosis loses it: 81% against 43% at 50 points and half-separation 2.0.
- **Clusters along a line.** On maps of 36 bins, a subgroup whose separation grows smoothly away from the centre is detected in 189 of 400 maps at 50 points per bin, 398 of 400 at 150 and 400 of 400 at 330. Maps with no structure, or with unequal noise only, are flagged in 9 to 25 of 400 maps, where the nominal 5% would be 20.

![Power of five of the shape statistics against lump separation, for four window sizes](s1_calibration/outputs/fig2_power_curves.png)

### Stage 2: in ten features it finds an axis-aligned subgroup and misses a corner

Folder [`s2_adjacency/`](s2_adjacency/). 12,000 points, ten uniform features, an outcome that depends on three of them, noise with standard deviation 1, and a hidden factor of ±1.5 inside one region. 150 datasets per scenario, each fitted with four models. The cells are the leaves of a regression tree grown on the outcome.

Detections out of 150 datasets (leaves of at least 200 points, directional cluster test):

| scenario | region with the hidden factor | GBM, depth 1 | XGBoost | random forest | ridge |
|---|---|---:|---:|---:|---:|
| null | none | 4 | 11 | 7 | 4 |
| smooth_hetero | none; the noise level varies along one feature | 1 | 6 | 1 | 5 |
| axis | x1 > 0.2 | 150 | 150 | 150 | 150 |
| corner | x1 > 0.2 and x2 > 0.2 | 12 | 10 | 14 | 10 |
| diagonal | x1 + x2 > 0.8 | 49 | 30 | 32 | 54 |

- The subgroup bounded by one feature is found every time, with every model.
- **The corner subgroup is found in 6.7% to 9.3% of datasets**, barely above the 2.7% to 7.3% false-alarm rate on data with no subgroup. When it is flagged, the fired cells hardly overlap the true corner: IoU 0.05 to 0.10, against 0.71 to 0.74 for the axis region.
- The corner figure depends on leaf size. Leaves of at least 400 points give 0.7% to 8.7%; leaves of at least 100 points give 15% to 20%.
- The four models show the same pattern.

The study's reading is that the miss comes from the cells, not from the statistic or the model. Feature x2 does not move the outcome on average, so a tree grown on the outcome has no reason to split on it. Its leaves run the full length of x2, each one mixes corner and non-corner points, and the two lumps are diluted.

### Stage 3: a fix that works in two features

Folder [`s2f_two_feature/`](s2f_two_feature/). The proposed fix is to grow the tree on the **squared residuals** instead of the outcome, so that splits fall where the spread of the residuals changes. This stage tests it with two features, where a fine grid can act as referee and every dataset can be drawn. 200 datasets per scenario, one model (depth-1 GBM).

Detections out of 200 datasets:

| how the cells are made | null | smooth_hetero | axis | corner | diagonal |
|---|---:|---:|---:|---:|---:|
| tree on squared residuals (the fix) | 7 | 5 | 200 | 200 | 200 |
| same, tree grown on one half of the data and tested on the other | 4 | 8 | 200 | 200 | 200 |
| tree on the outcome (the stage 2 method) | 11 | 9 | 200 | 199 | 199 |
| 20 x 20 grid (referee) | 2 | 4 | 200 | 200 | 197 |
| slabs along each feature | 9 | 7 | 200 | 12 | 149 |

- The tree on squared residuals detects all three subgroups in **200 of 200** datasets, with 7 and 5 false alarms among the 200 datasets of each scenario that has no subgroup (3.5% and 2.5%, nominal 5%).
- It also places the corner better than the tree on the outcome: IoU 0.62 against 0.45.
- Growing the tree on one half of the data and testing on the other half changes nothing that 200 datasets can show: the same detections, and 4 and 8 false alarms against 7 and 5.

![One corner dataset: truth, residuals, det H on the referee grid, and three ways of making cells](s2f_two_feature/outputs/sheets/sheet_corner_rep0.png)

In the bottom row, the tree on the outcome (left) cuts almost only along x1. The tree on squared residuals (middle) puts cell edges on the boundary of the corner.

## What it did not show

- **The fix is untested where the failure happens.** In two features the tree on the outcome also detects the corner, in 199 of 200 datasets: with only two features it runs out of useful cuts on x1 and cuts x2 anyway. Stage 3 shows that the fix works and does no harm in two features. It does not show that the fix repairs the ten-feature miss of stage 2.
- **The three-feature and ten-feature runs of the fix were planned and never run.**
- **No real data.** Every number comes from simulated data with uniform features and Gaussian noise. Stages 2 and 3 use one effect size (±1.5 against noise of 1) and one sample size (12,000).
- **The culprit read-out is weak outside the axis case.** In stage 2 it names the right feature in 94% to 99% of axis datasets, but for the corner it is right in 3 to 5 of the 10 to 14 detected datasets per model. In stage 3 the corner and diagonal scores accept either feature and so carry no information. The stage READMEs give the tables.
- **False-alarm rates rest on 150 to 400 datasets per setting.** With 150 datasets, a true rate of 5% will often come out anywhere between about 2% and 8%. Several null cells are above 5% (11 of 150 for XGBoost in the table above). None was followed up.
- **The XGBoost results are not exactly reproducible** across machines; see [Reproducibility](#reproducibility).

## Status

Paused in August 2026, after stage 3. The next steps would have been the three-feature and ten-feature runs of the squared-residual partition, then real data.

## Repository layout

```
s1_calibration/     stage 1: window-level calibration and power
s2_adjacency/       stage 2: ten features, four models, three ways of defining neighbouring cells
s2f_two_feature/    stage 3: two features, eight ways of making cells, diagnostic sheets
check_results.py    recomputes every summary table and report from the per-run CSV files
requirements.txt    union of the three stage requirement files
```

Each stage folder is self-contained: the code, an `outputs/` folder with the per-run CSV files of the full run, a text report, and a README with the design, the full results and how to read them. Code comments use the stage labels S1, S2 and 2F.

## How to run

```bash
python -m venv .venv
source .venv/bin/activate             # Windows: .venv\Scripts\activate
pip install -r requirements.txt

python check_results.py               # a few seconds

cd s1_calibration  && python test_sanity.py && cd ..     # under a second
cd s2_adjacency    && python test_sanity.py && cd ..     # about 10 seconds
cd s2f_two_feature && python test_sanity.py && cd ..     # a few seconds
```

`check_results.py` reads only the CSV files in the repository. It recomputes each summary table from the per-run rows, regenerates the three reports, compares all of it with the committed files, and prints the headline numbers quoted above. It changes no files.

To rerun a stage from scratch, run `python run_all.py` inside its folder and then `python make_report.py > report.txt` (each stage README gives the report's file name). Every `config.py` has a `QUICK` switch for a small smoke test. **A run writes into `outputs/` and replaces the committed results.** `git checkout -- .` restores them. A stage 1 run also writes its four null-sample files there. After a `QUICK` run, remove them with `git clean -fX s1_calibration/outputs`; until then `check_results.py` skips the threshold check and says why.

| stage | full run on the original laptop | `QUICK` run on a 4-core Linux VM |
|---|---|---|
| 1 | about 16 minutes | 27 seconds |
| 2 | about 2 hours 15 minutes | about 11 minutes, split over three parallel processes |
| 3 | about 50 minutes | about 3 minutes |

The full-run times are read off the timestamps of the original output files. The `QUICK` times were measured in December 2026.

## Left out of the repository

Four files, `s1_calibration/outputs/exp1_null_samples_n{50,100,250,500}.csv`, about 4 MB each. They hold the 20,000 simulated null values of each statistic. The thresholds computed from them are in `exp1_thresholds.csv`, which is in the repository. To regenerate the four files:

```bash
cd s1_calibration
python exp1_null_calibration.py       # about 15 seconds
```

They are listed in `.gitignore`.

## Reproducibility

Every run is seeded (`MASTER_SEED` in each `config.py`). In stages 2 and 3 each dataset has its own seed, so any single row can be recomputed without the rest.

The committed results were produced on Windows with Python 3.12 on 7 and 8 August 2026. In December 2026 they were re-run on Linux (Python 3.10, NumPy 2.2.6, scikit-learn 1.7.2, XGBoost 3.2.0 in its CPU-only build, diptest 0.12.0) as a check:

- **Stage 1, complete rerun.** `exp1_thresholds.csv`, `exp2_operating_curves.csv` and `exp3_intersbin.csv` came out byte-identical. The regenerated null-sample files agree with the originals to at least 11 significant digits, not bit for bit.
- **Stage 3, complete rerun.** 7,959 of 8,000 rows are identical. The other 41 differ by one fired cell, one leaf, or a change in IoU. No detection or culprit outcome differs.
- **Stage 2, partial rerun** of 78 of the 750 datasets (the first 30 corner datasets and the first 12 of each other scenario). For the GBM, random forest and ridge models, 1,146 of 1,170 rows are identical and no detection or culprit outcome differs. **The XGBoost rows do not reproduce:** 59 of 390 rerun rows are identical and 49 change a detection or culprit outcome. Five XGBoost versions from 3.2.0 to 3.5.0 were tried on Linux and none matched. The version used for the committed run was not recorded, and the cause was not established. Read the XGBoost columns as the outcome of that one run.

The sanity checks and `check_results.py` also pass on Python 3.12 with NumPy 2.6.0, scikit-learn 1.10.0 and XGBoost 3.5.0. The lower version bounds in the requirement files were not re-tested.

## Who did what

The idea and the study design are Kian Maleki's. The code was written with AI coding assistants under his direction. Work on the idea began around June 2026. The three stages here were coded and run on 7 and 8 August 2026.

This public copy was prepared in December 2026 from the working folder, again with an AI coding assistant. Internal notes were rewritten for outside readers, large regenerable files were left out, the checks described under Reproducibility were run, and one mislabelled table was corrected. The stage 2 culprit-accuracy table said it counted detected runs only, but it averaged over all runs, and the stage 3 table did the same under a plain heading. Both reports now show both versions.

## Licence

MIT. See [LICENSE](LICENSE).
