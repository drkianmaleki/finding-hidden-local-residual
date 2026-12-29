# Stage 3 (2F): two features, where every dataset can be looked at

Part of [finding-hidden-local-residual](../README.md), which explains the idea and the method.

Stage 2 ended with a miss: with cells taken from a tree grown on the outcome, a subgroup bounded on two features goes undetected in ten dimensions. This stage tests a fix in two dimensions, where a fine grid is affordable as a referee and every dataset can be drawn and inspected.

It addresses two questions, labelled D11 and D12 in the code comments.

- **D11, the partition target.** Should the tree that makes the cells be grown on the outcome, or on the squared residuals?
- **D12, the reuse of the residuals.** If the cells are drawn from the same residuals that are then tested, does the false-alarm rate go up?

The plan was to repeat the test in three and then in ten features. **Neither was run.**

## Setup

- **Data.** 12,000 points, two features uniform on [-1, 1]. The outcome is `1.2 x1 + 0.5 sin(2 x1)` plus Gaussian noise of standard deviation 1. Feature x2 does not affect the mean, like the inert features of stage 2.
- **Hidden factor.** +1.5 or -1.5 with equal probability inside the region.
- **Scenarios.** `null`; `smooth_hetero` (noise standard deviation rising from 1 to 2 along x2); `axis` (x1 > 0.2); `corner` (x1 > 0.2 and x2 > 0.2); `diagonal` (x1 + x2 > 0.8).
- **Model.** One model, the depth-1 gradient-boosted model of stage 2, so that the sheets stay readable.
- **Replicates.** 200 datasets per scenario. Every cell-maker sees the same datasets.

**Eight ways of making cells** (`cellmakers.py`):

| name | cells |
|---|---|
| `grid10`, `grid20`, `grid30` | equal-count grids with about 120, 30 and 13 points per cell. `grid20` is the referee |
| `strips` | 24 slabs along each feature, the C1 baseline of stage 2 |
| `cart_y` | leaves of a tree grown on the outcome, at least 200 points per leaf. This is the stage 2 method |
| `cart_r2` | leaves of a tree grown on the squared residuals. This is the proposed fix |
| `cart_r2_split` | the same tree, grown on a random half of the data (at least 100 points per leaf) and tested on the other half |
| `kd` | KD tree, about 200 points per leaf |

The inference is the stage 2 code: `partition.py` and `pipeline.py` are byte-identical copies of the stage 2 files. A cell fires at the 10% Gaussian null quantile of `det H` for its size, clusters are scored by mass along each direction, the maximum statistic corrects for the two directions, the null comes from 300 shuffles, and the level is 5%. Cells with fewer than 8 points are ignored.

## Results

All numbers are in `report_2f.txt`.

**Detections out of 200 datasets:**

| cell-maker | `null` | `smooth_hetero` | `axis` | `corner` | `diagonal` |
|---|---:|---:|---:|---:|---:|
| `grid10` | 5 | 7 | 200 | 200 | 200 |
| `grid20` | 2 | 4 | 200 | 200 | 197 |
| `grid30` | 2 | 4 | 118 | 94 | 88 |
| `strips` | 9 | 7 | 200 | 12 | 149 |
| `cart_y` | 11 | 9 | 200 | 199 | 199 |
| `cart_r2` | 7 | 5 | 200 | 200 | 200 |
| `cart_r2_split` | 4 | 8 | 200 | 200 | 200 |
| `kd` | 6 | 13 | 200 | 200 | 200 |

**IoU between the points in fired cells and the true region** (mean over detected datasets):

| cell-maker | `axis` | `corner` | `diagonal` |
|---|---:|---:|---:|
| `grid10` | 0.858 | 0.651 | 0.590 |
| `grid20` | 0.555 | 0.413 | 0.412 |
| `grid30` | 0.365 | 0.259 | 0.265 |
| `strips` | 0.858 | 0.153 | 0.267 |
| `cart_y` | 0.853 | 0.446 | 0.443 |
| `cart_r2` | 0.850 | 0.623 | 0.573 |
| `cart_r2_split` | 0.866 | 0.662 | 0.592 |
| `kd` | 0.764 | 0.549 | 0.598 |

What the tables say:

- **D11.** The tree on squared residuals detects every subgroup in 200 of 200 datasets and keeps its false alarms at 7 and 5 of 200. Compared with the tree on the outcome it places the corner and the diagonal better (IoU 0.62 against 0.45, and 0.57 against 0.44).
- **D12.** Growing the tree on one half and testing on the other gives 4 and 8 false alarms, against 7 and 5 without splitting. Neither is above the nominal 10 of 200. With 200 datasets, this rules out a large bias and cannot rule out a small one.
- **The tree on the outcome is not blind in two features.** It detects the corner in 199 of 200 datasets. With only two features, once the signal in x1 is used up the tree has nowhere else to cut, so it cuts x2 at places unrelated to the corner. `test_sanity.py` shows the difference on one corner dataset: 2 leaves that lie at least 80% inside the corner for the tree on the outcome, 8 for the tree on squared residuals, whose first split is on x2 at 0.20, the true boundary. So this stage cannot show that the fix repairs the ten-feature miss. That needs the runs that were not done.
- **The slabs stay blind to the corner** even in two features: 12 of 200.
- **Very small cells lose power.** `grid30` has about 13 points per cell, below the smallest size in the threshold table (15). Its false alarms stay low (2 and 4 of 200), but it detects only 88 to 118 of 200.

### The culprit read-out, and a corrected label

A culprit is only reported after a detection, so a run without a detection can never be "correct". The summary column `culprit_acc` is the share of **all** runs with a correct culprit. The earlier report printed it under the plain heading "culprit accuracy". `report_2f.txt` now shows it next to the share of detected runs.

For `corner` and `diagonal` the set of correct answers contains both features, and there are only two features. Every valid answer therefore counts as correct, `culprit_acc` simply repeats the detection rate, and the share of detected runs is 1. **Only the `axis` row tests the read-out**, and there a coin toss would score one half:

| cell-maker | correct, share of all 200 runs | correct, share of detected runs |
|---|---:|---:|
| `grid10` | 0.975 | 0.975 (195/200) |
| `grid20` | 0.780 | 0.780 (156/200) |
| `grid30` | 0.540 | 0.915 (108/118) |
| `strips` | 1.000 | 1.000 (200/200) |
| `cart_y` | 0.850 | 0.850 (170/200) |
| `cart_r2` | 0.955 | 0.955 (191/200) |
| `cart_r2_split` | 0.860 | 0.860 (172/200) |
| `kd` | 0.980 | 0.980 (196/200) |

## The diagnostic sheets

`outputs/sheets/` holds 15 pages: replicates 0, 1 and 2 of each scenario. The sheets and the sweep share the function `analysis.analyze`, so every picture corresponds to a row of `s2f_results.csv`.

- **Row 1, the truth.** The points coloured by hidden factor, the surface fitted by the model, and the residuals.
- **Row 2, what the method sees.** Residual histograms inside and outside the region, `det H` on the referee grid (low values are red), and the fired cells (hatched) with the significant cluster outlined.
- **Row 3, three cell-makers on the same data.** Tree on the outcome, tree on squared residuals, KD tree. Cells are coloured by `det H`, fired cells are hatched, and the significant cluster is outlined.
- **Bottom lines.** Detection, culprit and IoU for all eight cell-makers.

## How to run

```bash
pip install -r requirements.txt       # numpy scipy scikit-learn matplotlib
python test_sanity.py                 # a few seconds
python run_all.py                     # the sheets, then the sweep
python make_report.py > report_2f.txt
```

- The full run took about 50 minutes on the laptop that produced the committed results. `QUICK = True` in `config.py` gives a smoke test with 20 datasets per scenario and 80 shuffles (about 3 minutes on a 4-core Linux VM).
- A run writes into `outputs/` and replaces the committed files. `git checkout -- .` restores them.
- In Windows PowerShell 5, `>` writes UTF-16. Use `python make_report.py | Out-File -Encoding utf8 report_2f.txt` there.

## Outputs

| file | content |
|---|---|
| `outputs/s2f_results.csv` | one row per scenario, replicate and cell-maker: `det_c2`, `det_c3`, `iou`, `culprit_dir`, `culprit_ok`, `culprit_valid`, `n_cells`, `n_fired` |
| `outputs/s2f_summary.csv` | means per scenario and cell-maker: `det_c3`, `iou` (detected datasets only), `culprit_acc` (share of all runs), `mean_cells` |
| `outputs/sheets/*.png` | the diagnostic sheets |
| `report_2f.txt` | the condensed tables printed by `make_report.py` |

`culprit_dir` is 0 for x1 and 1 for x2, and -1 when no culprit was reported. For `cart_r2_split`, `iou` is computed on the held-out half.

## Reproducibility

Each dataset and each cell-maker has its own seed. A complete rerun on Linux in December 2026 gave 7,959 of 8,000 rows identical to the committed file. The other 41 differ by one fired cell, one leaf or a change in IoU, and none changes a detection or culprit outcome, so every count in the tables above was reproduced.
