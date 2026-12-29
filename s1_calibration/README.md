# Stage 1 (S1): calibration in small windows

Part of [finding-hidden-local-residual](../README.md), which explains the idea and the method.

This stage asks three things about shape statistics computed on 50 to 500 residuals:

1. What values do they take on pure Gaussian noise? This gives the thresholds.
2. How often do they detect a two-lump distribution, and do they stay quiet when the only oddity is unequal noise?
3. Does a cluster test over neighbouring bins keep its false-alarm rate?

## Terms

- **Window** or **sbin**: one small region of feature space, which here means one sample of residuals. "sbin" is the name used in the code.
- **Trigger**: a statistic with a threshold. It *fires* when it goes beyond the threshold in a chosen direction.
- **Lump direction** and **tail direction**: the direction in which a statistic moves for two-lump data and for heavy-tailed data. Each statistic is tested separately in each direction it has.

## The statistics

All are computed on one window, standardised to mean 0 and standard deviation 1 (`stats_triggers.py`).

| name | what it is | lump direction | tail direction |
|---|---|---|---|
| `det_H` | kurtosis - skewness^2 - 1, the Hankel determinant of the first four moments; 2 for a Gaussian, 0 for two points | low | high |
| `lamdeg_min` | minimum over r of a - sqrt(b c), where a, b and c are density estimates near 0, +r and -r; negative when the centre is emptier than the sides | low | none |
| `rephi_min` | minimum over t of the real part of the empirical characteristic function | low | none |
| `kurtosis` | fourth standardised moment; 3 for a Gaussian | low | high |
| `skewness` | third standardised moment; recorded, not used as a trigger | none | none |
| `sig_mad` | standard deviation divided by the median absolute deviation; 1.4826 for a Gaussian | low | high |
| `jarque_bera` | the Jarque-Bera normality statistic | high | high |
| `dip` | Hartigan's dip statistic, from the `diptest` package | high | none |

The RESET specification test is not included. It works on a regression, not on a window of residuals, and belongs with a real-data comparison that is not part of this repository.

## The three experiments

**Exp 1, null calibration** (`exp1_null_calibration.py`). 20,000 pure-Gaussian windows at each of n = 50, 100, 250, 500. The 1%, 5%, 10%, 90%, 95% and 99% quantiles of every statistic become the thresholds used by the other experiments.

**Exp 2, operating curves** (`exp2_operating_curves.py`). 5,000 windows per setting. Firing rates at the Exp 1 thresholds for:

- two-lump mixtures: half-separation d from 0.5 to 3.0 between lumps of standard deviation 1, in 50/50 and 70/30 proportions;
- unequal noise inside the window: each point has its own noise scale, drawn uniformly from [1 - g, 1 + g], with g from 0.2 to 0.8;
- contamination: a share eps of 2%, 5% or 10% of points drawn with 4 times the standard deviation.

**Exp 3, clusters along a line of bins** (`exp3_intersbin.py`; "inter-sbin" in the code). Maps of 36 bins along one feature with 50, 150 or 330 points per bin. A bin fires when its `det_H` is below the 10% null quantile. Two cluster statistics are tried: the longest run of fired bins, and the largest *mass* of a run (the summed shortfall below the threshold). Each is compared with 300 shuffles of the residuals across bins, at a 5% level. 400 maps per case. Four cases:

- `null`: Gaussian noise everywhere;
- `smooth_structure`: two lumps whose separation is zero near the centre and grows toward the ends, the pattern a missed interaction would leave;
- `smooth_hetero`: one lump, with a noise level that varies smoothly along the feature;
- `incoherent_hetero`: one lump, with a different noise level in every bin.

The shuffle is applied to residuals that have been standardised within each bin. The docstring of `permutation_null` in `exp3_intersbin.py` gives the reason.

## Results

All numbers are in `report.txt`; the per-setting values are in `outputs/`.

**Power of `det_H`, 50/50 lumps, 5% level** (share of 5,000 windows):

| points per window | d = 1.0 | d = 1.25 | d = 1.5 | d = 2.0 |
|---|---:|---:|---:|---:|
| 50 | 0.211 | 0.445 | 0.726 | 0.976 |
| 100 | 0.344 | 0.703 | **0.937** | 0.999 |
| 250 | 0.658 | 0.966 | 0.999 | 1.000 |
| 500 | 0.910 | 1.000 | 1.000 | 1.000 |

Plain kurtosis is within 0.02 of `det_H` in every cell of this table. The dip statistic and `lamdeg_min` need larger separations (0.483 and 0.386 at n = 100, d = 1.5).

**Unequal lumps (70/30).** `det_H` holds up better than kurtosis: 0.812 against 0.426 at n = 50, d = 2.0, and 0.999 against 0.902 at n = 500, d = 1.5.

**Unequal noise.** On heteroscedastic windows the lump-direction alarm of `det_H` fires in at most 4.0% of windows (n = 50, g = 0.2) and in less than 0.1% once g reaches 0.8 at n = 100 or more. The Jarque-Bera statistic, which reacts to any departure from normality, fires on up to 99.9% of the same windows.

**Contamination.** In the tail direction `det_H` fires on 58% of windows at n = 50 and on all 5,000 at n = 500, for eps = 5%.

**Clusters along a line** (detections out of 400 maps):

| case | statistic | 50 per bin | 150 per bin | 330 per bin |
|---|---|---:|---:|---:|
| `null` | mass | 9 | 13 | 25 |
| `null` | run | 1 | 4 | 10 |
| `smooth_structure` | mass | 189 | 398 | 400 |
| `smooth_structure` | run | 63 | 208 | 146 |
| `smooth_hetero` | mass | 11 | 11 | 16 |
| `smooth_hetero` | run | 10 | 3 | 9 |
| `incoherent_hetero` | mass | 15 | 19 | 16 |
| `incoherent_hetero` | run | 5 | 3 | 5 |

A nominal 5% is 20 of 400. The mass statistic is the one carried into the later stages. It is far more powerful than the run length, and its one count above 20 (25 of 400 for `null` at 330 per bin) was not followed up.

## How to run

```bash
pip install -r requirements.txt       # numpy scipy matplotlib diptest
python test_sanity.py                 # under a second
python run_all.py                     # Exp 1, 2, 3 and the figures
python make_report.py > report.txt
```

- The full run took about 16 minutes on the laptop that produced the committed results. Set `QUICK = True` in `config.py` for a smoke test (27 seconds on a 4-core Linux VM).
- A run writes into `outputs/` and replaces the committed files. `git checkout -- .` restores them. A run also writes the four null-sample files, which git ignores. After a `QUICK` run they hold 2,000 rows each and no longer belong to the committed thresholds; remove them with `git clean -fX outputs`.
- In Windows PowerShell 5, `>` writes UTF-16. The committed `report.txt` is UTF-8. Use `python make_report.py | Out-File -Encoding utf8 report.txt` there.
- `test_sanity.py` checks the statistics against known large-sample values on 200,000-point samples and exits with status 1 if a check fails.

## Outputs

| file | content |
|---|---|
| `outputs/exp1_thresholds.csv` | `n, stat, quantile, value`: null quantiles of each statistic |
| `outputs/exp1_null_samples_n{n}.csv` | one row per null window, one column per statistic. **Not in the repository** (about 4 MB each). `python exp1_null_calibration.py` regenerates them in about 15 seconds |
| `outputs/exp2_operating_curves.csv` | `scenario, param, weight, n, stat, direction, alpha, fire_rate`. `scenario` is `two_lump`, `hetero` or `contam`; `param` is d, g or eps; `direction` is `lump` or `tail` |
| `outputs/exp3_intersbin.csv` | one row per map: `case, n_sbin, rep, n_fired, max_run, max_mass, null95_run, null95_mass, detect_run, detect_mass` |
| `outputs/exp3_summary.csv` | `case, n_sbin, mean_fired, detect_rate_run, detect_rate_mass` |
| `outputs/fig1_null_distributions.png` to `fig4_intersbin.png` | null distributions, power curves, firing on unequal noise, cluster detection rates |
| `report.txt` | the condensed tables printed by `make_report.py` |

`plotting.py` skips figure 1 when the null-sample files are absent, so that it does not overwrite the committed figure with an empty one.

## Reproducibility

All randomness comes from `MASTER_SEED` in `config.py`. A complete rerun on Linux in December 2026 reproduced `exp1_thresholds.csv`, `exp2_operating_curves.csv` and `exp3_intersbin.csv` byte for byte. The regenerated null-sample files matched the originals to at least 11 significant digits. They were not bit-identical, because sums and cosines round differently across platforms.
