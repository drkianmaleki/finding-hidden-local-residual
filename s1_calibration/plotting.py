"""Figures for the S1 calibration study. Reads Exp 1-3 CSVs from outputs/.

    fig1_null_distributions.png   null densities of key triggers vs n
    fig2_power_curves.png         power vs lump separation, per n (alpha=.05)
    fig3_separation.png           lump-direction firing: structure vs hetero
    fig4_intersbin.png            detection rates per map case and sbin size
"""

import os
import csv
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import config as C

KEY_STATS = ["det_H", "lamdeg_min", "rephi_min", "kurtosis", "dip"]


def _read_csv(path):
    with open(path) as f:
        return list(csv.DictReader(f))


def fig1_null():
    paths = [os.path.join(C.OUTPUT_DIR, f"exp1_null_samples_n{n}.csv")
             for n in C.WINDOW_SIZES]
    if not any(os.path.exists(p) for p in paths):
        # The null-sample files are large and are not kept in the repository;
        # without them there is nothing to draw, so leave the figure alone.
        print("[plots] fig1 skipped: no exp1_null_samples_n*.csv in outputs/ "
              "(python exp1_null_calibration.py regenerates them)")
        return
    fig, axes = plt.subplots(1, len(KEY_STATS), figsize=(4 * len(KEY_STATS), 3.2))
    for ax, stat in zip(axes, KEY_STATS):
        plotted = False
        for n in C.WINDOW_SIZES:
            path = os.path.join(C.OUTPUT_DIR, f"exp1_null_samples_n{n}.csv")
            if not os.path.exists(path):
                continue
            data = np.genfromtxt(path, delimiter=",", names=True)
            v = data[stat]
            v = v[np.isfinite(v)]
            if len(v) == 0:
                continue
            ax.hist(v, bins=60, density=True, histtype="step", label=f"n={n}")
            plotted = True
        ax.set_title(stat)
        if plotted:
            ax.legend(fontsize=7)
    fig.suptitle("Exp 1: null distributions of trigger statistics")
    fig.tight_layout()
    fig.savefig(os.path.join(C.OUTPUT_DIR, "fig1_null_distributions.png"),
                dpi=150)
    plt.close(fig)


def _exp2_rows():
    return _read_csv(os.path.join(C.OUTPUT_DIR, "exp2_operating_curves.csv"))


def fig2_power():
    rows = _exp2_rows()
    fig, axes = plt.subplots(1, len(C.WINDOW_SIZES),
                             figsize=(4 * len(C.WINDOW_SIZES), 3.4),
                             sharey=True)
    for ax, n in zip(axes, C.WINDOW_SIZES):
        for stat in KEY_STATS:
            xs, ys = [], []
            for d in C.LUMP_SEPARATIONS:
                for r in rows:
                    if (r["scenario"] == "two_lump"
                            and float(r["param"]) == d
                            and r["weight"] == "0.5"
                            and int(r["n"]) == n
                            and r["stat"] == stat
                            and r["direction"] == "lump"
                            and float(r["alpha"]) == 0.05):
                        fr = r["fire_rate"]
                        if fr not in ("nan", ""):
                            xs.append(d)
                            ys.append(float(fr))
            if xs:
                ax.plot(xs, ys, marker="o", ms=3, label=stat)
        ax.axhline(0.05, color="gray", lw=0.7, ls=":")
        ax.set_title(f"n = {n}")
        ax.set_xlabel("half-separation d")
        ax.set_ylim(-0.02, 1.02)
    axes[0].set_ylabel("power (alpha = 0.05)")
    axes[0].legend(fontsize=7)
    fig.suptitle("Exp 2: power vs lump separation (50/50 mixture, lump direction)")
    fig.tight_layout()
    fig.savefig(os.path.join(C.OUTPUT_DIR, "fig2_power_curves.png"), dpi=150)
    plt.close(fig)


def fig3_separation():
    """Lump-direction firing on hetero windows (false alarms) vs on lump
    windows (power), one panel per n."""
    rows = _exp2_rows()
    fig, axes = plt.subplots(1, len(C.WINDOW_SIZES),
                             figsize=(4 * len(C.WINDOW_SIZES), 3.4),
                             sharey=True)
    for ax, n in zip(axes, C.WINDOW_SIZES):
        for stat in KEY_STATS:
            xs, ys = [], []
            for g in C.HETERO_GAMMAS:
                for r in rows:
                    if (r["scenario"] == "hetero"
                            and float(r["param"]) == g
                            and int(r["n"]) == n
                            and r["stat"] == stat
                            and r["direction"] == "lump"
                            and float(r["alpha"]) == 0.05):
                        fr = r["fire_rate"]
                        if fr not in ("nan", ""):
                            xs.append(g)
                            ys.append(float(fr))
            if xs:
                ax.plot(xs, ys, marker="s", ms=3, label=stat)
        ax.axhline(0.05, color="gray", lw=0.7, ls=":")
        ax.set_title(f"n = {n}")
        ax.set_xlabel("hetero width gamma")
        ax.set_ylim(-0.02, 1.02)
    axes[0].set_ylabel("lump-direction fire rate on hetero windows")
    axes[0].legend(fontsize=7)
    fig.suptitle("Exp 2: structure-vs-heteroscedasticity separation "
                 "(want: near nominal 0.05)")
    fig.tight_layout()
    fig.savefig(os.path.join(C.OUTPUT_DIR, "fig3_separation.png"), dpi=150)
    plt.close(fig)


def fig4_intersbin():
    path = os.path.join(C.OUTPUT_DIR, "exp3_summary.csv")
    if not os.path.exists(path):
        return
    rows = _read_csv(path)
    cases = list(dict.fromkeys(r["case"] for r in rows))
    fig, axes = plt.subplots(1, 2, figsize=(10, 3.6), sharey=True)
    for ax, key, title in ((axes[0], "detect_rate_run", "max-run statistic"),
                           (axes[1], "detect_rate_mass", "cluster-mass statistic")):
        width = 0.8 / len(C.SBIN_SIZES)
        xs = np.arange(len(cases))
        for i, nsb in enumerate(C.SBIN_SIZES):
            vals = []
            for c in cases:
                v = [float(r[key]) for r in rows
                     if r["case"] == c and int(r["n_sbin"]) == nsb]
                vals.append(v[0] if v else np.nan)
            ax.bar(xs + i * width, vals, width, label=f"n/sbin={nsb}")
        ax.axhline(C.RUN_ALPHA, color="gray", lw=0.7, ls=":")
        ax.set_xticks(xs + width)
        ax.set_xticklabels(cases, rotation=15, fontsize=8)
        ax.set_title(title)
    axes[0].set_ylabel("detection rate")
    axes[0].legend(fontsize=8)
    fig.suptitle("Exp 3: inter-sbin cluster detection rates "
                 "(null and hetero cases should sit near the dotted line or below)")
    fig.tight_layout()
    fig.savefig(os.path.join(C.OUTPUT_DIR, "fig4_intersbin.png"), dpi=150)
    plt.close(fig)


def run():
    fig1_null()
    fig2_power()
    fig3_separation()
    fig4_intersbin()
    print("[plots] figures written to outputs/")


if __name__ == "__main__":
    run()
