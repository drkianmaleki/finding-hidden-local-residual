"""Stage 2F diagnostic sheets: one 3x3 visual page per (scenario, rep).

Row 1 - the truth: points colored by hidden factor; model-fit heatmap;
        residual scatter.
Row 2 - what the method sees: residual histograms in/out of region;
        det H heatmap on the referee grid; fired cells + significant cluster.
Row 3 - candidates on identical data: cart_y, cart_r2, kd partitions drawn
        as their actual boxes, colored by det H, fired cells hatched.
Bottom - verdict strip: detection / culprit / IoU per cell-maker.

Sheets and the sweep share analysis.analyze(), so every picture corresponds
exactly to a CSV row.
"""

import os
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle
from matplotlib.colors import Normalize
import config as C
import scenarios2f as S
import pipeline as PL
import analysis as A
from exp_2f import fit_residuals

CMAP = plt.get_cmap("RdYlBu")          # low det H (alarm) = red
NORM = Normalize(vmin=0.7, vmax=2.6)
GRAY, CORAL, BLUE_PT = "#c8c6bd", "#d85a30", "#378add"


def draw_region(ax, scen):
    if scen == "axis":
        ax.plot([0.2, 0.2], [-1, 1], color="k", lw=1.4, ls="--")
    elif scen == "corner":
        ax.plot([0.2, 0.2], [0.2, 1], color="k", lw=1.4, ls="--")
        ax.plot([0.2, 1], [0.2, 0.2], color="k", lw=1.4, ls="--")
    elif scen == "diagonal":
        ax.plot([-0.2, 1], [1, -0.2], color="k", lw=1.4, ls="--")


def _boxes_panel(ax, extras, title, scen):
    boxes, dh = extras["boxes"], extras["dh"]
    fired = set(extras["fired"].tolist())
    sig = set(extras["sig_cells"].tolist())
    for i, b in enumerate(boxes):
        v = dh[i]
        fc = CMAP(NORM(v)) if np.isfinite(v) else "#eeeeee"
        r = Rectangle((b[0, 0], b[1, 0]), b[0, 1] - b[0, 0],
                      b[1, 1] - b[1, 0], facecolor=fc,
                      edgecolor="white", lw=0.5,
                      hatch="///" if i in fired else None)
        ax.add_patch(r)
    for i in sig:
        b = boxes[i]
        ax.add_patch(Rectangle((b[0, 0], b[1, 0]), b[0, 1] - b[0, 0],
                               b[1, 1] - b[1, 0], fill=False,
                               edgecolor="#26215C", lw=2.0))
    draw_region(ax, scen)
    ax.set_xlim(-1, 1)
    ax.set_ylim(-1, 1)
    ax.set_title(title, fontsize=9)
    ax.set_xticks([])
    ax.set_yticks([])


def make_sheet(scen, rep, thr_table, outdir):
    X, y, region, hidden = S.gen(scen, rep)
    resid, model = fit_residuals(X, y, seed=rep)
    truth = C.CULPRIT_TRUTH.get(scen, set())

    results, extras_by = {}, {}
    for cm in C.CELLMAKERS:
        rng = np.random.default_rng(
            [C.MASTER_SEED, 11, C.SCENARIOS.index(scen), rep,
             C.CELLMAKERS.index(cm)])
        if cm == "strips":
            rec, ex = A.analyze_strips(X, resid, region, truth, thr_table,
                                       rng)
        else:
            rec, ex = A.analyze(cm, X, y, resid, region, truth, thr_table,
                                rep, rng)
        results[cm], extras_by[cm] = rec, ex

    fig, axes = plt.subplots(3, 3, figsize=(12.5, 12.0))
    sub = np.random.default_rng(0).choice(C.N_POINTS, 3500, replace=False)

    # (a) points + hidden factor
    ax = axes[0, 0]
    out_m = hidden[sub] == 0
    ax.scatter(X[sub][out_m, 0], X[sub][out_m, 1], s=3, c=GRAY, lw=0)
    ax.scatter(X[sub][hidden[sub] > 0, 0], X[sub][hidden[sub] > 0, 1],
               s=4, c=CORAL, lw=0, label="hidden +1.5")
    ax.scatter(X[sub][hidden[sub] < 0, 0], X[sub][hidden[sub] < 0, 1],
               s=4, c=BLUE_PT, lw=0, label="hidden \u22121.5")
    draw_region(ax, scen)
    ax.set_title("points + hidden factor", fontsize=9)
    if region.any():
        ax.legend(fontsize=6, loc="lower left")
    ax.set_xlim(-1, 1); ax.set_ylim(-1, 1)
    ax.set_xticks([]); ax.set_yticks([])

    # (b) model fit surface
    ax = axes[0, 1]
    gx = np.linspace(-1, 1, 80)
    GX, GY = np.meshgrid(gx, gx)
    Z = model.predict(np.column_stack([GX.ravel(), GY.ravel()])
                      ).reshape(GX.shape)
    im = ax.pcolormesh(GX, GY, Z, cmap="viridis", shading="auto")
    plt.colorbar(im, ax=ax, fraction=0.046)
    draw_region(ax, scen)
    ax.set_title("model prediction surface", fontsize=9)
    ax.set_xticks([]); ax.set_yticks([])

    # (c) residual scatter
    ax = axes[0, 2]
    sc = ax.scatter(X[sub, 0], X[sub, 1], s=4, c=resid[sub], cmap="RdBu_r",
                    vmin=-2.8, vmax=2.8, lw=0)
    plt.colorbar(sc, ax=ax, fraction=0.046)
    draw_region(ax, scen)
    ax.set_title("residuals (red +, blue \u2212)", fontsize=9)
    ax.set_xlim(-1, 1); ax.set_ylim(-1, 1)
    ax.set_xticks([]); ax.set_yticks([])

    # (d) residual histograms
    ax = axes[1, 0]
    if region.any():
        zin = (resid[region] - resid[region].mean()) / resid[region].std()
        ax.hist(resid[region], bins=60, density=True, alpha=0.65,
                color="#7F77DD",
                label=f"inside region (kurt {np.mean(zin**4):.2f})")
        ax.hist(resid[~region], bins=60, density=True, histtype="step",
                color="#444", label="outside")
        ax.legend(fontsize=6)
    else:
        ax.hist(resid, bins=60, density=True, color="#888780")
    ax.set_title("residual histogram in/out of region", fontsize=9)
    ax.set_yticks([])

    # (e) det H heatmap on the referee grid
    ax = axes[1, 1]
    ref = extras_by[C.REFEREE]
    k = int(np.sqrt(len(ref["boxes"])))
    dhm = ref["dh"].reshape(k, k).T
    ex0 = np.array(sorted(set(ref["boxes"][:, 0, 0]) |
                          {ref["boxes"][:, 0, 1].max()}))
    ey0 = np.array(sorted(set(ref["boxes"][:, 1, 0]) |
                          {ref["boxes"][:, 1, 1].max()}))
    im = ax.pcolormesh(ex0, ey0, dhm, cmap=CMAP, norm=NORM, shading="flat")
    plt.colorbar(im, ax=ax, fraction=0.046, label="det H")
    draw_region(ax, scen)
    ax.set_title(f"det H heatmap ({C.REFEREE} referee)", fontsize=9)
    ax.set_xticks([]); ax.set_yticks([])

    # (f) fired + significant cluster (referee)
    _boxes_panel(axes[1, 2], ref,
                 f"fired (hatch) + significant cluster (outline)", scen)

    # row 3: candidates
    _boxes_panel(axes[2, 0], extras_by["cart_y"], "tree on y", scen)
    _boxes_panel(axes[2, 1], extras_by["cart_r2"], "tree on r\u00b2 "
                 "(proposed fix)", scen)
    _boxes_panel(axes[2, 2], extras_by["kd"], "KD (geometric)", scen)

    def verdict(cm):
        r = results[cm]
        d = "DET" if r["det_c3"] else "\u2014"
        cd = f"x{r['culprit_dir'] + 1}" if r["culprit_dir"] >= 0 else "\u2013"
        iou = f"{r['iou']:.2f}" if np.isfinite(r["iou"]) else "\u2013"
        return f"{cm}: {d} culprit {cd} IoU {iou}"

    line1 = " | ".join(verdict(cm) for cm in
                       ["grid10", "grid20", "grid30", "strips"])
    line2 = " | ".join(verdict(cm) for cm in
                       ["cart_y", "cart_r2", "cart_r2_split", "kd"])
    fig.suptitle(f"scenario: {scen}   rep {rep}   (N={C.N_POINTS}, "
                 f"model: depth-1 GBM)", fontsize=12)
    fig.text(0.5, 0.035, line1, ha="center", fontsize=8.5)
    fig.text(0.5, 0.015, line2, ha="center", fontsize=8.5)
    fig.tight_layout(rect=[0, 0.05, 1, 0.97])
    path = os.path.join(outdir, f"sheet_{scen}_rep{rep}.png")
    fig.savefig(path, dpi=130)
    plt.close(fig)
    return path


def run():
    outdir = os.path.join(C.OUTPUT_DIR, "sheets")
    os.makedirs(outdir, exist_ok=True)
    thr_table = PL.null_threshold_table(
        np.random.default_rng([C.MASTER_SEED, 7]))
    for scen in C.SCENARIOS:
        for rep in range(C.N_SHEETS):
            p = make_sheet(scen, rep, thr_table, outdir)
            print(f"[sheets] {p}")


if __name__ == "__main__":
    run()
