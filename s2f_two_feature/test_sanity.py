"""Stage 2F sanity (~1 min): python test_sanity.py"""
import numpy as np
import config as C
import scenarios2f as S
import cellmakers as CM
import pipeline as PL
import analysis as A
from exp_2f import fit_residuals

print("1. Grid geometry:")
X, y, region, hidden = S.gen("corner", rep=0)
boxes, gid, edges = CM.grid_cells(X, 20)
assert len(boxes) == 400 and gid.max() == 399
vol = np.prod(boxes[:, :, 1] - boxes[:, :, 0], axis=1).sum()
tot = np.prod(X.max(0) - X.min(0))
assert abs(vol - tot) / tot < 1e-9, "grid must tile the space"
dims = [d for _, _, d in edges]
assert dims.count(0) == 380 and dims.count(1) == 380, "lattice edges"
print(f"   PASS  400 cells tile exactly; 380 x1-edges + 380 x2-edges")

print("2. The key S2 phenomenon transfers to 2-D:")
resid, _ = fit_residuals(X, y, seed=0)
def purity_stats(boxes, gid):
    L = len(boxes)
    sizes = np.bincount(gid, minlength=L)
    pur = np.bincount(gid, weights=region.astype(float),
                      minlength=L) / np.maximum(sizes, 1)
    return (pur > 0.8).sum()

by, gy, _, tree_y = CM.cart_cells(X, y, C.TREE_MIN_LEAF, 0)
br, gr, _, tree_r2 = CM.cart_cells(X, resid ** 2, C.TREE_MIN_LEAF, 0)
hp_y, hp_r2 = purity_stats(by, gy), purity_stats(br, gr)
x2thr_r2 = tree_r2.tree_.threshold[tree_r2.tree_.feature == 1]
print(f"   high-purity (>0.8) leaves: tree-on-y {hp_y}, tree-on-r2 {hp_r2}")
print(f"   tree-on-r2 root split: x{tree_r2.tree_.feature[0]+1} at "
      f"{tree_r2.tree_.threshold[0]:.2f}")
assert any(0.15 <= v <= 0.25 for v in x2thr_r2), \
    "r2 tree should cut x2 near the true boundary 0.2"
assert hp_r2 >= 5 and hp_r2 > hp_y, \
    "r2 supervision should mint clearly more high-purity cells"
print("   PASS  2-D refinement: cart_y cuts x2 incidentally (few aligned"
      " cells); cart_r2 cuts x2 AT the boundary (many)")

print("3. End-to-end corner detection with the referee grid:")
thr_table = PL.null_threshold_table(np.random.default_rng(6))
rng = np.random.default_rng(5)
rec, ex = A.analyze("grid20", X, y, resid, region,
                    C.CULPRIT_TRUTH["corner"], thr_table, 0, rng)
print(f"   grid20: det={rec['det_c3']} culprit_dir={rec['culprit_dir']} "
      f"iou={rec['iou']:.2f} fired={rec['n_fired']}")
assert rec["det_c3"] == 1, "referee should detect the corner"
rec2, _ = A.analyze("cart_r2", X, y, resid, region,
                    C.CULPRIT_TRUTH["corner"], thr_table, 0, rng)
print(f"   cart_r2: det={rec2['det_c3']} culprit_dir={rec2['culprit_dir']} "
      f"iou={rec2['iou']:.2f}")
rec3, _ = A.analyze("cart_r2_split", X, y, resid, region,
                    C.CULPRIT_TRUTH["corner"], thr_table, 0, rng)
print(f"   cart_r2_split: det={rec3['det_c3']}")
print("\nALL SANITY CHECKS PASSED")
