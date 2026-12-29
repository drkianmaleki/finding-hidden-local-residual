"""Sanity checks for the S2 package (~2 min). Run before the study:

    python test_sanity.py
"""

import numpy as np
import config as C
import scenarios10d as S
import models as M
import partition as P
import pipeline as PL

print("1. Model zoo availability:")
X, y, region = S.gen("axis", rep=0)
for name in C.MODELS:
    r = M.fit_residuals(name, X[:3000], y[:3000], seed=0)
    print(f"   PASS  {name}: residual sd {r.std():.3f}")

print("2. Partition geometry (CART and KD, 10-D):")
for kind, size in [("cart", 200), ("kd", 200)]:
    boxes, gid = P.make_partition(kind, size, X, y, seed=0)
    L = len(boxes)
    vol = np.prod(boxes[:, :, 1] - boxes[:, :, 0], axis=1).sum()
    tot = np.prod(X.max(0) - X.min(0))
    assert abs(vol - tot) / tot < 1e-6, f"{kind}: leaves must tile the space"
    edges = P.face_adjacency(boxes)
    adj_all, adj_dim = P.build_graphs(edges, L, C.N_FEATURES)
    g = P.graph_stats(adj_all)
    assert g["n_components"] == 1, f"{kind}: graph must be connected"
    assert g["min_degree"] >= 1, f"{kind}: no isolated leaves in a tiling"
    dims = {k for _, _, k in edges}
    n_dir = sum(1 for k in range(C.N_FEATURES)
                if any(adj_dim[k][i] for i in range(L)))
    print(f"   PASS  {kind}{size}: {L} leaves tile exactly, connected, "
          f"degrees {g['min_degree']}..{g['max_degree']}, edges span "
          f"{n_dir} directions")
    if kind == "kd":
        sizes = np.bincount(gid, minlength=L)
        assert sizes.min() >= size // 2, "KD leaf sizes reasonable"

print("3. End-to-end on the axis scenario (gbm1) - detection + culprit:")
resid = M.fit_residuals("gbm1", X, y, seed=0)
rng = np.random.default_rng(5)
thr_table = PL.null_threshold_table(np.random.default_rng(6))
boxes, gid = P.make_partition("cart", 200, X, y, seed=0)
L = len(boxes)
edges = P.face_adjacency(boxes)
adj_all, adj_dim = P.build_graphs(edges, L, C.N_FEATURES)
sizes = np.bincount(gid, minlength=L)
thr = PL.interp_thresholds(thr_table, sizes)
dh, z = PL.det_h_by_group(resid, gid, L)
obs_c2, fired = PL.union_mass(dh, thr, adj_all)
dmass, dsize, _ = PL.directional_masses(dh, thr, adj_dim)
ebd = PL.edges_by_dim(edges, C.N_FEATURES)
G_obs, ecounts = PL.grad_energy(dh, ebd)
assert len(fired) >= 3, f"expected several fired leaves, got {len(fired)}"
q = PL.leaf_permutation_null(z, gid, L, thr, adj_all, adj_dim, ebd, rng)
assert obs_c2 > q["c2"], "C2 should detect the axis scenario"
det_dirs = [k for k in range(C.N_FEATURES) if dmass[k] > q["c3_max"]]
assert det_dirs, "C3 max-stat should detect"
cdir, cp, cvalid = PL.culprit_from_gradient(G_obs, q["grad_null"], ecounts)
print(f"   PASS  C2 mass {obs_c2:.2f} > null {q['c2']:.2f}; C3 detects "
      f"dirs {det_dirs}")
print(f"   gradient culprit: x{cdir+1} (p={cp:.4f}, valid={cvalid}); "
      f"edge counts {ecounts.tolist()}")
assert cdir == 0 and cvalid, "gradient culprit should be x1 (Option A)"
Gb = PL.boundary_grad(dh, fired, ebd)
print(f"   secondary boundary-grad argmax: x{int(Gb.argmax())+1}")

print("4. C1 slabs run and return both schemes:")
gids, zs, obs, fmaps, thr_s = PL.slab_setup(resid, X, thr_table)
nulls = PL.slab_permutation_null(gids, zs, thr_s,
                                 np.random.default_rng(8))
print(f"   PASS  obs max map mass {obs.max():.2f}, max-stat null "
      f"{nulls['max']:.2f}")

print("\nALL SANITY CHECKS PASSED")
