"""Stage 2F cell-makers.

Every cell-maker returns (boxes, gid, edges) in the S2 format:
    boxes  (L, 2, 2) hyperrectangles [lo, hi] per dimension
    gid    (n,) cell index per data point (-1 = not assigned, split variant)
    edges  [(i, j, dim)] directional face adjacency

Grids build their adjacency directly from the lattice (exact, O(L)); tree and
KD partitions use the verbatim S2 face_adjacency.
"""

import numpy as np
from sklearn.tree import DecisionTreeRegressor
import config as C
import partition as P


# ---------------- equal-count grids ---------------------------------------------

def _quantile_edges(x, k):
    e = np.quantile(x, np.linspace(0, 1, k + 1))
    e[0], e[-1] = x.min(), x.max()
    return e


def grid_cells(X, k):
    ex = _quantile_edges(X[:, 0], k)
    ey = _quantile_edges(X[:, 1], k)
    ix = np.clip(np.searchsorted(ex, X[:, 0], side="right") - 1, 0, k - 1)
    iy = np.clip(np.searchsorted(ey, X[:, 1], side="right") - 1, 0, k - 1)
    gid = ix * k + iy
    boxes = np.empty((k * k, 2, 2))
    for a in range(k):
        for b in range(k):
            boxes[a * k + b, 0] = (ex[a], ex[a + 1])
            boxes[a * k + b, 1] = (ey[b], ey[b + 1])
    edges = []
    for a in range(k):
        for b in range(k):
            if a + 1 < k:
                edges.append((a * k + b, (a + 1) * k + b, 0))
            if b + 1 < k:
                edges.append((a * k + b, a * k + b + 1, 1))
    return boxes, gid, edges


# ---------------- trees and KD (S2 machinery) ------------------------------------

def cart_cells(X, target, min_leaf, seed):
    tree = DecisionTreeRegressor(min_samples_leaf=min_leaf, random_state=seed)
    tree.fit(X, target)
    t = tree.tree_
    boxes_d = {}
    lo0, hi0 = X.min(0).astype(float), X.max(0).astype(float)

    def walk(node, lo, hi):
        if t.children_left[node] == -1:
            boxes_d[node] = np.stack([lo, hi], axis=1)
            return
        f, thr = t.feature[node], t.threshold[node]
        lo_l, hi_l = lo.copy(), hi.copy()
        hi_l[f] = min(hi_l[f], thr)
        walk(t.children_left[node], lo_l, hi_l)
        lo_r, hi_r = lo.copy(), hi.copy()
        lo_r[f] = max(lo_r[f], thr)
        walk(t.children_right[node], lo_r, hi_r)

    walk(0, lo0.copy(), hi0.copy())
    leaf_nodes = np.array(sorted(boxes_d))
    boxes = np.stack([boxes_d[i] for i in leaf_nodes])
    remap = {v: i for i, v in enumerate(leaf_nodes)}
    gid = np.array([remap[v] for v in tree.apply(X)])
    edges = P.face_adjacency(boxes)
    return boxes, gid, edges, tree


def kd_cells(X, target_leaf):
    boxes, gid = P.kd_partition(X, target_leaf)
    edges = P.face_adjacency(boxes)
    return boxes, gid, edges


# ---------------- dispatcher -----------------------------------------------------

def make(cellmaker, X, y, resid, rep, rng):
    """Returns (boxes, gid_infer, edges, infer_resid, meta).
    gid_infer / infer_resid are the assignment and residuals actually used
    for inference (differs from the full data only for the split variant)."""
    if cellmaker.startswith("grid"):
        k = int(cellmaker[4:])
        boxes, gid, edges = grid_cells(X, k)
        return boxes, gid, edges, resid, {}
    if cellmaker == "cart_y":
        boxes, gid, edges, tree = cart_cells(X, y, C.TREE_MIN_LEAF, rep)
        return boxes, gid, edges, resid, {"tree": tree}
    if cellmaker == "cart_r2":
        boxes, gid, edges, tree = cart_cells(X, resid ** 2,
                                             C.TREE_MIN_LEAF, rep)
        return boxes, gid, edges, resid, {"tree": tree}
    if cellmaker == "cart_r2_split":
        n = len(X)
        half = rng.permutation(n)
        A, B = half[: n // 2], half[n // 2:]
        boxes, _, edges, tree = cart_cells(
            X[A], resid[A] ** 2, C.TREE_MIN_LEAF // 2, rep)
        # assign the held-out half to the fitted cells
        leaf_of_B = tree.apply(X[B])
        leaf_nodes = np.array(sorted(set(tree.apply(X[A]))))
        remap = {v: i for i, v in enumerate(leaf_nodes)}
        gid_B = np.array([remap.get(v, -1) for v in leaf_of_B])
        ok = gid_B >= 0
        return boxes, gid_B[ok], edges, resid[B][ok], {"tree": tree,
                                                       "B_index": B[ok]}
    if cellmaker == "kd":
        boxes, gid, edges = kd_cells(X, C.KD_TARGET)
        return boxes, gid, edges, resid, {}
    raise ValueError(cellmaker)
