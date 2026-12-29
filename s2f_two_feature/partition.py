"""Partitions and directional face adjacency (D1, D3).

Every adjacency edge between two leaf hyperrectangles has a natural
direction: the single feature axis perpendicular to their shared face.
face_adjacency() therefore returns edges as (i, j, dim); callers build the
undirected union graph (C2) and the per-dimension subgraphs (C3) from the
same edge list. Exactness note: any shared face lies on the hyperplane
x_k = t of a common-ancestor split, and both cells inherit that exact float,
so the equality test is exact; np.isclose is used for safety.
"""

import numpy as np
from sklearn.tree import DecisionTreeRegressor


# ---------------- CART-on-y partition (D3 primary) -----------------------------

def cart_partition(X, y, min_leaf, seed):
    tree = DecisionTreeRegressor(min_samples_leaf=min_leaf, random_state=seed)
    tree.fit(X, y)
    t = tree.tree_
    d = X.shape[1]
    lo0, hi0 = X.min(0).astype(float), X.max(0).astype(float)
    boxes = {}

    def walk(node, lo, hi):
        if t.children_left[node] == -1:
            boxes[node] = np.stack([lo, hi], axis=1)
            return
        f, thr = t.feature[node], t.threshold[node]
        lo_l, hi_l = lo.copy(), hi.copy()
        hi_l[f] = min(hi_l[f], thr)
        walk(t.children_left[node], lo_l, hi_l)
        lo_r, hi_r = lo.copy(), hi.copy()
        lo_r[f] = max(lo_r[f], thr)
        walk(t.children_right[node], lo_r, hi_r)

    walk(0, lo0.copy(), hi0.copy())
    leaf_nodes = np.array(sorted(boxes))
    B = np.stack([boxes[i] for i in leaf_nodes])
    remap = {v: i for i, v in enumerate(leaf_nodes)}
    gid = np.array([remap[v] for v in tree.apply(X)])
    return B, gid


# ---------------- balanced KD partition (D3 secondary) --------------------------

def kd_partition(X, target_leaf):
    """Median splits on the widest-range dimension until leaves hold fewer
    than 2*target_leaf points. Deterministic; uniform-ish leaf sizes."""
    n, d = X.shape
    boxes, assign = [], np.empty(n, int)

    def split(idx, lo, hi):
        if len(idx) < 2 * target_leaf:
            assign[idx] = len(boxes)
            boxes.append(np.stack([lo, hi], axis=1))
            return
        k = int(np.argmax(hi - lo))
        med = float(np.median(X[idx, k]))
        # guard: degenerate median (all equal) -> stop splitting
        left = idx[X[idx, k] <= med]
        right = idx[X[idx, k] > med]
        if len(left) == 0 or len(right) == 0:
            assign[idx] = len(boxes)
            boxes.append(np.stack([lo, hi], axis=1))
            return
        hi_l = hi.copy(); hi_l[k] = med
        lo_r = lo.copy(); lo_r[k] = med
        split(left, lo, hi_l)
        split(right, lo_r, hi)

    split(np.arange(n), X.min(0).astype(float), X.max(0).astype(float))
    return np.stack(boxes), assign


def make_partition(kind, min_leaf, X, y, seed):
    if kind == "cart":
        return cart_partition(X, y, min_leaf, seed)
    if kind == "kd":
        return kd_partition(X, min_leaf)
    raise ValueError(kind)


# ---------------- directional face adjacency (D1) -------------------------------

def face_adjacency(boxes, tol=1e-9):
    """boxes: (L, d, 2) -> edge list [(i, j, dim)] where dim is the axis
    perpendicular to the shared positive-measure face. Corner/edge contact
    of measure zero is excluded (high-D 4-connectivity)."""
    L, d, _ = boxes.shape
    lo, hi = boxes[:, :, 0], boxes[:, :, 1]
    edges = []
    for i in range(L):
        for j in range(i + 1, L):
            touch = np.isclose(hi[i], lo[j], atol=tol) \
                | np.isclose(hi[j], lo[i], atol=tol)
            ov = np.minimum(hi[i], hi[j]) - np.maximum(lo[i], lo[j]) > tol
            k_t = np.where(touch & ~ov)[0]
            if len(k_t) == 1:
                others = np.ones(d, bool)
                others[k_t[0]] = False
                if ov[others].all():
                    edges.append((i, j, int(k_t[0])))
    return edges


def build_graphs(edges, L, d):
    """Union adjacency (C2) and per-dimension adjacency (C3)."""
    adj_all = [[] for _ in range(L)]
    adj_dim = [[[] for _ in range(L)] for _ in range(d)]
    for i, j, k in edges:
        adj_all[i].append(j)
        adj_all[j].append(i)
        adj_dim[k][i].append(j)
        adj_dim[k][j].append(i)
    return adj_all, adj_dim


def graph_stats(adj_all):
    L = len(adj_all)
    deg = np.array([len(a) for a in adj_all])
    seen = np.zeros(L, bool)
    ncomp = 0
    for s in range(L):
        if seen[s]:
            continue
        ncomp += 1
        stack = [s]
        seen[s] = True
        while stack:
            u = stack.pop()
            for v in adj_all[u]:
                if not seen[v]:
                    seen[v] = True
                    stack.append(v)
    return {"n_leaves": L, "mean_degree": float(deg.mean()),
            "min_degree": int(deg.min()), "max_degree": int(deg.max()),
            "n_components": ncomp}


def clusters_of(fired_idx, adj):
    """Connected components of the fired set on an adjacency list."""
    fired = set(int(i) for i in fired_idx)
    seen, out = set(), []
    for s in fired:
        if s in seen:
            continue
        comp, stack = [], [s]
        seen.add(s)
        while stack:
            u = stack.pop()
            comp.append(u)
            for v in adj[u]:
                if v in fired and v not in seen:
                    seen.add(v)
                    stack.append(v)
        out.append(comp)
    return out
