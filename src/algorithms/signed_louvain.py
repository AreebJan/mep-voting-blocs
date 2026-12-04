"""Signed Louvain: our extension of Louvain to graphs with negative edges.

Ordinary (unsigned) Louvain comes from networkx (analysis/communities.py). networkx has no
signed version, so this one is ours. It is built on the group's own Louvain (Jazmin,
archive/Louvain_Attempt_Jazmin.ipynb): the same two phases, local moving and aggregation,
with the gain formula and the aggregation changed for signed modularity.

Why signed: once the main SVD dimensions are removed from the votes (analysis/
residual_graph.py), two MEPs can disagree MORE than their map positions predict, which
gives negative similarities. Signed modularity (Gomez, Jensen & Arenas 2009) splits the
weights into a positive part W+ and a negative part W- (both >= 0, W = W+ - W-):
    Q = [ Q+ * 2m+  -  Q- * 2m- ] / (2m+ + 2m-)
where Q+ and Q- are ordinary modularities of W+ and W-. Positive edges inside a community
raise Q and negative ones lower it. W+ and W- are aggregated separately (adding them would
let positive and negative weights cancel). Tested in tests/test_signed_louvain.py; on our
residual graphs it does not beat Louvain on the positive edges alone (analysis/
modifications.py), so the final analysis uses the latter.
"""
import numpy as np
from collections import defaultdict


def modularity(A, labels, gamma=1.0):
    """Ordinary modularity of a partition (numpy; used for the two parts of the signed one):
    Q = sum over communities c of  in_c / 2m - gamma * (tot_c / 2m)^2

    in_c is the edge weight inside c (counted twice, since A is symmetric)
    tot_c is the sum of the degrees of the nodes in c
    """
    labels = np.asarray(labels)
    degrees = A.sum(axis=1)
    two_m = degrees.sum()
    if two_m == 0:
        return 0.0
    Q = 0.0
    for community in np.unique(labels):
        nodes = np.where(labels == community)[0]
        internal = A[np.ix_(nodes, nodes)].sum()
        total_degree = degrees[nodes].sum()
        Q += internal / two_m
        Q -= gamma * (total_degree / two_m) ** 2
    return Q


def signed_modularity(W, labels, gamma=1.0):
    """Signed modularity of a partition of a symmetric weight matrix W (any sign)."""
    W = np.asarray(W, dtype=float)
    Wp, Wn = np.clip(W, 0, None), np.clip(-W, 0, None)
    mp, mn = Wp.sum(), Wn.sum()                       # these are 2m+ and 2m-
    if mp + mn == 0:
        return 0.0
    Qp = modularity(Wp, labels, gamma) if mp > 0 else 0.0
    Qn = modularity(Wn, labels, gamma) if mn > 0 else 0.0
    return (Qp * mp - Qn * mn) / (mp + mn)


def local_moving_signed(Ap, An, rng, gamma=1.0, max_passes=30, tol=1e-10):
    """Step 1 for a signed graph (Ap = positive part, An = negative part)."""
    n = Ap.shape[0]
    labels = np.arange(n, dtype=int)
    dp, dn = Ap.sum(axis=1), An.sum(axis=1)
    two_mp, two_mn = dp.sum(), dn.sum()
    if two_mp + two_mn == 0:
        return labels

    tot_p = {i: float(dp[i]) for i in range(n)}
    tot_n = {i: float(dn[i]) for i in range(n)}
    counts = {i: 1 for i in range(n)}
    next_label = n

    for _ in range(max_passes):
        moves = 0
        for node in rng.permutation(n):
            kp, kn = dp[node], dn[node]
            if kp == 0 and kn == 0:
                continue
            old = int(labels[node])
            tot_p[old] -= kp
            tot_n[old] -= kn
            counts[old] -= 1

            # signed edge weight from the node to each neighbouring community
            links = defaultdict(float)
            for neighbor in np.flatnonzero(Ap[node] + An[node]):
                if neighbor != node:
                    links[int(labels[neighbor])] += float(Ap[node, neighbor] - An[node, neighbor])

            # gain of moving the node into c (up to a positive constant):
            #   k_i,in(c) - gamma * (k+_i tot+_c / 2m+  -  k-_i tot-_c / 2m-)
            # written so that with no negative edges it is the same float as above
            def score(c):
                s = links[c] - gamma * kp * tot_p[c] / two_mp if two_mp > 0 else links[c]
                if two_mn > 0:
                    s += gamma * kn * tot_n[c] / two_mn
                return s

            best, best_score = old, score(old)
            for c in links:
                s = score(c)
                if s > best_score + tol:
                    best, best_score = c, s

            if counts[old] > 0 and best_score < -tol:
                best = next_label
                next_label += 1
                tot_p[best] = tot_n[best] = 0.0
                counts[best] = 0

            labels[node] = best
            tot_p[best] += kp
            tot_n[best] += kn
            counts[best] += 1
            if best != old:
                moves += 1
        if moves == 0:
            break
    return labels


def louvain_signed(W, seed=42, gamma=1.0, max_levels=20, verbose=False):
    """Louvain on a symmetric weight matrix that may have negative entries.
    Gives back a community number for each node."""
    W = np.asarray(W, dtype=float).copy()
    assert W.ndim == 2 and W.shape[0] == W.shape[1]
    assert np.allclose(W, W.T)
    np.fill_diagonal(W, 0)
    Ap, An = np.clip(W, 0, None), np.clip(-W, 0, None)

    original_W = W.copy()
    original_labels = np.arange(len(W))
    rng = np.random.default_rng(seed)

    for level in range(max_levels):
        labels = local_moving_signed(Ap, An, rng, gamma=gamma)
        _, labels = np.unique(labels, return_inverse=True)
        original_labels = labels[original_labels]
        n_communities = labels.max() + 1
        if verbose:
            Q = signed_modularity(original_W, original_labels, gamma)
            print(f"Level {level + 1}: {n_communities} communities, signed modularity = {Q:.4f}")
        if n_communities == len(Ap):
            break
        H = np.eye(n_communities)[labels]
        Ap, An = H.T @ Ap @ H, H.T @ An @ H              # merge both parts separately
    return original_labels
