"""Do our two modifications of course algorithms work better than the versions they would
replace? Each is tested on data it did not see (Louvain) or on cost with identical output
(PCY).

1. Signed Louvain (algorithms/signed_louvain.py) vs Louvain on the positive edges only, on
   the step-3 residual graph. The votes are split at random into halves A and B; both
   methods cluster A's graph and are scored on B's graph (its own SVD, nothing from A leaks
   in): signed modularity, ordinary modularity of the positive edges, and the contrast
   (mean residual similarity within minus between communities). Because smaller
   communities raise the contrast by themselves, the signed method is also run at a higher
   resolution until it finds as many communities as the positive-only one ("matched").
   Result: the negative edges are real but add nothing on unseen votes, so the chain uses
   the positive edges.
2. Multistage PCY (algorithms/frequent_itemsets.py) vs PCY and A-priori, on the dense FOR
   baskets and the sparse rebel baskets: candidate pairs, false candidates (candidates that
   turn out not to be frequent), memory, passes and time, with identical itemsets.
"""
import numpy as np
import pandas as pd
from config import K, SEEDS
from algorithms.signed_louvain import louvain_signed, signed_modularity, modularity
from algorithms import frequent_itemsets as fi
from analysis.communities import best_of_seeds
from analysis import residual_graph as rg


# --- 1. Signed Louvain vs positive edges only ----------------------------------------------
def _best_signed(W, seeds, gamma=1.0):
    runs = [louvain_signed(W, seed=s, gamma=gamma) for s in seeds]
    return max(runs, key=lambda r: signed_modularity(W, r, gamma))


def signed_vs_positive(X, k_dims=2, k_nn=K, n_splits=3, seeds=SEEDS,
                       gammas=(1.0, 1.2, 1.4, 1.6, 1.8, 2.0, 2.5), seed=0):
    rng = np.random.default_rng(seed)
    rows = []
    for split in range(n_splits):
        cols = rng.permutation(X.shape[1])
        A, B = np.sort(cols[: len(cols) // 2]), np.sort(cols[len(cols) // 2:])
        RA, OA = rg.residuals(X[:, A], k=k_dims)
        WA = rg.signed_knn(rg.residual_similarity(RA, OA), k=k_nn)
        RB, OB = rg.residuals(X[:, B], k=k_dims)
        simB = rg.residual_similarity(RB, OB)
        WB = rg.signed_knn(simB, k=k_nn)
        pos, _, _ = best_of_seeds(np.clip(WA, 0, None), seeds=seeds)
        sig = _best_signed(WA, seeds)
        # signed method at the resolution that gives about as many communities as `pos`
        cands = [(abs(c.max() - pos.max()), g, c) for g in gammas
                 for c in [_best_signed(WA, seeds[:5], g)]]
        _, g_m, sig_m = min(cands, key=lambda x: (x[0], x[1]))
        for method, comm, g in [("positive edges only", pos, 1.0), ("signed", sig, 1.0),
                                ("signed, matched size", sig_m, g_m)]:
            shuffled = rng.permutation(comm)
            rows.append(dict(split=split, method=method, gamma=g, n_communities=int(comm.max() + 1),
                             heldout_signed_modularity=signed_modularity(WB, comm),
                             heldout_positive_modularity=modularity(np.clip(WB, 0, None), comm),
                             heldout_contrast=rg._contrast(simB, comm),
                             shuffled_contrast=rg._contrast(simB, shuffled)))
    return pd.DataFrame(rows)


def edge_replication(X, k_dims=2, k_nn=K, seed=0):
    """Are the negative edges real? Edges of half A's graph, looked up in half B's
    similarities: share that keep their sign, and their mean strength."""
    rng = np.random.default_rng(seed)
    cols = rng.permutation(X.shape[1])
    A, B = np.sort(cols[: len(cols) // 2]), np.sort(cols[len(cols) // 2:])
    RA, OA = rg.residuals(X[:, A], k=k_dims)
    RB, OB = rg.residuals(X[:, B], k=k_dims)
    WA = rg.signed_knn(rg.residual_similarity(RA, OA), k=k_nn)
    sB = rg.residual_similarity(RB, OB)
    pos, neg = WA > 0, WA < 0
    return dict(mean_positive_weight=WA[pos].mean(), mean_negative_weight=-WA[neg].mean(),
                positive_kept_sign=np.nanmean(sB[pos] > 0), negative_kept_sign=np.nanmean(sB[neg] < 0))


# --- 2. Multistage PCY vs PCY and A-priori -----------------------------------------------------
def pcy_variants(baskets_by_name, n_buckets=10_007, repeats=3):
    """Support 0.5 for FOR baskets and 0.01 for rebel baskets, as in RQ2."""
    algos = [("A-priori", fi.apriori), ("PCY", fi.pcy), ("multistage PCY", fi.pcy_multistage)]
    rows = []
    for name, b in baskets_by_name.items():
        s = 0.5 if name.startswith("FOR") else 0.01
        ref = None
        for algo, f in algos:
            kw = {} if algo == "A-priori" else dict(n_buckets=n_buckets)
            times = []
            for _ in range(repeats):
                fr, st = f(b, s, max_size=2, **kw)
                times.append(st["time_s"])
            ref = fr if ref is None else ref
            rows.append(dict(baskets=name, support=s, algorithm=algo, identical_to_apriori=fr == ref,
                             passes=st["passes"], frequent_pairs=st["frequent"].get(2, 0),
                             pair_candidates=st["candidates"][2],
                             false_candidates=st["candidates"][2] - st["frequent"].get(2, 0),
                             pass2_bytes=st["memory_bytes"][2], time_s=float(np.median(times))))
    return pd.DataFrame(rows)
