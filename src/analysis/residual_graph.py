"""What organises voting once the main SVD dimensions are taken out? (builds on RQ1)

The 2D SVD map separates groups and not countries. But parallel analysis shows that
many more dimensions carry real signal (analysis/dimensionality.py), so the map leaves
real structure out. Here we cluster exactly that structure:

1. Residuals: each MEP's votes minus what their position on the first k SVD dimensions
   predicts (k = 2, the map). Only votes the MEP cast count; absences stay missing.
2. Similarity: the correlation of two MEPs' residuals over the votes they both cast
   (at least MIN_SHARED). It is negative when two MEPs disagree MORE than their map
   positions predict, so the graph needs both signs.
3. Signed kNN graph: each MEP keeps its K most similar and K most dissimilar colleagues.
4. Our signed Louvain (algorithms/louvain.py), best of the seeds by signed modularity.
5. AMI of the residual communities with group, national party and country, next to
   shuffled-label baselines, as in RQ1. As a baseline for the method, the same graph
   with the negative edges dropped and ordinary Louvain.
"""
import numpy as np
import pandas as pd
from config import K, MIN_SHARED, SEEDS
from algorithms.louvain import louvain_signed, signed_modularity, louvain_from_scratch, modularity
from analysis.evaluation import compare
from analysis.dimensionality import _centre

LABELS = ["group", "national party", "country"]
COLS = {"group": "group", "national party": "party", "country": "country"}


def residuals(X, k=2):
    """Residual matrix after the first k SVD dimensions, and the 'voted' mask."""
    Xd = X.toarray()
    Xc, O, _ = _centre(Xd)
    _, _, Vt = np.linalg.svd(Xc, full_matrices=False)
    att = np.maximum(O.mean(1, keepdims=True), 1e-9)
    fit = (Xc @ Vt[:k].T) @ Vt[:k] / att            # same scaling as the map coordinates
    return np.where(O, Xc - fit, 0.0), O


def residual_similarity(R, O, min_shared=MIN_SHARED):
    """Correlation-type similarity of residuals over shared votes (cosine on the votes
    both MEPs cast). NaN for pairs with fewer than min_shared shared votes."""
    Of = O.astype(float)
    num = R @ R.T
    sq = (R ** 2) @ Of.T                 # sq[i, j] = sum of i's squared residuals on votes j cast
    den = np.sqrt(sq * sq.T)
    with np.errstate(invalid="ignore", divide="ignore"):
        sim = num / den
    sim[(Of @ Of.T) < min_shared] = np.nan
    np.fill_diagonal(sim, np.nan)
    return sim


def signed_knn(sim, k=K):
    """Each MEP keeps edges to its k most similar (positive) and k most dissimilar
    (negative) colleagues; both parts are made symmetric."""
    n = len(sim)
    Wp, Wn = np.zeros((n, n)), np.zeros((n, n))
    for i in range(n):
        s = sim[i]
        ok = np.flatnonzero(~np.isnan(s))
        order = ok[np.argsort(-s[ok], kind="stable")]
        pos = [j for j in order[:k] if s[j] > 0]
        neg = [j for j in order[::-1][:k] if s[j] < 0]
        Wp[i, pos] = s[pos]
        Wn[i, neg] = -s[neg]
    return np.maximum(Wp, Wp.T) - np.maximum(Wn, Wn.T)


def best_signed(W, seeds=SEEDS):
    runs = [louvain_signed(W, seed=s) for s in seeds]
    Q = [signed_modularity(W, r) for r in runs]
    return runs[int(np.argmax(Q))], max(Q)


def best_positive(W, seeds=SEEDS):
    Wp = np.clip(W, 0, None)
    runs = [louvain_from_scratch(Wp, seed=s) for s in seeds]
    Q = [modularity(Wp, r) for r in runs]
    return runs[int(np.argmax(Q))], max(Q)


def evaluate(lab, comm, method, n_perm=200):
    rows = []
    for name in LABELS:
        r = compare(lab[COLS[name]], comm, n_perm=n_perm)
        rows.append(dict(method=method, label=name, AMI=r["AMI"], NMI=r["NMI"],
                         NMI_chance=r["NMI_chance"], ARI=r["ARI"],
                         n_communities=int(comm.max() + 1)))
    return rows


def run_term(g, k_dims=2, k_nn=K, seeds=SEEDS):
    """Residual communities for one term (g from agreement_graph.build_term_graph)."""
    R, O = residuals(g["X"], k=k_dims)
    sim = residual_similarity(R, O)
    W = signed_knn(sim, k=k_nn)
    comm_s, Q_s = best_signed(W, seeds)
    comm_p, Q_p = best_positive(W, seeds)
    rows = evaluate(g["labels"], comm_s, "signed Louvain") + \
           evaluate(g["labels"], comm_p, "positive edges only")
    out = pd.DataFrame(rows).assign(k_dims=k_dims, Q_signed=Q_s, Q_positive=Q_p,
                                    share_negative_edges=(W < 0).sum() / (W != 0).sum())
    return out, comm_s, sim


def pairs_together(lab, comm, exclude=("NI",)):
    """Share of MEP pairs in the same community, by what the two MEPs share. Shows
    whether a 'country' signal means national delegations inside groups (same group,
    same party) or countries across groups (different group, same country)."""
    keep = ~lab.group.isin(exclude).to_numpy()
    lab, comm = lab[keep], np.asarray(comm)[keep]
    i, j = np.triu_indices(len(lab), 1)
    g, c, p = lab.group.to_numpy(), lab.country.to_numpy(), lab.party.to_numpy()
    same = comm[i] == comm[j]
    kinds = {"same group, same national party": (g[i] == g[j]) & (p[i] == p[j]),
             "same group, different country": (g[i] == g[j]) & (c[i] != c[j]),
             "different group, same country": (g[i] != g[j]) & (c[i] == c[j]),
             "different group, different country (baseline)": (g[i] != g[j]) & (c[i] != c[j])}
    return {k: same[m].mean() for k, m in kinds.items()}
