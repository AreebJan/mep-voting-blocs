"""Step 3 of the chain: what organises voting once the main SVD dimensions are removed.

The 2D SVD map separates groups and not countries, but parallel analysis shows that many
more dimensions carry real signal (analysis/dimensionality.py), so the map leaves real
structure out. Here we cluster exactly that structure:

1. Residuals: each MEP's votes minus what their position on the first k SVD dimensions
   predicts. Only votes the MEP cast count; absences stay missing.
2. Similarity: the correlation of two MEPs' residuals over the votes both cast (at least
   MIN_SHARED). It is negative when two MEPs disagree more than their map positions predict.
3. kNN graph: each MEP keeps its K most similar (positive) and K most dissimilar (negative)
   colleagues.
4. Louvain (networkx) on the positive edges. Our signed Louvain also uses the negative
   edges, but on unseen votes it fits worse (analysis/modifications.py), so the chain uses
   the positive edges only.
5. AMI of the residual communities with group, national party and country, as in step 1.
"""
import numpy as np
import pandas as pd
from config import K, MIN_SHARED, SEEDS
from analysis.communities import best_of_seeds, compare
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


def residual_communities(X, k_dims=2, k_nn=K, seeds=SEEDS):
    """Residual similarity, the signed kNN graph and Louvain on its positive edges."""
    R, O = residuals(X, k=k_dims)
    sim = residual_similarity(R, O)
    W = signed_knn(sim, k=k_nn)
    comm, _, _ = best_of_seeds(np.clip(W, 0, None), seeds=seeds)
    return comm, W, sim


def run_term(g, k_dims=2, k_nn=K, seeds=SEEDS, n_perm=200):
    """Residual communities of one term and their AMI with each label."""
    comm, W, sim = residual_communities(g["X"], k_dims, k_nn, seeds)
    rows = []
    for name in LABELS:
        r = compare(g["labels"][COLS[name]], comm, n_perm=n_perm)
        rows.append(dict(label=name, AMI=r["AMI"], NMI=r["NMI"], NMI_chance=r["NMI_chance"],
                         ARI=r["ARI"], n_communities=int(comm.max() + 1), k_dims=k_dims,
                         share_negative_edges=(W < 0).sum() / (W != 0).sum()))
    return pd.DataFrame(rows), comm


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


def _contrast(sim, comm):
    """Mean similarity of pairs in the same community minus pairs in different ones."""
    i, j = np.triu_indices(len(comm), 1)
    s = sim[i, j]
    ok = ~np.isnan(s)
    same = (comm[i] == comm[j])[ok]
    s = s[ok]
    return s[same].mean() - s[~same].mean()
