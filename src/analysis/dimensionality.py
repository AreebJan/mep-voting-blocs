"""How many SVD dimensions does the vote matrix need? Used to justify the 2D map.

A fixed rule such as "keep 80% of the variance" assumes most variance is signal. Vote
data is +1/-1 with gaps, and much of its variance is vote-specific noise, so we test
directly instead:

1. Parallel analysis: shuffle each vote's FOR/AGAINST values among the MEPs who voted on
   it. This keeps every vote's margin and every MEP's attendance but destroys any shared
   structure between MEPs. A real dimension carries signal only if its singular value is
   above what shuffled data gives (95th percentile over the shuffles).
2. Held-out prediction: hide 10% of the observed votes, fit the SVD on the rest and
   predict each hidden vote from a rank-k reconstruction, for k = 0, 1, 2, ... k = 0 is
   "everyone votes with the majority of that vote". The baseline to beat is "every MEP
   votes with their own group's majority". If accuracy stops rising after k dimensions,
   more dimensions do not describe voting better.
3. The cumulative variance curve, to show how many dimensions an 80% rule would need.
"""
import numpy as np
import pandas as pd


def _centre(Xd):
    """Same centring as algorithms.svd.ideal_points: each vote minus the mean of the
    MEPs who voted on it; missing entries stay 0."""
    O = Xd != 0
    col_mean = Xd.sum(0) / np.maximum(O.sum(0), 1)
    return np.where(O, Xd - col_mean, 0.0), O, col_mean


def _shuffle_within_votes(Xd, O, rng):
    """Permute the observed values of every column among the rows that voted on it."""
    n, m = Xd.shape
    counts = O.sum(0)
    rows = np.arange(n)[:, None]
    # observed rows of each column, in random order (source) and in row order (target)
    source = np.argsort(np.where(O, rng.random((n, m)), np.inf), axis=0)
    target = np.argsort(np.where(O, rows, n), axis=0)
    take = rows < counts[None, :]
    cols = np.broadcast_to(np.arange(m), (n, m))
    out = np.zeros_like(Xd)
    out[target[take], cols[take]] = np.take_along_axis(Xd, source, axis=0)[take]
    return out


def parallel_analysis(X, n_perm=20, max_dims=30, seed=0):
    """Singular values of the real centred matrix vs shuffled copies.
    One row per dimension; `signal` is True while the real value beats the shuffles."""
    Xd = X.toarray()
    Xc, O, _ = _centre(Xd)
    s_real = np.linalg.svd(Xc, compute_uv=False)
    share = s_real ** 2 / (s_real ** 2).sum()
    rng = np.random.default_rng(seed)
    perm = []
    for _ in range(n_perm):
        Xp, _, _ = _centre(_shuffle_within_votes(Xd, O, rng))
        perm.append(np.linalg.svd(Xp, compute_uv=False)[:max_dims])
    perm = np.array(perm)
    d = np.arange(1, max_dims + 1)
    df = pd.DataFrame(dict(dim=d, singular_value=s_real[:max_dims],
                           variance_share=share[:max_dims],
                           cumulative_share=np.cumsum(share)[:max_dims],
                           shuffled_mean=perm.mean(0), shuffled_p95=np.percentile(perm, 95, axis=0)))
    df["ratio_to_shuffled"] = df.singular_value / df.shuffled_mean
    beats = df.singular_value > df.shuffled_p95
    df["signal"] = beats & beats.cumprod().astype(bool)        # leading run of dimensions only
    df.attrs["dims_for_80pct"] = int(np.searchsorted(np.cumsum(share), 0.80) + 1)
    df.attrs["n_dims_total"] = len(s_real)
    return df


def heldout_accuracy(X, groups, max_k=20, frac=0.10, seed=0):
    """Share of hidden FOR/AGAINST votes predicted correctly by a rank-k SVD, for
    k = 0..max_k, with two baselines: the vote's majority (k = 0) and the MEP's group
    majority on that vote (computed from the votes that were not hidden)."""
    Xd = X.toarray()
    rng = np.random.default_rng(seed)
    obs_i, obs_j = np.nonzero(Xd)
    hide = rng.random(len(obs_i)) < frac
    hi, hj = obs_i[hide], obs_j[hide]
    truth = Xd[hi, hj]
    train = Xd.copy()
    train[hi, hj] = 0
    Xc, O, col_mean = _centre(train)
    att = np.maximum(O.mean(1), 1e-9)
    U, S, Vt = np.linalg.svd(Xc, full_matrices=False)

    # prediction for every k at once: column mean + cumulative rank-1 terms
    contrib = (U[hi, :max_k] * S[:max_k]) * Vt[:max_k, hj].T / att[hi, None]
    pred = col_mean[hj][:, None] + np.concatenate([np.zeros((len(hi), 1)),
                                                   np.cumsum(contrib, axis=1)], axis=1)
    acc = (np.sign(pred) == truth[:, None]).mean(0)

    # group-majority baseline (ties fall back to the vote's majority)
    g = pd.factorize(np.asarray(groups))[0]
    G = np.zeros((len(g), g.max() + 1)); G[np.arange(len(g)), g] = 1
    gsum = G.T @ train                                       # groups x votes, net FOR
    gp = np.sign(gsum[g[hi], hj])
    gp = np.where(gp == 0, np.sign(col_mean[hj]), gp)
    group_acc = (gp == truth).mean()

    df = pd.DataFrame(dict(k=np.arange(max_k + 1), accuracy=acc))
    gain = df.accuracy - acc[0]
    df["share_of_gain_at_max_k"] = gain / gain.iloc[-1]
    df.attrs.update(group_majority_accuracy=group_acc, n_hidden=int(len(hi)))
    return df


def separation_by_dims(X, labels, dims=(2, 5, 10, 30), n_perm=20, seed=0, exclude_ni=True):
    """Silhouette by group and by country when MEPs are placed with k SVD dimensions
    instead of 2, against shuffled labels. Checks that the 2D map's conclusion
    (groups separate, countries do not) does not depend on using only 2 dimensions."""
    from sklearn.metrics import silhouette_score
    Xd = X.toarray()
    Xc, O, _ = _centre(Xd)
    _, _, Vt = np.linalg.svd(Xc, full_matrices=False)
    coords_all = (Xc @ Vt[:max(dims)].T) / np.maximum(O.mean(1, keepdims=True), 1e-9)
    mask = (labels.group != "NI").to_numpy() if exclude_ni else np.ones(len(labels), bool)
    rng = np.random.default_rng(seed)
    rows = []
    for k in dims:
        x = coords_all[mask, :k]
        for col in ["group", "country"]:
            y = labels[col].to_numpy()[mask]
            null = [silhouette_score(x, rng.permutation(y)) for _ in range(n_perm)]
            rows.append(dict(dims=k, label=col, silhouette=silhouette_score(x, y),
                             chance_mean=np.mean(null), chance_p95=np.percentile(null, 95)))
    return pd.DataFrame(rows)


def summary(pa, ho, n_dims_80):
    """One row per term from parallel_analysis and heldout_accuracy results."""
    gm = ho.attrs["group_majority_accuracy"]
    acc = ho.set_index("k").accuracy
    return dict(signal_dims=int(pa.signal.sum()), dims_for_80pct_variance=n_dims_80,
                variance_dim1=pa.variance_share.iloc[0], variance_dim2=pa.variance_share.iloc[1],
                variance_dim3=pa.variance_share.iloc[2],
                over_shuffled_dim1=pa.ratio_to_shuffled.iloc[0],
                over_shuffled_dim2=pa.ratio_to_shuffled.iloc[1],
                over_shuffled_dim3=pa.ratio_to_shuffled.iloc[2],
                accuracy_k0=acc[0], accuracy_k1=acc[1], accuracy_k2=acc[2], accuracy_k3=acc[3],
                accuracy_k10=acc[10], accuracy_k20=acc[20], accuracy_group_label=gm,
                k_to_beat_group_label=int(acc[acc > gm].index.min()),
                share_of_k20_gain_at_k2=ho.share_of_gain_at_max_k.iloc[2])
