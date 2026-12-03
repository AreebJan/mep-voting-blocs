"""The SVD political map (outside technique) and what we measure on it: separation by
group / country / party, the horseshoe (arch) check, whether the far left and far right
vote together, and how one-dimensional voting is per half-year. The SVD itself is in
algorithms/svd.py."""
import numpy as np
import pandas as pd
from sklearn.cluster import KMeans
from sklearn.metrics import silhouette_score
from config import POSITIONS, EXTREMES, SVD_MAX_DIMS
from analysis.evaluation import ami
from algorithms.svd import ideal_points


def separation(coords, lab, n_perm=100, seed=0, exclude_ni=True):
    """Silhouette of the map by group, country and party, against shuffled labels.
    +1 = clearly separate clusters, 0 = overlapping, below 0 = mixed up."""
    mask = (lab.group != "NI").to_numpy() if exclude_ni else np.ones(len(lab), bool)
    rng = np.random.default_rng(seed)
    rows = []
    for col in ["group", "country", "party"]:
        y = lab[col].to_numpy()[mask]
        # silhouette needs at least 2 members per label
        vc = pd.Series(y).value_counts()
        keep = np.isin(y, vc[vc >= 2].index)
        x, y = coords[mask][keep], y[keep]
        obs = silhouette_score(x, y)
        null = [silhouette_score(x, rng.permutation(y)) for _ in range(n_perm)]
        rows.append(dict(label=col, silhouette=obs, chance_mean=np.mean(null),
                         chance_p95=np.percentile(null, 95), n_meps=len(y),
                         n_labels=len(np.unique(y))))
    return pd.DataFrame(rows)


def variance_by_dims(explained, targets=(0.5, 0.6, 0.7, 0.8, 0.9), max_dims=SVD_MAX_DIMS):
    """Share of variance per dimension and cumulative, and the dimensions each target needs."""
    cum = np.cumsum(explained)
    curve = pd.DataFrame(dict(dims=np.arange(1, max_dims + 1), share=explained[:max_dims],
                              cumulative=cum[:max_dims]))
    needed = {f"dims_for_{p:.0%}": int(np.searchsorted(cum, p) + 1) for p in targets}
    return curve, needed


def results_by_dims(coords, lab, dims, seeds=range(5)):
    """Group vs country when keeping the first d dimensions: silhouette of each label and
    the AMI of k-means (k = number of groups) with each label. NI excluded. `coords` must
    have at least max(dims) columns."""
    assert coords.shape[1] >= max(dims), "compute more SVD dimensions"
    mask = (lab.group != "NI").to_numpy()
    c, lab = coords[mask], lab[mask].reset_index(drop=True)
    k = lab.group.nunique()
    rows = []
    for d in dims:
        x = c[:, :d]
        km = [KMeans(k, n_init=10, random_state=s).fit_predict(x) for s in seeds]
        rows.append(dict(dims=d, **{f"silhouette_{col}": silhouette_score(x, lab[col]) for col in ["group", "country"]},
                         **{f"kmeans_AMI_{col}": np.mean([ami(lab[col], p) for p in km]) for col in ["group", "country"]}))
    return pd.DataFrame(rows)


def group_centres(coords, lab):
    df = pd.DataFrame(coords[:, :2], columns=["dim1", "dim2"]).assign(group=lab.group.to_numpy())
    return df.groupby("group").agg(dim1=("dim1", "mean"), dim2=("dim2", "mean"),
                                   n=("dim1", "size")).sort_values("dim1")


def arch_check(coords):
    """Checks if dimension 2 is just the horseshoe artefact of SVD: R^2 of dim 2 from a
    line and from a parabola in dim 1. A high quadratic R^2 means the bend isn't a real
    second dimension."""
    x, y = coords[:, 0], coords[:, 1]
    out = {}
    for degree, name in [(1, "R2_linear"), (2, "R2_quadratic")]:
        A = np.vstack([x ** k for k in range(degree + 1)]).T
        resid = y - A @ np.linalg.lstsq(A, y, rcond=None)[0]
        out[name] = 1 - resid.var() / y.var()
    return out


def extremes_co_opposition(d, term):
    """On votes where EPP, S&D and Renew agree, how often do The Left and the far right
    both vote against them, compared to if they were independent?"""
    from config import POSITIONS
    V, mv = d["votes"], d["member_votes"]
    v = V[(V.term == term) & V.contested]
    x = mv[mv.vote_id.isin(v.vote_id) & mv.position.isin(POSITIONS)]
    x = pd.DataFrame({"vote_id": x.vote_id.to_numpy(), "group": x.group_code.astype(str).to_numpy(),
                      "pos": np.where(x.position.to_numpy() == "FOR", 1, -1)})
    m = np.sign(x.groupby(["vote_id", "group"]).pos.sum().unstack(fill_value=0))
    far = "ID" if term == 9 else "PFE"
    centre = (m.EPP == m.SD) & (m.SD == m.RENEW) & (m.EPP != 0)
    c = m[centre]
    left_opp = (c.GUE_NGL == -c.EPP).mean()
    right_opp = (c[far] == -c.EPP).mean()
    both = ((c.GUE_NGL == -c.EPP) & (c[far] == -c.EPP)).mean()
    agree = ((m.GUE_NGL == m[far]) & (m.GUE_NGL != 0)).sum() / ((m.GUE_NGL != 0) & (m[far] != 0)).sum()
    return dict(term=term, far_right=far, centre_united_share=centre.mean(),
                left_opposes=left_opp, far_right_opposes=right_opp, both_oppose=both,
                both_if_independent=left_opp * right_opp,
                ratio_to_independent=both / (left_opp * right_opp),
                left_far_right_majority_agreement=agree)


def extremes_by_term(d, term, extremes=EXTREMES, drop_parties=()):
    """extremes_co_opposition with the centre and far right of each term. On
    votes where the centre groups agree, how often do The Left and the far right both
    vote against them, compared to if they were independent?
    drop_parties: national parties ("COUNTRY:label") left out of the far-right side,
    e.g. ITA:M5S, which sat in EFDD in 2014-19 but mostly votes with The Left."""
    centre, far = extremes[term]
    V, mv = d["votes"], d["member_votes"]
    v = V[(V.term == term) & V.contested]
    x = mv[mv.vote_id.isin(v.vote_id) & mv.position.isin(POSITIONS)]
    if len(drop_parties):
        x = x[~(x.group_code.astype(str).isin(far) & x.party.astype(str).isin(drop_parties))]
    x = pd.DataFrame({"vote_id": x.vote_id.to_numpy(), "group": x.group_code.astype(str).to_numpy(),
                      "pos": np.where(x.position.to_numpy() == "FOR", 1, -1)})
    net = x.groupby(["vote_id", "group"]).pos.sum().unstack(fill_value=0)
    m = np.sign(net)
    farm = np.sign(net[[g for g in far if g in net]].sum(axis=1))
    unity = (m[centre].nunique(axis=1) == 1) & (m[centre[0]] != 0)
    c, f = m[unity], farm[unity]
    left_opp = (c.GUE_NGL == -c[centre[0]]).mean()
    right_opp = (f == -c[centre[0]]).mean()
    both = ((c.GUE_NGL == -c[centre[0]]) & (f == -c[centre[0]])).mean()
    agree = ((m.GUE_NGL == farm) & (m.GUE_NGL != 0)).sum() / ((m.GUE_NGL != 0) & (farm != 0)).sum()
    return dict(term=term, centre="+".join(centre), far_right="+".join(far),
                centre_united_share=unity.mean(), left_opposes=left_opp,
                far_right_opposes=right_opp, both_oppose=both,
                both_if_independent=left_opp * right_opp,
                ratio_to_independent=both / (left_opp * right_opp),
                left_far_right_majority_agreement=agree)


def party_group_agreement(d, term, party, group):
    """How often the majority of one national party and the majority of a group vote the
    same way on contested votes (FOR/AGAINST only, ties and absences left out), and the
    party's share of its own group's FOR/AGAINST votes. Used to check M5S in EFDD."""
    V, mv = d["votes"], d["member_votes"]
    v = V[(V.term == term) & V.contested]
    x = mv[mv.vote_id.isin(v.vote_id) & mv.position.isin(POSITIONS)]
    x = x.assign(pos=np.where(x.position.to_numpy() == "FOR", 1, -1),
                 grp=x.group_code.astype(str).to_numpy(), pty=x.party.astype(str).to_numpy())
    p = np.sign(x[x.pty == party].groupby("vote_id").pos.sum())
    g = np.sign(x[x.grp == group].groupby("vote_id").pos.sum())
    both = pd.concat([p, g], axis=1, keys=["p", "g"]).dropna()
    both = both[(both.p != 0) & (both.g != 0)]
    home = x[x.pty == party].grp.value_counts().index[0]
    return dict(term=term, party=party, group=group, votes=len(both),
                majority_agreement=(both.p == both.g).mean(), party_home_group=home,
                party_share_of_home_group_votes=(x[x.grp == home].pty == party).mean())


def dimensionality_over_time(d, n_votes=500, min_votes=200, reps=5, seed=0):
    """Share of variance on the first SVD dimension per half-year. Each window uses the
    same number of random votes, so windows with more votes aren't favoured."""
    from config import POSITIONS
    from analysis.agreement_graph import vote_matrix
    V, mv = d["votes"], d["member_votes"]
    v = V[(V.term > 0) & V.contested][["vote_id", "timestamp", "term"]].copy()
    v["half"] = v.timestamp.dt.year.astype(str) + np.where(v.timestamp.dt.month <= 6, "-H1", "-H2")
    rng = np.random.default_rng(seed)
    rows = []
    for half, w in v.groupby("half"):
        ids = w.vote_id.to_numpy()
        row = dict(half=half, term=int(w.term.mode().iloc[0]), contested_votes=len(ids))
        if len(ids) >= n_votes:
            shares = []
            for _ in range(reps):
                pick = rng.choice(ids, n_votes, replace=False)
                x = mv[mv.vote_id.isin(pick) & mv.position.isin(POSITIONS)]
                n = x.groupby("member_id").size()
                x = x[x.member_id.isin(n[n >= min_votes].index)]
                X, _ = vote_matrix(x, np.sort(x.member_id.unique()))
                _, ex = ideal_points(X)
                shares.append(ex[:2])
            shares = np.array(shares)
            row.update(dim1_share=shares[:, 0].mean(), dim1_sd=shares[:, 0].std(),
                       dim2_share=shares[:, 1].mean())
        rows.append(row)
    return pd.DataFrame(rows)
