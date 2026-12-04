"""Chain step 2: what we measure on the SVD map (outside technique; the SVD itself is in
algorithms/svd.py): separation by group / country / party against shuffled labels, the
horseshoe (arch) check, and whether the far left and far right vote together (with and
without M5S). How many dimensions the map needs is in analysis/dimensionality.py."""
import numpy as np
import pandas as pd
from sklearn.metrics import silhouette_score
from config import POSITIONS, EXTREMES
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
