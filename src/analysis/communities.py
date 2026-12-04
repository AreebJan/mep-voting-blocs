"""Step 1 of the chain: voting blocs on the agreement graph (course topic: graph clustering).

Louvain is networkx's (louvain_communities): ours gave the same partitions, so writing it
again added nothing; our own algorithm work is the signed version (algorithms/
signed_louvain.py) and multistage PCY. Louvain depends on the order it visits nodes in, so
it is run with every seed in config.SEEDS and the partition with the highest modularity is
kept. Communities are compared with group, national party and country by AMI (0 = chance),
NMI (with its shuffled-label baseline) and ARI.
"""
import numpy as np
import pandas as pd
import networkx as nx
from sklearn.metrics import (normalized_mutual_info_score as nmi,
                             adjusted_mutual_info_score as ami,
                             adjusted_rand_score as ari)
from config import SEEDS, GAMMA, N_PERMUTATIONS
from analysis.agreement_graph import knn_graph

LABELS = ["group", "country", "party"]


# --- Louvain (networkx) ----------------------------------------------------------------------
def _labels(G, comms):
    lab = np.empty(G.number_of_nodes(), dtype=int)
    for c, members in enumerate(sorted(comms, key=min)):
        lab[list(members)] = c
    return lab


def modularity(W, labels, gamma=1.0):
    """networkx modularity of a partition given as one label per node."""
    G = W if isinstance(W, nx.Graph) else nx.from_numpy_array(W)
    labels = np.asarray(labels)
    return nx.community.modularity(G, [set(np.flatnonzero(labels == c)) for c in np.unique(labels)],
                                   weight="weight", resolution=gamma)


def best_of_seeds(W, seeds=SEEDS, gamma=GAMMA):
    """networkx Louvain with every seed; returns the highest-modularity partition, all runs
    and their modularities."""
    G = nx.from_numpy_array(W)
    runs = [_labels(G, nx.community.louvain_communities(G, weight="weight", resolution=gamma, seed=s))
            for s in seeds]
    Q = [modularity(G, r, gamma) for r in runs]
    return runs[int(np.argmax(Q))], runs, Q


# --- Comparing partitions with labels ---------------------------------------------------------
def compare(truth, pred, n_perm=N_PERMUTATIONS, seed=0):
    """NMI/AMI/ARI of pred vs truth, plus NMI and ARI when pred is shuffled."""
    truth, pred = np.asarray(truth), np.asarray(pred)
    rng = np.random.default_rng(seed)
    null_nmi, null_ari = [], []
    for _ in range(n_perm):
        p = rng.permutation(pred)
        null_nmi.append(nmi(truth, p))
        null_ari.append(ari(truth, p))
    return dict(NMI=nmi(truth, pred), AMI=ami(truth, pred), ARI=ari(truth, pred),
                NMI_chance=np.mean(null_nmi), NMI_chance_p95=np.percentile(null_nmi, 95),
                ARI_chance=np.mean(null_ari))


def main_table(g, comm, runs=None, n_perm=N_PERMUTATIONS):
    """One row per label: NMI/AMI/ARI with chance baselines, the modularity of the label
    partition itself, and the spread of AMI over seeds."""
    W, lab = g["W"], g["labels"]
    G = nx.from_numpy_array(W)
    rows = []
    for col in LABELS:
        r = compare(lab[col], comm, n_perm=n_perm)
        r.update(label=col, n_labels=lab[col].nunique(),
                 Q_of_label_partition=modularity(G, pd.factorize(lab[col])[0]))
        if runs is not None:
            vals = [ami(lab[col], x) for x in runs]
            r.update(AMI_min_over_seeds=min(vals), AMI_max_over_seeds=max(vals))
        rows.append(r)
    out = pd.DataFrame(rows)
    out["Q_louvain"] = modularity(G, comm)
    out["n_communities"] = int(comm.max() + 1)
    return out


def splits_follow_nationality(lab, comm, min_group=20, exclude=("NI",)):
    """Inside each group, how often two MEPs of the same national party share a community,
    against two MEPs of different national parties of that group (pooled over groups)."""
    df = lab.assign(c=comm)
    tot = np.zeros(4)
    for grp, d in df.groupby("group"):
        if grp in exclude or len(d) < min_group:
            continue
        i, j = np.triu_indices(len(d), 1)
        same_c = d.c.to_numpy()[i] == d.c.to_numpy()[j]
        same_p = d.party.to_numpy()[i] == d.party.to_numpy()[j]
        tot += [same_c[same_p].sum(), same_p.sum(), same_c[~same_p].sum(), (~same_p).sum()]
    return dict(together_same_party=tot[0] / tot[1], together_different_party=tot[2] / tot[3])


def resolution_sweep(g, gammas, seeds=SEEDS[:5]):
    """Communities and AMI with each label as the resolution grows."""
    lab, rows = g["labels"], []
    for gamma in gammas:
        comm, _, _ = best_of_seeds(g["W"], seeds=seeds, gamma=gamma)
        rows.append(dict(gamma=gamma, n_communities=int(comm.max() + 1),
                         **{f"AMI_{c}": ami(lab[c], comm) for c in LABELS}))
    return pd.DataFrame(rows)


def robustness(g, ks=(10, 15, 25), seeds=SEEDS[:5]):
    """Same analysis with other numbers of neighbours, and with the non-attached MEPs (NI)
    removed before the kNN graph is built."""
    rows = []
    lab = g["labels"].reset_index(drop=True)
    for name, mask in [("all MEPs", np.ones(len(lab), bool)),
                       ("NI removed before clustering", (lab.group != "NI").to_numpy())]:
        agree, l = g["agree"][mask][:, mask], lab[mask].reset_index(drop=True)
        for k in ks:
            comm, _, _ = best_of_seeds(knn_graph(agree, k=k), seeds=seeds)
            rows.append(dict(k=k, subset=name, n_meps=int(mask.sum()),
                             n_communities=int(comm.max() + 1),
                             **{f"AMI_{c}": ami(l[c], comm) for c in LABELS}))
    return pd.DataFrame(rows)
