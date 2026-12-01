"""Checks that the five-term (2004-2026) runs reproduce the notebook's own term 9 and 10
results: same data and same code, so the overlapping rows must be identical. Each
function compares in-memory results with the tables the notebook saved earlier in
results/tables/ and returns one row per table (identical = True/False)."""
import numpy as np
import pandas as pd
from paths import ROOT
from config import N_BOOTSTRAP
from analysis.switcher_auc import _summarise

TABLES = ROOT / "results" / "tables"


def rq1(main):
    """Terms 9-10 must equal the notebook's saved RQ1 results (same data, same code)."""
    rows = []
    for name, terms in [("rq1_main", (9, 10))]:
        f = TABLES / f"{name}.csv"
        if not f.exists():
            continue
        old = pd.read_csv(f)
        for t in terms:
            for lab in ["group", "country", "party"]:
                o = old[(old.term == t) & (old.label == lab)]
                n = main[(main.term == t) & (main.label == lab)]
                if len(o) and len(n):
                    rows.append(dict(term=t, label=lab, saved_in=name, AMI_saved=o.AMI.iloc[0],
                                     AMI_now=n.AMI.iloc[0],
                                     diff=n.AMI.iloc[0] - o.AMI.iloc[0]))
    r = pd.DataFrame(rows)
    print("\nreproduction of saved results (AMI):")
    print(r.round(4).to_string(index=False))
    return r


def rq2(win_summary, coalitions, pivot, power):
    """Terms 9-10 rows vs the notebook's saved rq2 tables."""
    rows = []

    def cmp(name, new, old, cols):
        a, b = new.reset_index(drop=True), old.reset_index(drop=True)
        same = len(a) == len(b) and all(np.allclose(a[c].to_numpy(float), b[c].to_numpy(float),
                                                    equal_nan=True) for c in cols)
        rows.append(dict(table=name, rows=len(b), identical=same))

    f = lambda n: pd.read_csv(TABLES / f"{n}.csv")
    cmp("winning coalitions summary", win_summary[win_summary.term.isin([9, 10])],
        f("rq2_winning_coalitions_summary"), ["coalitions", "cross_border", "cross_group"])
    old = f("rq2_epp_pivot")
    new = pivot[pivot.term.isin([9, 10])].merge(old[["subset", "term"]], on=["subset", "term"])
    cmp("EPP pivot", new.sort_values(["subset", "term"]), old.sort_values(["subset", "term"]),
        ["votes", "epp_with_right", "right_wins_when_epp_joins"])
    old = f("rq2_voting_power").set_index("group")
    new = power.set_index("group").reindex(old.index)
    cmp("voting power", new, old, ["pivotal_share_term9", "pivotal_share_term10"])
    old = f("rq2_group_coalitions")
    new = coalitions.set_index("itemset").reindex(old.itemset).reset_index()
    cmp("group coalitions (support in terms 9, 10)", new, old,
        ["support_term9", "support_term10"])
    r = pd.DataFrame(rows)
    print("\nreproduction of the notebook's saved RQ2 tables (terms 9-10):")
    print(r.to_string(index=False))
    return r


def rq3(per_event):
    """Terms 9-10 vs the notebook's saved rq3 tables."""
    old_ev = pd.read_csv(TABLES / "rq3_events.csv")
    new_ev = per_event[per_event.term.isin([9, 10])]
    k = ["member_id", "term", "origin", "destination", "status"]
    m = old_ev.merge(new_ev, on=k, suffixes=("_old", "_new"))
    same_rows = len(m) == len(old_ev) == len(new_ev)
    same_auc = all(np.allclose(m[f"{c}_old"], m[f"{c}_new"], equal_nan=True)
                   for c in ["leave_auc", "join_auc"])
    old = pd.read_csv(TABLES / "rq3_summary.csv").set_index("test")
    new = pd.DataFrame([_summarise(new_ev, c, N_BOOTSTRAP, 0)
                        for c in ["leave_auc", "join_auc"]]).set_index("test")
    same_sum = np.allclose(old[["AUC", "CI_low", "CI_high"]], new[["AUC", "CI_low", "CI_high"]])
    r = pd.DataFrame([dict(check="same events (terms 9-10)", rows=len(old_ev), identical=same_rows),
                      dict(check="same per-event AUCs", rows=len(m), identical=same_auc),
                      dict(check="same pooled AUC and bootstrap CI", rows=2, identical=same_sum)])
    print("\nreproduction of the notebook's saved RQ3 tables (terms 9-10):")
    print(r.to_string(index=False))
    return r


def rest(val, policy, centres, ext, buckets):
    """Terms 9-10 against the notebook's saved tables."""
    f = lambda n: pd.read_csv(TABLES / f"{n}.csv")
    rows = []

    def cmp(name, new, old, key, cols):
        m = old.merge(new, on=key, suffixes=("_old", "_new"))
        ok = len(m) == len(old) and all(np.allclose(m[f"{c}_old"].astype(float),
                                                    m[f"{c}_new"].astype(float), equal_nan=True)
                                        for c in cols)
        rows.append(dict(table=name, rows=len(old), matched=len(m), identical=ok))

    cmp("Louvain validation", val, f("louvain_validation"), ["term"],
        ["Q_ours", "Q_networkx", "NMI_ours_vs_networkx"])
    old = f("rq1_policy_areas")
    cmp("policy areas", policy[policy.term.isin([9, 10])].assign(label=lambda x: x.label),
        old, ["term", "label"], ["n_votes", "AMI_group", "AMI_country"])
    cmp("SVD group centres", centres, f("svd_group_centres"), ["term", "group"], ["dim1", "dim2"])
    cmp("extremes", ext, f("svd_extremes_co_opposition"), ["term"],
        ["left_opposes", "far_right_opposes", "ratio_to_independent"])
    old = f("rq2_pcy_bucket_sweep")
    old = old[old.baskets.str.startswith("rebels")].assign(term=9)
    cmp("PCY bucket sweep (rebels, term 9)", buckets, old, ["term", "n_buckets"],
        ["pcy_pair_candidates", "frequent_bucket_share"])
    r = pd.DataFrame(rows)
    print("\nreproduction of the notebook's saved tables (terms 9-10):")
    print(r.to_string(index=False))
    return r
