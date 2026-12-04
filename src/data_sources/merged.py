"""Merged roll-call dataset 2004-2026: VoteWatch Europe (EP6-EP8, 2004-2019) stacked with
HowTheyVote (Jul 2019 - now), with every MEP's political group and national party taken
from the European Parliament's dated membership records for the day of each vote.

Run from the repo root, after the download, build and group-history steps:
    python src/prepare_data.py merged verify     (~5 min, ~6 GB RAM)
Load:   from data_sources.merged import load_terms; d = load_terms()
        (load_merged() gives the raw merged tables with legislative terms)

Outputs (data/processed/)
- merged_votes.parquet          one row per roll-call vote
    vote_id          HowTheyVote id, or term * 1,000,000 + VoteWatch vote number
    source           "votewatch" | "howtheyvote";   source_vote_id: id in that source
    term             6-10 (EP_TERM_STARTS: term 9 starts July 2019, before Brexit)
    timestamp, title, is_main, policy_area (VoteWatch only), procedure_type (COD, INI, ...;
    sparse in EP6), count_for/against/abstention
    (official counts; counts_source = "rebuilt" where VoteWatch's are missing or
    impossible), passed, top_share, contested (top_share <= LOPSIDED)
- merged_member_votes.parquet   one row per MEP per vote they were an MEP for (VoteWatch
  "absent" rows outside the MEP's EP seat are dropped: VoteWatch fills them in for
  periods before a substitute took the seat)
    vote_id, member_id (EP ID, the same in both sources), position (FOR, AGAINST,
    ABSTENTION, DID_NOT_VOTE), country_code (ISO-3), group_code, national_party_id (EP
    organisation id), party ("COUNTRY:short label"), group_source / party_source
    ("ep_api" = dated EP record, "votewatch" = VoteWatch's single end-of-term label used
    as a fallback, "howtheyvote" = HowTheyVote's own per-vote value)
- vw9_votes.parquet, vw9_member_votes.parquet   VoteWatch EP9 (2019-2022), built the same
  way but NOT in the merged data: it duplicates HowTheyVote and only serves verification
"""
import pandas as pd
import config
from paths import RAW, PROC
from config import (VW_TERMS, MERGED_VW_TERMS, HTV_START, EP_TERM_STARTS, LOPSIDED,
                    GROUP_ALIASES, EP_GROUP_CODES)
from data_sources.ep_api import load_history, HISTORY
from data_sources.votewatch import build_vw_term

OUT = {"votes": PROC / "merged_votes.parquet", "member_votes": PROC / "merged_member_votes.parquet"}


# --- HowTheyVote ---------------------------------------------------------------------
def build_htv():
    """HowTheyVote's per-vote group and national party are kept as they are: they come
    from the same EP records (verify_merged.py checks this)."""
    v = pd.read_parquet(PROC / "votes.parquet")
    v = v[v.timestamp >= HTV_START]
    titles = pd.read_csv(RAW / "votes.csv.gz", usecols=["id", "display_title"]) \
               .set_index("id").display_title
    votes = pd.DataFrame({
        "vote_id": v.vote_id.astype("int32"), "source": "howtheyvote",
        "source_vote_id": v.vote_id.astype("int32"), "timestamp": v.timestamp,
        "title": v.vote_id.map(titles).astype("string"), "is_main": v.is_main.astype(bool),
        "procedure_type": v.procedure_type.astype("string"),
        "policy_area": pd.Series(pd.NA, index=v.index, dtype="string"),
        "count_for": v.count_for, "count_against": v.count_against,
        "count_abstention": v.count_abstention, "counts_source": "official",
        "passed": v.passed.astype(bool),
    })
    mv = pd.read_parquet(PROC / "member_votes.parquet")
    mv = mv[mv.vote_id.isin(votes.vote_id)]
    mv = pd.DataFrame({
        "vote_id": mv.vote_id.to_numpy(), "member_id": mv.member_id.to_numpy(),
        "position": mv.position.astype(str).to_numpy(),
        "country_code": mv.country_code.astype(str).to_numpy(),
        "group_code": mv.group_code.astype(str).replace(GROUP_ALIASES).to_numpy(),
        "national_party_id": mv.national_party_id.to_numpy(),
        "party": mv.party.astype(str).to_numpy(),
        "group_source": "howtheyvote", "party_source": "howtheyvote",
    })
    return votes, mv


def finish_votes(votes):
    starts = pd.Series({t: pd.Timestamp(d) for t, d in EP_TERM_STARTS.items()}).sort_values()
    votes["term"] = pd.cut(votes.timestamp, list(starts) + [pd.Timestamp("2100-01-01")],
                           labels=list(starts.index), right=False).astype("int8")
    cast = votes.count_for + votes.count_against
    votes["top_share"] = votes[["count_for", "count_against"]].max(axis=1) / cast.where(cast > 0)
    votes["contested"] = votes.top_share <= LOPSIDED
    for c in ["count_for", "count_against", "count_abstention"]:
        votes[c] = votes[c].astype("Int32")
    votes["source"] = votes.source.astype("category")
    votes["counts_source"] = votes.counts_source.astype("category")
    return votes.sort_values(["timestamp", "vote_id"]).reset_index(drop=True)


def compact(mv):
    for c in ["position", "country_code", "group_code", "party", "group_source", "party_source",
              "vw_group_code"]:
        mv[c] = mv[c].astype("category")
    mv["national_party_id"] = mv.national_party_id.astype("Int32")
    return mv


def build():
    history = load_history()
    countries = pd.read_csv(RAW / "countries.csv.gz").set_index("label")["code"]
    vw = {t: build_vw_term(t, history, countries) for t in VW_TERMS}

    # VoteWatch EP9: verification only
    v9, mv9 = vw.pop(9)
    finish_votes(v9).to_parquet(PROC / "vw9_votes.parquet", index=False)
    compact(mv9).to_parquet(PROC / "vw9_member_votes.parquet", index=False)

    htv_votes, htv_mv = build_htv()
    votes = finish_votes(pd.concat([vw[t][0] for t in MERGED_VW_TERMS] + [htv_votes],
                                   ignore_index=True))
    mv = pd.concat([vw[t][1] for t in MERGED_VW_TERMS] + [htv_mv], ignore_index=True)
    mv = compact(mv)
    votes.to_parquet(OUT["votes"], index=False)
    mv.to_parquet(OUT["member_votes"], index=False)
    print(f"merged: {len(votes):,} votes {votes.timestamp.min().date()} - "
          f"{votes.timestamp.max().date()} ({votes.term.value_counts().sort_index().to_dict()}), "
          f"{len(mv):,} MEP-votes, {mv.member_id.nunique():,} MEPs")


def load_merged(columns=None):
    """{"votes": ..., "member_votes": ...}; builds the files first if they are missing.
    vw_group_code (VoteWatch's static label) is only kept for verification; drop it
    with columns=[...] if memory is tight."""
    if not all(f.exists() for f in OUT.values()):
        build()
    return {"votes": pd.read_parquet(OUT["votes"]),
            "member_votes": pd.read_parquet(OUT["member_votes"], columns=columns)}


# --- Analysis periods ------------------------------------------------------------------
def load_terms(columns=("vote_id", "member_id", "position", "country_code",
                                "group_code", "party")):
    """Merged data with `term` set to the analysis periods: config.TERMS for 9 and 10,
    the legislatures for 6-8, 0 for votes outside them (Jul 2019 - Jan 2020)."""
    d = load_merged(columns=list(columns))
    v = d["votes"]
    term = v.term.where(v.term < 9, 0).astype("int8")
    for t, (lo, hi) in config.TERMS.items():
        term[(v.timestamp >= lo) & (v.timestamp < hi)] = t
    d["votes"] = v.assign(term=term)
    return d


# Membership windows of HowTheyVote's terms 9-10 (as in analysis/switcher_auc.py)
HTV_MEMBERSHIP_TERMS = {9: ("2019-07-02", "2024-07-16"), 10: ("2024-07-16", "2030-01-01")}


def term_windows():
    starts = list(EP_TERM_STARTS.items())
    w = {t: (s, starts[i + 1][1]) for i, (t, s) in enumerate(starts[:-1])}
    w.update(HTV_MEMBERSHIP_TERMS)
    return w


def group_memberships():
    """Dated group memberships in HowTheyVote's format: EP records for terms 6-8 (clipped
    to each term), HowTheyVote's own table for terms 9-10."""
    h = pd.read_csv(HISTORY, parse_dates=["start_date", "end_date"])
    h = h[h.kind == "EU_POLITICAL_GROUP"]
    parts = []
    for t, (lo, hi) in term_windows().items():
        if t >= 9:
            continue
        g = h[(h.start_date < hi) & (h.end_date.isna() | (h.end_date >= lo))].copy()
        unknown = set(g.org_label) - set(EP_GROUP_CODES)
        assert not unknown, f"add to config.EP_GROUP_CODES: {unknown}"
        parts.append(g.assign(group_code=g.org_label.map(EP_GROUP_CODES), term=t))
    htv = pd.read_csv(RAW / "group_memberships.csv.gz", parse_dates=["start_date", "end_date"])
    htv["group_code"] = htv.group_code.replace(GROUP_ALIASES)
    cols = ["member_id", "group_code", "term", "start_date", "end_date"]
    return pd.concat([p[cols] for p in parts] + [htv[cols]], ignore_index=True)


# --- Policy areas and overview ---------------------------------------------------------
def add_topics(d):
    """vote_topics for analysis.factions (policy area of each vote): OEIL subjects (HowTheyVote) and VoteWatch's
    policy areas, with `topic` as text so both fit in one column."""
    htv = pd.read_parquet(PROC / "vote_topics.parquet")
    htv = htv.assign(topic=htv.topic.astype(str), source="OEIL subject")
    v = d["votes"]
    vw = v[v.vote_id >= config.VW_VOTE_ID_OFFSET].dropna(subset=["policy_area"])
    vw = pd.DataFrame({"vote_id": vw.vote_id, "topic": "VW:" + vw.policy_area,
                       "label": vw.policy_area, "source": "VoteWatch policy area"})
    d["vote_topics"] = pd.concat([htv[["vote_id", "topic", "label", "source"]], vw],
                                 ignore_index=True)
    return d


def topics_for(d, term):
    """d with only the policy categories of the term's source (VoteWatch areas for
    terms 6-8, OEIL subjects for 9-10)."""
    src = "VoteWatch policy area" if term <= 8 else "OEIL subject"
    vt = d["vote_topics"]
    return dict(d, vote_topics=vt[vt.source == src])


def overview(d):
    v, mv = d["votes"], d["member_votes"]
    t = v[v.term > 0]
    o = t.groupby("term").agg(votes=("vote_id", "size"), contested=("contested", "sum"),
                              first=("timestamp", "min"), last=("timestamp", "max"),
                              source=("source", lambda s: "/".join(sorted(set(map(str, s))))))
    x = mv[mv.vote_id.isin(t.vote_id)]
    x = x.assign(term=x.vote_id.map(t.set_index("vote_id").term))
    o["meps"] = x.groupby("term").member_id.nunique()
    o["mep_votes"] = x.groupby("term").size()
    o["share_for_against"] = x.position.isin(config.POSITIONS).groupby(x.term).mean()
    return o.reset_index()
