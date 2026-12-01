"""VoteWatch Europe export (EUI, terms 6-8, 2004-2019; its EP9 file is only used for
verification) read into HowTheyVote's schema, with every MEP's group and national party
taken from the European Parliament's dated records for the day of each vote.

VoteWatch gives each MEP ONE group and ONE party (the ones at export time) with no dates,
so a group switcher's earlier votes would be credited to the wrong group (e.g. all Fidesz
MEPs show as NI for the whole of EP9, though they sat in EPP until March 2021). The EP
record (data_sources/ep_api.py) fixes that; VoteWatch's own label is only a fallback.
Built by data_sources/merged.py (python src/prepare_data.py merged).
"""
import datetime as dt
import numpy as np
import pandas as pd
import openpyxl
from paths import RAW
from config import VOTEWATCH_DIR, VW_TERMS, VW_VOTE_ID_OFFSET, VW_POSITIONS, EP_GROUP_CODES, \
    VW_COUNTRY_ALIASES
from data_sources.ep_api import EP7_IDS, on_date

VW = RAW / VOTEWATCH_DIR

# VoteWatch's long group names -> codes. Only a fallback for MEP-votes that the EP
# record does not cover, and for the comparison in verify_merged.py.
VW_EPG_CODES = {
    "Group of the European People's Party (Christian Democrats) and European Democrats": "EPP",
    "Group of the European People's Party (Christian Democrats)": "EPP",
    "Socialist Group in the European Parliament": "SD",
    "Group of the Progressive Alliance of Socialists and Democrats in the European Parliament": "SD",
    "Group of the Alliance of Liberals and Democrats for Europe": "ALDE",
    "Renew Europe Group": "RENEW",
    "Union for Europe of the Nations Group": "UEN",
    "Confederal Group of the European United Left - Nordic Green Left": "GUE_NGL",
    "The Left group in the European Parliament - GUE/NGL": "GUE_NGL",
    "Group of the Greens/European Free Alliance": "GREEN_EFA",
    "Non-attached Members": "NI",
    "Independence/Democracy Group": "IND_DEM",
    "Identity, Tradition and Sovereignty Group": "ITS",
    "European Conservatives and Reformists Group": "ECR",
    "Europe of freedom and democracy Group": "EFD",
    "Europe of Freedom and Direct Democracy Group": "EFDD",
    "Europe of Nations and Freedom Group": "ENF",
    "Identity and Democracy Group": "ID",
}


# --- VoteWatch -----------------------------------------------------------------------
def read_rcv(term):
    """MEP columns and the MEP x vote matrix of VoteWatch codes (int8, 0 = not an MEP)."""
    ws = openpyxl.load_workbook(VW / VW_TERMS[term]["rcv"], read_only=True).worksheets[0]
    rows = ws.iter_rows(values_only=True)
    if term == 6:
        next(rows)                            # EP6: junk header row above the real one
    header = [str(c).strip() if c is not None else "" for c in next(rows)]
    vote_idx = [i for i, h in enumerate(header) if h.isdigit()]
    meta, codes = [], []
    for r in rows:
        if r[0] is None or str(r[0]).strip() == "":
            continue
        meta.append(r[:vote_idx[0]])
        codes.append([r[i] if i < len(r) else None for i in vote_idx])
    meta = pd.DataFrame(meta, columns=header[:vote_idx[0]])
    codes = pd.DataFrame(codes).apply(pd.to_numeric, errors="coerce").fillna(0)
    meta = pd.DataFrame({
        "vw_id": meta.iloc[:, 0].astype(str).str.strip().astype(int),
        "first_name": meta["Fname"].astype(str).str.strip(),
        "last_name": meta["Lname"].astype(str).str.strip(),
        "country": meta["Country"].astype(str).str.strip(),
        "vw_party": meta["Party"].astype("string").str.strip(),
        "vw_epg": meta["EPG"].astype("string").str.strip(),
    })
    return meta, codes.to_numpy(dtype=np.int8), np.array([int(header[i]) for i in vote_idx])


def _col(df, *names):
    """First column whose name (whitespace collapsed) is one of names."""
    clean = {" ".join(str(c).split()): c for c in df.columns}
    for n in names:
        if n in clean:
            return df[clean[n]]
    raise KeyError(f"none of {names} in {list(clean)}")


def parse_date(x):
    """VoteWatch date cells are a mix of Excel dates (correct as stored), "dd.mm.yyyy"
    text, "dd ian yyyy" (Romanian January, EP6) and one US-style "3/13/2008" (EP6)."""
    if isinstance(x, (dt.datetime, pd.Timestamp)):
        return pd.Timestamp(x).normalize()
    s = str(x).strip().replace(" ian ", " Jan ")
    if "/" in s:
        return pd.to_datetime(s, format="%m/%d/%Y")
    return pd.to_datetime(s, dayfirst=True)


def repair_dates(dates, suspect_days=60, window=6):
    """VoteWatch numbers votes in chronological order, so a run of same-date votes that
    is out of order is a typo. A run is suspect if it is more than suspect_days from the
    median date of the window runs on each side; a suspect run that also breaks the order
    (earlier than the last good run before it or later than the first good run after it)
    is moved only if one simple fix (day and month swapped, or the year off by 1-2) puts
    it on a weekday between those two good runs. Returns (dates, fixes)."""
    d = dates.reset_index(drop=True).copy()
    run = (d != d.shift()).cumsum()
    runs = d.groupby(run).first()
    ks = list(runs.index)
    suspect = {}
    for i, k in enumerate(ks):
        around = runs.iloc[max(0, i - window):i].tolist() + runs.iloc[i + 1:i + 1 + window].tolist()
        ref = sorted(around)[len(around) // 2]
        suspect[k] = abs((runs[k] - ref).days) > suspect_days
    fixes = []
    for i, k in enumerate(ks):
        if not suspect[k]:
            continue
        left = [runs[j] for j in ks[max(0, i - window):i] if not suspect[j]]
        right = [runs[j] for j in ks[i + 1:i + 1 + window] if not suspect[j]]
        lo = max(left) if left else pd.Timestamp.min
        hi = min(right) if right else pd.Timestamp.max
        x = runs[k]
        if lo <= x <= hi:
            continue
        cands = [x.replace(year=x.year + y) for y in (-2, -1, 1, 2)]
        if x.day <= 12:
            cands.append(pd.Timestamp(x.year, x.day, x.month))
        ok = [c for c in cands if c.day_of_week < 5 and lo <= c <= hi]
        if len(ok) == 1:
            runs[k] = ok[0]
            fixes.append((x.date(), ok[0].date(), int((run == k).sum())))
        else:
            print(f"  date {x.date()} out of order ({int((run == k).sum())} votes), left as is")
    return run.map(runs).to_numpy(), fixes


# OEIL procedure types (HowTheyVote's procedure_type values plus older ones)
PROCEDURE_TYPES = ["COD", "CNS", "INI", "RSP", "BUD", "NLE", "INL", "DEC", "APP", "AVC", "SYN",
                   "BUI", "REG", "RSO", "DEA", "ACI", "RPS", "INS", "NOM", "DCE", "IMM", "ITS"]


def clean_policy_area(s):
    """VoteWatch spells its policy areas inconsistently ("Foreign& security policy",
    "Budgetary Control", "Juridical affairs" = "Legal affairs", EP6's "Economics" =
    "Economic & monetary affairs"). One spelling per area, sentence case."""
    s = (s.astype("string").str.strip().str.lower()
         .str.replace(r"\s*(&|\band\b)\s*", " & ", regex=True)
         .str.replace(r"\s+", " ", regex=True))
    s = s.replace({"juridical affairs": "legal affairs",
                   "economics": "economic & monetary affairs",
                   "regioanal development": "regional development"})
    return (s.str[:1].str.upper() + s.str[1:]).str.replace(r"\bep\b", "EP", regex=True)


def read_docs(term):
    v = pd.read_excel(VW / VW_TERMS[term]["docs"])
    docs = pd.DataFrame({
        "n": _col(v, "euro_act_id", "Vote ID").astype(int),
        "raw_date": _col(v, "date", "Date"),
        "is_main": pd.to_numeric(_col(v, "final_vote", "Final vote?"), errors="coerce")
                   .fillna(0).astype(bool),
        "policy_area": clean_policy_area(
            _col(v, "main_policy_name", "De", "De/Policy area", "Policy area")),
        "title": _col(v, "title", "Title").astype("string").str.strip(),
        "result": _col(v, "result_code", "Vote").astype("string").str.strip(),
        "count_for": pd.to_numeric(_col(v, "yes", "Yeas", "Yes"), errors="coerce"),
        "count_against": pd.to_numeric(_col(v, "no", "No"), errors="coerce"),
        "count_abstention": pd.to_numeric(_col(v, "abstain", "Abs"), errors="coerce"),
        # OEIL procedure type (COD, INI, RSP, ...): in EP7-EP9 it ends the
        # interinstitutional file number ("2014/0170/NLE"); EP6 has it in `procedure` for
        # only ~21% of votes, so EP6 is left out wherever procedure_type matters
        "procedure_type": _col(v, "interinstitutional file number", "Interinstitutional file number",
                               "procedure")
                          .astype("string").str.upper()
                          .str.extract(rf"\b({'|'.join(PROCEDURE_TYPES)})\b")[0],
    }).sort_values("n").reset_index(drop=True)
    dates = docs.raw_date.map(parse_date)
    docs["timestamp"], fixes = repair_dates(dates)
    for old, new, n in fixes:
        print(f"  EP{term}: {n} votes dated {old} moved to {new}")
    return docs.drop(columns="raw_date")


def add_group_and_party(mv, history, vw_epg=None, vw_party=None):
    """group_code / national_party_id / party for each MEP-vote from the EP record on the
    vote's date. Where the record has nothing, VoteWatch's static label (if given)."""
    keys = mv[["member_id", "date"]].drop_duplicates()
    g = on_date(keys, history[history.kind == "EU_POLITICAL_GROUP"])
    unknown = set(g.org_label) - set(EP_GROUP_CODES)
    assert not unknown, f"add these EP group labels to config.EP_GROUP_CODES: {unknown}"
    g["group_code"] = g.org_label.map(EP_GROUP_CODES)
    p = on_date(keys, history[history.kind == "NATIONAL_POLITICAL_GROUP"])
    p = p.rename(columns={"org_id": "national_party_id", "org_label": "party_label"})
    mv = (mv.merge(g[["member_id", "date", "group_code"]], on=["member_id", "date"], how="left")
            .merge(p[["member_id", "date", "national_party_id", "party_label"]],
                   on=["member_id", "date"], how="left"))
    mv["group_source"] = np.where(mv.group_code.notna(), "ep_api", None)
    mv["party_source"] = np.where(mv.national_party_id.notna(), "ep_api", None)
    mv["party"] = mv.country_code + ":" + mv.party_label
    if vw_epg is not None:
        fb = mv.group_code.isna() & vw_epg.map(VW_EPG_CODES).notna()
        mv.loc[fb, "group_code"] = vw_epg[fb].map(VW_EPG_CODES)
        mv.loc[fb, "group_source"] = "votewatch"
    if vw_party is not None:
        fb = mv.party.isna() & vw_party.notna()
        mv.loc[fb, "party"] = mv.country_code[fb] + ":" + vw_party[fb]
        mv.loc[fb, "party_source"] = "votewatch"
    return mv.drop(columns="party_label")


def build_vw_term(term, history, countries):
    print(f"EP{term}: reading VoteWatch ...")
    meta, codes, ns = read_rcv(term)
    if term == 7:     # EP7 numbers its MEPs 1..853; EP IDs matched by name
        ids = pd.read_csv(EP7_IDS).set_index("vw_id").member_id
        meta["member_id"] = meta.vw_id.map(ids)
    else:
        meta["member_id"] = meta.vw_id
    missing = meta.member_id.isna()
    if missing.any():
        print(f"  {missing.sum()} MEPs without an EP ID dropped: {meta.last_name[missing].tolist()}")
    meta["country_code"] = meta.country.replace(VW_COUNTRY_ALIASES).map(countries)
    assert meta.country_code.notna().all(), set(meta.country[meta.country_code.isna()])

    docs = read_docs(term).set_index("n").loc[ns].reset_index()
    docs["vote_id"] = term * VW_VOTE_ID_OFFSET + docs.n

    r, c = np.nonzero((codes > 0) & ~missing.to_numpy()[:, None])
    take = lambda col: meta[col].to_numpy()[r]
    mv = pd.DataFrame({
        "vote_id": docs.vote_id.to_numpy()[c].astype("int32"),
        "member_id": take("member_id").astype("int32"),
        "position": pd.Series(codes[r, c]).map(VW_POSITIONS).to_numpy(),
        "date": docs.timestamp.to_numpy()[c],
        "country_code": take("country_code"),
    })
    mv = add_group_and_party(mv, history, vw_epg=pd.Series(take("vw_epg")),
                             vw_party=pd.Series(take("vw_party")))
    mv["vw_group_code"] = pd.Series(take("vw_epg")).map(VW_EPG_CODES).to_numpy()

    # VoteWatch marks people as absent (code 4/5) for stretches when they were not MEPs,
    # e.g. before a substitute took their seat. Where the EP record has no seat on that
    # day and the row is DID_NOT_VOTE, it is not a real MEP-vote: drop it. Rows where
    # they did vote are kept (with VoteWatch's group label): a cast vote proves the seat.
    ghost = mv.group_source.ne("ep_api") & mv.position.eq("DID_NOT_VOTE")
    print(f"  {ghost.sum():,} DID_NOT_VOTE rows outside the MEP's EP seat dropped; "
          f"{(mv.group_source.ne('ep_api') & ~ghost).sum():,} cast votes kept without an EP seat")
    mv = mv[~ghost].reset_index(drop=True)

    # Official counts; rebuilt from the MEP rows where they are missing or impossible
    # (one EP6 vote has FOR = 397,129,155 and no AGAINST/ABSTENTION)
    cols = {"FOR": "count_for", "AGAINST": "count_against", "ABSTENTION": "count_abstention"}
    rebuilt = (mv.groupby(["vote_id", "position"]).size().unstack(fill_value=0)
               .reindex(index=docs.vote_id, columns=list(cols), fill_value=0))
    n_meps = mv.groupby("vote_id").size().reindex(docs.vote_id, fill_value=0).to_numpy()
    official = docs[list(cols.values())]
    bad = (official.isna().any(axis=1) | (official.sum(axis=1) > n_meps)).to_numpy()
    for pos, col in cols.items():
        docs[col] = np.where(bad, rebuilt[pos].to_numpy(), docs[col])
    print(f"  {bad.sum()} votes with missing or impossible official counts: rebuilt from MEP rows")

    passed = docs.result.map({"+": True, "-": False, "-*": False})
    votes = pd.DataFrame({
        "vote_id": docs.vote_id.astype("int32"), "source": "votewatch",
        "source_vote_id": docs.n.astype("int32"), "timestamp": docs.timestamp,
        "title": docs.title, "is_main": docs.is_main, "policy_area": docs.policy_area,
        "procedure_type": docs.procedure_type,
        "count_for": docs.count_for, "count_against": docs.count_against,
        "count_abstention": docs.count_abstention,
        "counts_source": np.where(bad, "rebuilt", "official"),
        "passed": passed.fillna(docs.count_for > docs.count_against).astype(bool),
    })
    print(f"  {len(votes):,} votes, {len(mv):,} MEP-votes, "
          f"group from EP record {mv.group_source.eq('ep_api').mean():.1%}, "
          f"party from EP record {mv.party_source.eq('ep_api').mean():.1%}")
    return votes, mv.drop(columns="date")
