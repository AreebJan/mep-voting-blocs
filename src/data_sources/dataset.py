"""Loading the data for the analyses.

    from data_sources.dataset import load
    d = load()                 # terms 9 and 10 (HowTheyVote), the notebook's main data
    d = load(all_terms=True)   # 2004-2026: VoteWatch (terms 6-8) + HowTheyVote (9-10)

Both return dicts of DataFrames and build the parquet files first if they are missing.
The all-terms data has `votes` and `member_votes` only, with `term` set to the analysis
periods (config.TERMS for 9-10, the legislatures for 6-8, 0 for Jul 2019 - Jan 2020).
"""
from data_sources import howtheyvote


def load(all_terms=False):
    if all_terms:
        from data_sources.merged import load_terms
        return load_terms()
    return howtheyvote.load()
