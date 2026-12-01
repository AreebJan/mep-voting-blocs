# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## Project

DTU 02807 (Computational Tools for Data Science) group project: do European Parliament MEPs vote with their country or their party? Uses HowTheyVote.eu roll-call data for parliamentary terms 9 and 10 in detail, and a merged 2004-2026 dataset (VoteWatch Europe terms 6-8 + HowTheyVote) for the same analyses across five terms. Research questions: RQ1 (Louvain communities vs. groups/countries), RQ2 (frequent itemsets of national parties voting FOR together), RQ3 (did group switchers vote differently before switching). Plus an SVD ideal-point map, the technique from outside the course.

## Commands

Run everything from the repo root (with `.venv` activated).

```bash
pip install -r requirements.txt
python src/prepare_data.py download build   # fetch CSVs into data/raw/ (only missing files), then build data/processed/*.parquet (~30 s, ~2.5 GB RAM)
python src/prepare_data.py group-history merged verify   # 2004-2026 (needs the VoteWatch export in data/raw/; verify runs 44 checks, exits 1 on failure)
python tests/test_frequent_items.py   # or: pytest tests/
python tests/test_louvain.py
pytest tests/test_frequent_items.py::test_apriori_toy   # single test
```

The full analysis is `analysis.ipynb` (run all cells, ~15 min). Each section ends with an "All five terms, 2004-2026" subsection on the merged data (`all_terms_*` outputs, with reproduction checks against the term 9-10 results). It writes every table to `results/tables/` and every figure to `results/figures/`, and those outputs are committed. `data/` is gitignored.

## Architecture

- **Layout by method.** `src/algorithms/` = our own implementations (numpy only), `src/analysis/` = one module per method or technique applied to the data, `src/data_sources/` = one module per data source (named so, not `data`, to avoid clashing with the repo's `data/` folder). `config.py`, `paths.py`, `figures.py` and the `prepare_data.py` command line stay at `src/` root. The notebook (and the report) are organised by research question instead; the table in README.md maps one to the other.
- **Imports are absolute from `src/`** (`from config import K`, `from paths import RAW`, `from algorithms.louvain import modularity`). The notebook and tests do `sys.path.insert(0, "src")` first; `src/prepare_data.py` runs from `src/` so the same imports work. Keep that style; don't add relative imports.
- **`src/config.py` is the only place for parameters**: pinned data release, term dates, vote/MEP filters, kNN `K`, Louvain `GAMMA`/`SEEDS`, support thresholds, bootstrap counts. Each one has a comment justifying it for the report. Don't hardcode these values in analysis code. If you add a parameter, put it in config.py with its reason.
- **Data flow**: `data_sources.dataset.load()` (or `load(all_terms=True)` for the merged 2004-2026 data, `votes` and `member_votes` only) returns a dict of DataFrames (`votes`, `member_votes`, `vote_topics`, `group_memberships`, `members`, `required`) and builds the parquet files on first use. `votes` has derived `term` (0 = outside both terms), `contested` (top side ≤ `LOPSIDED`) and `passed` columns. `member_votes` has a `party` key of the form `"COUNTRY:short_label"`, because national party IDs change between terms.
- **Shared conventions**: only FOR/AGAINST count as positions (+1/−1). Abstentions and absences are missing. Most analyses use contested votes only, and only MEPs with at least `MIN_VOTES` such votes.
- **RQ1 pipeline**: `analysis.agreement_graph.build_term_graph(d, term)` → sparse MEP × vote matrix → pairwise agreement (needs `MIN_SHARED` shared votes) → symmetric kNN graph `W`. Then `algorithms.louvain.louvain_from_scratch(W, seed, gamma)` is run over `SEEDS`, and `analysis.evaluation.compare` scores the result as NMI/AMI/ARI against group/country/party labels, always next to a shuffled-label baseline. `analysis/community_detection.py` orchestrates this.
- **Own implementations are part of the assignment**: Louvain (`algorithms/louvain.py`, originally from `archive/Louvain_Attempt_Jazmin.ipynb`) and A-priori/PCY (`algorithms/frequent_itemsets.py`) are written from scratch. networkx Louvain is used only to validate them. Don't swap in library versions. If you change either, rerun the tests (`tests/test_louvain.py` compares with networkx, `tests/test_frequent_items.py` with `brute_force`).
- **Analysis modules** (`community_detection`, `ideal_points`, `itemset_mining`, `voting_power`, `switcher_auc`, ...) expose functions that return DataFrames. The notebook calls them, saves the CSVs and passes the results to `figures.py`.
- `archive/ep_starter.py` and `archive/Louvain_Attempt_Jazmin.ipynb` are early prototypes, kept for reference only.
- **Merged dataset** (`data_sources/merged.py`, `votewatch.py`, `ep_api.py`): VoteWatch is wide (one row per MEP, one column per vote, codes 0-6) and is melted to long. VoteWatch vote ids become `term * 1_000_000 + n`; HowTheyVote ids are kept. Group and party for 2004-19 come from `ep_group_history.csv` on the vote date (`ep_api.on_date`); VoteWatch's static end-of-term label is only a fallback. VoteWatch date cells mix Excel dates (correct as stored) and `dd.mm.yyyy` text: never parse them all as text with `dayfirst=True` (that flips the Excel ones). In the merged files `term` follows the legislatures (term 9 from July 2019); `merged.load_terms()` re-sets it to the analysis periods (`config.TERMS` for 9-10). Settings are in config.py's "Merged 2004-2026 dataset" section; rerun `prepare_data.py verify` after any change.
- `archive/three_terms/` is the superseded EP8-only pipeline (old flat layout, does not run).
