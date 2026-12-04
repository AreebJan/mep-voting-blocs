# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## Project

DTU 02807 (Computational Tools for Data Science) group project: do European Parliament MEPs vote with their country or their European political group? Uses a merged 2004-2026 dataset (VoteWatch Europe terms 6-8 + HowTheyVote.eu terms 9-10). The report and the notebook follow one question answered as a chain, where each step uses the previous step's output: (1) Louvain blocs vs group / national party / country, (2) SVD ideal points (outside technique) and how many dimensions carry signal, (3) Louvain on the SVD residuals (factions beneath the map), (4) A-priori rules for when factions break away, (5) whether breakaways decide votes, (6) which pre-switch signal comes before leaving a group. Two side questions: voting power (the EPP) and whether joiners already vote like their new group.

## Commands

Run everything from the repo root (with `.venv` activated).

```bash
pip install -r requirements.txt
python src/prepare_data.py download build   # fetch CSVs into data/raw/ (only missing files), then build data/processed/*.parquet
python src/prepare_data.py group-history merged verify   # 2004-2026 (needs the VoteWatch export in data/raw/); verify runs 44 checks -> results/final/tables/data_checks.csv
python tests/test_signed_louvain.py
python tests/test_frequent_items.py
python tests/test_factions.py
```

The full analysis is `analysis.ipynb` (run all cells, ~25 min, ~6 GB RAM). It writes every table and figure used in the report to `results/final/` (named by chain step), including `headline_numbers.csv` with every number the report quotes. Those outputs are committed. `data/` is gitignored.

## Architecture

- **Layout by method.** `src/algorithms/` = our own implementations (numpy only) plus the SVD ideal points, `src/analysis/` = one module per chain step, `src/data_sources/` = one module per data source (named so, not `data`, to avoid clashing with the repo's `data/` folder). `config.py`, `paths.py`, `figures.py` and the `prepare_data.py` command line stay at `src/` root.
- **Imports are absolute from `src/`** (`from config import K`, `from paths import RAW`, `from algorithms.signed_louvain import louvain_signed`). The notebook and tests do `sys.path.insert(0, "src")` first. Keep that style; don't add relative imports.
- **`src/config.py` is the only place for parameters**, each with a comment justifying it for the report. Don't hardcode these values in analysis code.
- **Library vs own code.** Plain Louvain is networkx (`analysis/communities.py`), metrics are scikit-learn. Our own algorithms are only those the libraries lack and that we tested against the version they would replace (`analysis/modifications.py`): signed Louvain (`algorithms/signed_louvain.py`, built on `archive/Louvain_Attempt_Jazmin.ipynb`) and A-priori / PCY / multistage PCY (`algorithms/frequent_itemsets.py`). If you change them, rerun the tests.
- **Data flow**: `data_sources.merged.load_terms()` returns `votes` (with `term` set to the analysis periods, `contested`, `passed`) and `member_votes` (group and `party` = `"COUNTRY:label"` on the day of each vote); `merged.add_topics` adds policy areas. Only FOR/AGAINST count (+1/−1); contested votes only; MEPs with at least `MIN_VOTES` such votes.
- **Step 1**: `analysis.agreement_graph.build_term_graph(d, term)` → sparse MEP × vote matrix → pairwise agreement → kNN graph `W` → `analysis.communities.best_of_seeds` → AMI against labels with shuffled baselines.
- **Steps 2-6** live in `ideal_points.py` + `dimensionality.py`, `residual_graph.py`, `factions.py` (+ `itemset_mining.py`), `voting_power.py` and `switcher_auc.py`. Functions return DataFrames; the notebook saves them and passes them to `figures.py`.
- **Merged dataset** (`data_sources/merged.py`, `votewatch.py`, `ep_api.py`): VoteWatch is wide and is melted to long; VoteWatch vote ids become `term * 1_000_000 + n`. Group and party for 2004-19 come from `ep_group_history.csv` on the vote date. VoteWatch date cells mix Excel dates and `dd.mm.yyyy` text: never parse them all as text with `dayfirst=True`. Rerun `prepare_data.py verify` after any change.
- `archive/` holds early prototypes and the superseded EP8-only pipeline, kept for reference only.
