# mep-voting-blocs

European Parliament: do MEPs vote with their country or with their party?
DTU 02807 Computational Tools for Data Science, final project.

## Setup

Create a virtual environment and install the requirements:

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

Download the HowTheyVote.eu data and prepare it (run all commands from the repo root):

```bash
python src/prepare_data.py download build   # CSVs into data/raw/ (release pinned in src/config.py),
                                            # then data/processed/*.parquet (~30 s, ~2.5 GB RAM)
```

For 2004-2019 (terms 6-8), put the VoteWatch Europe export (EUI,
https://cadmus.eui.eu/handle/1814/74918) in `data/raw/VoteWatch-EP-voting-data_2004-2022/`
(EP6-EP9 `*_RCVs_*.xlsx` and `*_Voted docs.xlsx`), then

```bash
python src/prepare_data.py group-history   # dated group and party memberships from the EP open-data API (~20 min, cached)
python src/prepare_data.py merged          # data/processed/merged_*.parquet, 2004-2026 (~5 min, ~6 GB RAM)
python src/prepare_data.py verify          # 44 checks -> results/tables/merged_verification.csv
```

The merged dataset stacks VoteWatch EP6-EP8 (2004-2019) with HowTheyVote (from July 2019).
VoteWatch gives each MEP one undated group and party, so every MEP-vote gets the group and
national party the MEP had on that vote's date from the EP's records instead. `member_id`
is the EP's own ID in every term (EP7's file has none, so its MEPs are matched by name).
VoteWatch EP9 (2019-2022) is not in the merged data; `verify` uses it to check that the same
build steps reproduce HowTheyVote's positions, groups and parties on 2019-2022. Load with
`data_sources.dataset.load(all_terms=True)`.

If you already downloaded the data, run `python src/prepare_data.py download` again: it
only fetches the files that are missing (the policy-area files are new). Raw files from the
2026-11-21 release ("latest" between 21 and 27 Nov) are identical to the pinned ones.

## Run the analysis

Open `analysis.ipynb` and run all cells (about 15 minutes). Every table is written to
`results/tables/` and every figure to `results/figures/`. Each section first analyses terms
9 and 10 in detail, then ends with **All five terms, 2004-2026**: the same analysis on the
merged data (tables and figures named `all_terms_*`). Those subsections check that their
term 9 and 10 results equal the detailed ones (`*_reproduction.csv`).

Tests for our own implementations (both compare against a reference):

```bash
python tests/test_frequent_items.py   # A-priori and PCY vs brute force
python tests/test_louvain.py          # Louvain vs networkx on known graphs; signed Louvain on planted signed graphs
python tests/test_factions.py         # faction breakaways and decisive votes on a small made-up parliament
```

## Layout

The code is organised by method; the notebook and the report by research question.

| Path | What it does |
|---|---|
| `src/config.py` | **All shared parameters** (terms, vote/MEP filters, k, seeds, ...) with the reason for each |
| `src/prepare_data.py` | Command line for the data steps (`download`, `build`, `group-history`, `merged`, `verify`) |
| `src/data_sources/howtheyvote.py` | Terms 9-10: download and cleaning to parquet |
| `src/data_sources/ep_api.py` | Dated group and party memberships of every MEP from the EP open-data API |
| `src/data_sources/votewatch.py` | Terms 6-8 from VoteWatch, with group and party dated per vote from the EP record |
| `src/data_sources/merged.py` | The merged 2004-2026 dataset, analysis periods, dated memberships for RQ3 |
| `src/data_sources/verify_merged.py` | 44 checks of the merged data |
| `src/data_sources/dataset.py` | `load()`: terms 9-10, or `load(all_terms=True)` for 2004-2026 |
| `src/algorithms/louvain.py` | Our Louvain (Jazmin's, plus a resolution parameter) |
| `src/algorithms/frequent_itemsets.py` | Our A-priori and PCY, plus a brute-force reference |
| `src/algorithms/svd.py` | SVD ideal points (outside technique) |
| `src/analysis/agreement_graph.py` | Sparse MEP x vote matrix, pairwise agreement, kNN graph, pair-agreement table |
| `src/analysis/community_detection.py` | Louvain validation, main comparison, national splits, resolution sweep, policy areas, robustness |
| `src/analysis/evaluation.py` | NMI / AMI / ARI with shuffled-label baselines |
| `src/analysis/ideal_points.py` | Separation on the SVD map, horseshoe check, dimensionality over time |
| `src/analysis/dimensionality.py` | How many SVD dimensions carry signal: parallel analysis, held-out prediction, separation with more dimensions |
| `src/analysis/residual_graph.py` | Residual graph (votes minus the first k SVD dimensions), clustered with our signed Louvain |
| `src/analysis/factions.py` | Chain steps 3-5: factions that break from their group, the issues (A-priori rules), whether they decide votes, and which dissent comes before switching |
| `src/analysis/itemset_mining.py` | Baskets, A-priori vs PCY, rebel factions, group coalitions, answer-key check |
| `src/analysis/voting_power.py` | The EPP as pivot, voting power per group |
| `src/analysis/switcher_auc.py` | Did group switchers vote differently before switching? (AUC, cluster bootstrap) |
| `src/analysis/reproduction.py` | Checks that the five-term runs reproduce the detailed term 9-10 results |
| `src/figures.py` | Report figures |
| `tests/` | Checks for our Louvain, A-priori and PCY |
| `analysis.ipynb` | Main notebook, runs everything (report appendix) |
| `archive/` | Early prototypes (`Louvain_Attempt_Jazmin.ipynb`, `ep_starter.py`) and the superseded three-term (2014-19) pipeline, kept for reference |

| Research question | Modules in `src/analysis/` |
|---|---|
| RQ1: group, country or national party? | `agreement_graph`, `community_detection`, `evaluation` |
| Outside technique: the political map | `ideal_points` |
| RQ2: coalitions | `itemset_mining`, `voting_power` |
| RQ3: group switchers | `switcher_auc` |
