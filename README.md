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
python src/prepare_data.py verify          # 44 checks -> results/final/tables/data_checks.csv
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

Open `analysis.ipynb` and run all cells (about 25 minutes, about 6 GB RAM). It follows the
report: one question, answered as a chain where each step uses the previous step's output.
Every table and figure the report uses is written to `results/final/` (`tables/` and
`figures/`, named by step), and `results/final/tables/headline_numbers.csv` lists every
number the report quotes.

| Step | Method | Input → output | Code |
|---|---|---|---|
| 1 | Louvain (networkx), course topic: graph clustering | votes → agreement graph → voting blocs vs group / national party / country | `analysis/agreement_graph.py`, `analysis/communities.py` |
| 2 | SVD ideal points, outside technique | votes → MEP positions + residuals; how many dimensions carry signal | `algorithms/svd.py`, `analysis/ideal_points.py`, `analysis/dimensionality.py` |
| 3 | Louvain on the residual graph | residuals → communities beneath the map (factions) | `analysis/residual_graph.py` |
| 4 | A-priori, course topic: frequent itemsets | factions + policy areas → breakaways and rules; rebel baskets of national parties | `analysis/factions.py`, `analysis/itemset_mining.py` |
| 5 | Counting + placebo | breakaways + vote totals → are factions decisive? | `analysis/factions.py` |
| 6 | AUC + cluster bootstrap | scores from steps 2-4 → what comes before leaving a group | `analysis/factions.py`, `analysis/switcher_auc.py` |
| side 1 | Voting power | group votes → who decides contested votes (the EPP) | `analysis/voting_power.py` |
| side 2 | AUC + cluster bootstrap | pre-switch votes → do joiners already vote like their new group? | `analysis/switcher_auc.py` |

### Our own algorithms

Plain Louvain, the SVD and the scoring metrics come from networkx, NumPy and scikit-learn.
We implemented what the libraries do not offer, and tested each against the version it
would replace (`analysis/modifications.py`, last notebook section):

- **Signed Louvain** (`algorithms/signed_louvain.py`): Louvain with signed modularity, for
  graphs with negative edges, such as the residual graph. Built on the group's own Louvain
  (`archive/Louvain_Attempt_Jazmin.ipynb`). On unseen votes it does not beat Louvain on the
  positive edges, so step 3 uses the latter.
- **A-priori, PCY and multistage PCY** (`algorithms/frequent_itemsets.py`): multistage PCY
  adds a second, independent hash table and removes almost all of PCY's false candidates,
  with identical itemsets.

Tests:

```bash
python tests/test_signed_louvain.py   # signed Louvain vs networkx and on planted signed graphs
python tests/test_frequent_items.py   # A-priori, PCY and multistage PCY vs brute force
python tests/test_factions.py         # faction breakaways and decisive votes on a made-up parliament
```

## Layout

| Path | What it does |
|---|---|
| `analysis.ipynb` | The analysis, in the order of the report |
| `src/config.py` | All shared parameters (terms, vote/MEP filters, k, seeds, ...) with the reason for each |
| `src/prepare_data.py` | Command line for the data steps (`download`, `build`, `group-history`, `merged`, `verify`) |
| `src/data_sources/` | HowTheyVote and VoteWatch loaders, dated EP memberships, the merged dataset and its 44 checks |
| `src/algorithms/` | `signed_louvain.py`, `frequent_itemsets.py` (ours) and `svd.py` (ideal points) |
| `src/analysis/` | One module per step, as in the table above, plus `modifications.py` |
| `src/figures.py` | The report figures |
| `tests/` | Tests for our own algorithms and the faction logic |
| `results/final/` | Tables and figures used in the report |
| `archive/` | Early prototypes, kept for reference only |
