# Three-term comparison (superseded)

The first way we added 2014-2019: VoteWatch's EP8 file on its own (`load_votewatch.py`),
groups dated per vote from the EP API (`fetch_ep_groups.py`), and RQ1 + the SVD map for
2014-19 next to terms 9 and 10 (`ep8_analysis.py`, which made `three_terms_*` and
`ep8_*` tables).

Replaced by the merged 2004-2026 dataset (`src/data_sources/merged.py`), which covers
2004-2019 the same way and adds each MEP's national party on the day of each vote. The
merged data reproduces the EP8 results (term-8 group AMI identical; party AMI 0.474 ->
0.502 because of the dated party labels). Kept for reference; these scripts use the old
flat `src/` layout and do not run as they are.
