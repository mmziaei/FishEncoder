# R5-M2 post-hoc checkpoint sensitivity

15 native PST retraining runs; 2836 temporal evaluations.

All checkpoint choices were frozen using same-session validation before diagnostic test. The original manuscript results are unchanged.
Means +/- sample SD across five folds after averaging the three seeds. Nominal paired t intervals (df=4); overlapping training folds limit independence. No test-based reselection.

| Checkpoint | 29 d | 59 d | 101 d | 122 d |
|---|---:|---:|---:|---:|
| Early plateau | 88.09 +/- 2.21 | 85.91 +/- 1.99 | 50.58 +/- 1.58 | 36.86 +/- 1.69 |
| Middle plateau | 94.77 +/- 0.68 | 91.65 +/- 1.31 | 58.20 +/- 2.66 | 43.41 +/- 2.83 |
| Late plateau | 94.66 +/- 0.99 | 91.60 +/- 0.93 | 57.42 +/- 2.79 | 41.88 +/- 2.39 |
| Primary only | 93.72 +/- 1.48 | 90.26 +/- 1.47 | 56.27 +/- 3.22 | 42.46 +/- 2.58 |
| Hierarchical | 94.63 +/- 0.81 | 91.54 +/- 0.94 | 58.19 +/- 3.58 | 42.32 +/- 2.21 |

Use plateau_spread_summary.csv to report the actual within-run min/max ranges. These are descriptive, not uncertainty across independent epochs.
The early/middle/late choices are sampled plateau epochs; if a 99% plateau is absent, the explicitly flagged primary tie-band fallback is used. Full-grid coverage is guaranteed only when --every 1.
