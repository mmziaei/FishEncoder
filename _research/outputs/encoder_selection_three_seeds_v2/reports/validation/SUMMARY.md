Retrospective fixed-validation comparison on the same longitudinal dataset; earlier tests have already been observed. Identity folds rotate, so a common selection across folds is not an independent nested outer-CV estimate. Only strict temporal validation selects the common encoder; all-candidate testing is descriptive/exploratory. Nominal paired 95% t intervals average seeds and pairs within folds (df=4); overlapping training folds and recording sessions limit independence; no adjustment for multiple comparisons.

Primary gallery scope: validation

| Encoder | mAP@5 (%) | Image Rank-1 (%) | Score-fused Rank-1 (%) |
|---|---:|---:|---:|
| S8 + MixStyle + GeM + BNNeck | 86.081 +/- 1.534 | 90.381 +/- 1.264 | 91.825 +/- 1.571 |
| S8 + fusion + MixStyle + GeM + BNNeck | 85.849 +/- 1.461 | 90.246 +/- 1.288 | 91.697 +/- 1.378 |
| S8 + GeM + BNNeck | 82.119 +/- 1.751 | 87.109 +/- 1.718 | 88.438 +/- 1.759 |
| S8 + fusion + GeM + BNNeck | 81.930 +/- 1.293 | 86.849 +/- 1.119 | 88.355 +/- 1.116 |
| S16 + GeM + BNNeck | 62.462 +/- 2.947 | 70.850 +/- 2.902 | 73.972 +/- 2.948 |
| S8 + GAP + BNNeck | 52.101 +/- 2.334 | 61.128 +/- 2.518 | 64.973 +/- 2.577 |
| S8 + GAP | 43.264 +/- 1.932 | 52.474 +/- 2.472 | 56.122 +/- 2.458 |
| S16 + GAP | 20.214 +/- 0.960 | 29.159 +/- 1.102 | 33.715 +/- 0.976 |
