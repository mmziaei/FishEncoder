Retrospective fixed-validation comparison on the same longitudinal dataset; earlier tests have already been observed. Identity folds rotate, so a common selection across folds is not an independent nested outer-CV estimate. Only strict temporal validation selects the common encoder; all-candidate testing is descriptive/exploratory. Nominal paired 95% t intervals average seeds and pairs within folds (df=4); overlapping training folds and recording sessions limit independence; no adjustment for multiple comparisons.

Primary gallery scope: full_test

| Encoder | mAP@5 (%) | Image Rank-1 (%) | Score-fused Rank-1 (%) |
|---|---:|---:|---:|
| S8 + MixStyle + GeM + BNNeck | 80.971 +/- 1.549 | 86.400 +/- 1.606 | 88.523 +/- 1.783 |
| S8 + fusion + MixStyle + GeM + BNNeck | 80.605 +/- 1.625 | 86.227 +/- 1.654 | 88.301 +/- 1.471 |
| S8 + GeM + BNNeck | 75.242 +/- 1.727 | 81.684 +/- 1.909 | 83.725 +/- 1.971 |
| S8 + fusion + GeM + BNNeck | 75.063 +/- 1.811 | 81.431 +/- 2.008 | 83.743 +/- 1.995 |
| S16 + GeM + BNNeck | 53.795 +/- 2.322 | 63.139 +/- 2.818 | 66.861 +/- 3.412 |
| S8 + GAP + BNNeck | 41.528 +/- 1.479 | 51.744 +/- 2.102 | 56.583 +/- 2.354 |
| S8 + GAP | 31.203 +/- 1.278 | 40.729 +/- 1.486 | 44.871 +/- 1.797 |
| S16 + GAP | 12.283 +/- 0.977 | 19.754 +/- 1.794 | 23.685 +/- 2.417 |
