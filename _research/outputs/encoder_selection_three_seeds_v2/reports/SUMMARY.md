Retrospective fixed-validation comparison on the same longitudinal dataset; earlier tests have already been observed. Identity folds rotate, so a common selection across folds is not an independent nested outer-CV estimate. Only strict temporal validation selects the common encoder; all-candidate testing is descriptive/exploratory. Nominal paired 95% t intervals average seeds and pairs within folds (df=4); overlapping training folds and recording sessions limit independence; no adjustment for multiple comparisons.

Locked validation-selected encoder: **s8_mixstyle_gem_bn**.

Locked per-fold validation winners (secondary selection analysis): {'1': 's8_mixstyle_gem_bn', '2': 'fishencoder_full', '3': 's8_mixstyle_gem_bn', '4': 's8_mixstyle_gem_bn', '5': 's8_mixstyle_gem_bn'}.

| Encoder | Validation mAP@5 | Validation Image R1 | Validation fused R1 | Test mAP@5 | Test Image R1 | Test fused R1 |
|---|---:|---:|---:|---:|---:|---:|
| S8 + MixStyle + GeM + BNNeck | 86.081 +/- 1.534 | 90.381 +/- 1.264 | 91.825 +/- 1.571 | 80.971 +/- 1.549 | 86.400 +/- 1.606 | 88.523 +/- 1.783 |
| S8 + fusion + MixStyle + GeM + BNNeck | 85.849 +/- 1.461 | 90.246 +/- 1.288 | 91.697 +/- 1.378 | 80.605 +/- 1.625 | 86.227 +/- 1.654 | 88.301 +/- 1.471 |
| S8 + GeM + BNNeck | 82.119 +/- 1.751 | 87.109 +/- 1.718 | 88.438 +/- 1.759 | 75.242 +/- 1.727 | 81.684 +/- 1.909 | 83.725 +/- 1.971 |
| S8 + fusion + GeM + BNNeck | 81.930 +/- 1.293 | 86.849 +/- 1.119 | 88.355 +/- 1.116 | 75.063 +/- 1.811 | 81.431 +/- 2.008 | 83.743 +/- 1.995 |
| S16 + GeM + BNNeck | 62.462 +/- 2.947 | 70.850 +/- 2.902 | 73.972 +/- 2.948 | 53.795 +/- 2.322 | 63.139 +/- 2.818 | 66.861 +/- 3.412 |
| S8 + GAP + BNNeck | 52.101 +/- 2.334 | 61.128 +/- 2.518 | 64.973 +/- 2.577 | 41.528 +/- 1.479 | 51.744 +/- 2.102 | 56.583 +/- 2.354 |
| S8 + GAP | 43.264 +/- 1.932 | 52.474 +/- 2.472 | 56.122 +/- 2.458 | 31.203 +/- 1.278 | 40.729 +/- 1.486 | 44.871 +/- 1.797 |
| S16 + GAP | 20.214 +/- 0.960 | 29.159 +/- 1.102 | 33.715 +/- 0.976 | 12.283 +/- 0.977 | 19.754 +/- 1.794 | 23.685 +/- 2.417 |

All validation and test scores were freshly evaluated in a common benchmark-off native AMP inference runtime. Previous S8 weights were reused only when their original provenance passed. Same-session scores are diagnostic, not the architecture-selection criterion.

If the selected encoder differs from the encoder used in the existing CST experiments, report CST as conditional on its original encoder; do not relabel old CST results as the new encoder. A genuinely changed full pipeline requires CST training/evaluation under the newly selected encoder.
