# Study 8: locked full-gallery test comparison

Retrospective fixed-validation selection; previously observed test results. Only kd06_decay30 is the primary validation-selected configuration. All other new candidates and test rankings are exploratory, not selection rules. Nominal paired 95% t intervals use five fold differences (df=4), after averaging seeds and matched session pairs. Overlapping training folds and recording sessions limit independence. No multiple-comparison adjustment.

Primary configuration fixed before new test inference: kd06_decay30.
All three Study 8 methods, replay without KD, and Study 7 were evaluated in one common native-AMP runtime (benchmark disabled). The other archived methods are historical context only. Control reproduction differences are in control_reproduction_summary.csv.
Validation reproduction status: BOUNDED_REPEATABLE. See the audit for observed differences and exact repeatability checks.
Strict validation gallery: validation identities only. Test gallery: all 311 identities, test queries held out. The two scopes are not interchangeable.

| Method | Test origin | Validation mAP@5 (%) | Test mAP@5 (%) | Test Image Rank-1 (%) | Test score-fused Rank-1 (%) |
|---|---|---:|---:|---:|---:|
| Study 8: KD 0.06, decay 30 | common_runtime | 94.665 +/- 1.568 | 91.526 +/- 1.978 | 94.683 +/- 1.400 | 96.135 +/- 1.210 |
| Replay without KD | common_runtime | 94.524 +/- 1.255 | 91.680 +/- 1.632 | 94.854 +/- 1.153 | 96.208 +/- 0.956 |
| Study 7 | common_runtime | 94.596 +/- 1.478 | 91.693 +/- 1.970 | 95.031 +/- 1.255 | 96.314 +/- 1.211 |
| Study 8: KD 0.04, decay 50 | common_runtime | 94.323 +/- 1.288 | 91.667 +/- 1.541 | 95.032 +/- 1.149 | 96.138 +/- 0.816 |
| Study 8: replay-restricted KD 0.06, decay 50 | common_runtime | 94.663 +/- 1.211 | 91.839 +/- 1.304 | 95.003 +/- 0.982 | 96.386 +/- 1.081 |
| PST (matched six pairs) | archived_context | n/a | 87.332 +/- 1.924 | 91.948 +/- 1.584 | 93.545 +/- 1.492 |
| Fresh new-session-only | archived_context | n/a | 85.443 +/- 2.387 | 90.950 +/- 2.258 | 93.168 +/- 1.808 |
| Joint training | archived_context | n/a | 90.422 +/- 2.636 | 94.113 +/- 2.043 | 95.741 +/- 1.631 |
| Reliability + replay-age KD | archived_context | 94.386 +/- 1.681 | 91.748 +/- 1.752 | 95.214 +/- 1.175 | 96.528 +/- 1.337 |
| Cross-session reliability KD | archived_context | 94.272 +/- 1.834 | 91.346 +/- 2.335 | 94.798 +/- 1.582 | 95.956 +/- 1.665 |
| Earlier decaying KD | archived_context | 94.358 +/- 1.388 | 91.517 +/- 1.811 | 94.913 +/- 1.182 | 96.243 +/- 0.996 |
| Original constant KD | archived_context | 94.142 +/- 1.561 | 91.207 +/- 1.599 | 94.656 +/- 1.130 | 95.868 +/- 1.042 |
| Reliability-weighted KD | archived_context | 94.343 +/- 1.623 | 91.832 +/- 1.887 | 95.181 +/- 1.269 | 96.564 +/- 1.277 |

## Test contrasts against replay without KD

| Method | Metric | Gap / horizon | Difference (pp) | Nominal 95% CI | Positive folds |
|---|---|---|---:|---|---:|
| Study 8: KD 0.06, decay 30 | image_mapr | All six pairs | -0.154 | [-1.131, 0.822] | 3/5 |
| Study 8: KD 0.06, decay 30 | image_rank1 | All six pairs | -0.171 | [-1.066, 0.725] | 3/5 |
| Study 8: KD 0.06, decay 30 | mean_score_rank1 | All six pairs | -0.073 | [-0.645, 0.498] | 2/5 |
| Study 8: replay-restricted KD 0.06, decay 50 | image_mapr | All six pairs | +0.159 | [-0.818, 1.137] | 3/5 |
| Study 8: replay-restricted KD 0.06, decay 50 | image_rank1 | All six pairs | +0.149 | [-0.728, 1.026] | 4/5 |
| Study 8: replay-restricted KD 0.06, decay 50 | mean_score_rank1 | All six pairs | +0.178 | [-0.826, 1.182] | 3/5 |
| Study 8: KD 0.04, decay 50 | image_mapr | All six pairs | -0.013 | [-0.472, 0.446] | 3/5 |
| Study 8: KD 0.04, decay 50 | image_rank1 | All six pairs | +0.177 | [-0.421, 0.776] | 3/5 |
| Study 8: KD 0.04, decay 50 | mean_score_rank1 | All six pairs | -0.071 | [-0.309, 0.168] | 2/5 |
| Study 8: KD 0.06, decay 30 | image_mapr | 21 days | -0.201 | [-0.591, 0.188] | 2/5 |
| Study 8: KD 0.06, decay 30 | image_rank1 | 21 days | -0.171 | [-0.479, 0.136] | 1/5 |
| Study 8: KD 0.06, decay 30 | mean_score_rank1 | 21 days | -0.108 | [-0.406, 0.191] | 0/5 |
| Study 8: replay-restricted KD 0.06, decay 50 | image_mapr | 21 days | -0.064 | [-0.514, 0.387] | 3/5 |
| Study 8: replay-restricted KD 0.06, decay 50 | image_rank1 | 21 days | -0.107 | [-0.460, 0.246] | 1/5 |
| Study 8: replay-restricted KD 0.06, decay 50 | mean_score_rank1 | 21 days | -0.108 | [-0.406, 0.191] | 0/5 |
| Study 8: KD 0.04, decay 50 | image_mapr | 21 days | -0.061 | [-0.281, 0.160] | 2/5 |
| Study 8: KD 0.04, decay 50 | image_rank1 | 21 days | +0.000 | [-0.210, 0.211] | 2/5 |
| Study 8: KD 0.04, decay 50 | mean_score_rank1 | 21 days | +0.000 | [0.000, 0.000] | 0/5 |
| Study 8: KD 0.06, decay 30 | image_mapr | 30 days | -0.236 | [-0.665, 0.192] | 1/5 |
| Study 8: KD 0.06, decay 30 | image_rank1 | 30 days | +0.000 | [-0.093, 0.094] | 1/5 |
| Study 8: KD 0.06, decay 30 | mean_score_rank1 | 30 days | +0.000 | [0.000, 0.000] | 0/5 |
| Study 8: replay-restricted KD 0.06, decay 50 | image_mapr | 30 days | +0.166 | [0.066, 0.267] | 5/5 |
| Study 8: replay-restricted KD 0.06, decay 50 | image_rank1 | 30 days | +0.043 | [-0.159, 0.245] | 1/5 |
| Study 8: replay-restricted KD 0.06, decay 50 | mean_score_rank1 | 30 days | +0.000 | [0.000, 0.000] | 0/5 |
| Study 8: KD 0.04, decay 50 | image_mapr | 30 days | +0.165 | [-0.283, 0.614] | 4/5 |
| Study 8: KD 0.04, decay 50 | image_rank1 | 30 days | -0.021 | [-0.219, 0.177] | 1/5 |
| Study 8: KD 0.04, decay 50 | mean_score_rank1 | 30 days | +0.000 | [0.000, 0.000] | 0/5 |
| Study 8: KD 0.06, decay 30 | image_mapr | 42 days | -0.357 | [-1.019, 0.305] | 1/5 |
| Study 8: KD 0.06, decay 30 | image_rank1 | 42 days | -0.559 | [-1.236, 0.118] | 0/5 |
| Study 8: KD 0.06, decay 30 | mean_score_rank1 | 42 days | -0.323 | [-0.920, 0.275] | 0/5 |
| Study 8: replay-restricted KD 0.06, decay 50 | image_mapr | 42 days | -0.271 | [-0.760, 0.218] | 1/5 |
| Study 8: replay-restricted KD 0.06, decay 50 | image_rank1 | 42 days | -0.472 | [-0.795, -0.150] | 0/5 |
| Study 8: replay-restricted KD 0.06, decay 50 | mean_score_rank1 | 42 days | -0.108 | [-0.406, 0.191] | 0/5 |
| Study 8: KD 0.04, decay 50 | image_mapr | 42 days | -0.283 | [-0.876, 0.311] | 1/5 |
| Study 8: KD 0.04, decay 50 | image_rank1 | 42 days | -0.451 | [-1.115, 0.213] | 0/5 |
| Study 8: KD 0.04, decay 50 | mean_score_rank1 | 42 days | -0.321 | [-0.685, 0.043] | 0/5 |
| Study 8: KD 0.06, decay 30 | image_mapr | 63 days | -0.235 | [-1.617, 1.148] | 2/5 |
| Study 8: KD 0.06, decay 30 | image_rank1 | 63 days | -0.454 | [-1.551, 0.642] | 1/5 |
| Study 8: KD 0.06, decay 30 | mean_score_rank1 | 63 days | -0.432 | [-2.455, 1.591] | 3/5 |
| Study 8: replay-restricted KD 0.06, decay 50 | image_mapr | 63 days | -0.226 | [-2.052, 1.600] | 3/5 |
| Study 8: replay-restricted KD 0.06, decay 50 | image_rank1 | 63 days | -0.392 | [-2.268, 1.485] | 1/5 |
| Study 8: replay-restricted KD 0.06, decay 50 | mean_score_rank1 | 63 days | -0.434 | [-3.158, 2.291] | 3/5 |
| Study 8: KD 0.04, decay 50 | image_mapr | 63 days | +0.000 | [-1.174, 1.174] | 4/5 |
| Study 8: KD 0.04, decay 50 | image_rank1 | 63 days | +0.467 | [-0.873, 1.806] | 3/5 |
| Study 8: KD 0.04, decay 50 | mean_score_rank1 | 63 days | +0.323 | [-1.285, 1.930] | 2/5 |
| Study 8: KD 0.06, decay 30 | image_mapr | 72 days | -0.173 | [-2.239, 1.893] | 3/5 |
| Study 8: KD 0.06, decay 30 | image_rank1 | 72 days | +0.122 | [-2.383, 2.626] | 4/5 |
| Study 8: KD 0.06, decay 30 | mean_score_rank1 | 72 days | -0.326 | [-2.185, 1.533] | 2/5 |
| Study 8: replay-restricted KD 0.06, decay 50 | image_mapr | 72 days | +0.551 | [-1.543, 2.644] | 4/5 |
| Study 8: replay-restricted KD 0.06, decay 50 | image_rank1 | 72 days | +0.557 | [-1.114, 2.228] | 4/5 |
| Study 8: replay-restricted KD 0.06, decay 50 | mean_score_rank1 | 72 days | +0.753 | [-0.988, 2.493] | 3/5 |
| Study 8: KD 0.04, decay 50 | image_mapr | 72 days | -0.001 | [-0.945, 0.943] | 2/5 |
| Study 8: KD 0.04, decay 50 | image_rank1 | 72 days | +0.215 | [-0.938, 1.367] | 4/5 |
| Study 8: KD 0.04, decay 50 | mean_score_rank1 | 72 days | +0.435 | [-1.406, 2.277] | 2/5 |
| Study 8: KD 0.06, decay 30 | image_mapr | 93 days | +0.276 | [-1.967, 2.520] | 2/5 |
| Study 8: KD 0.06, decay 30 | image_rank1 | 93 days | +0.038 | [-2.049, 2.124] | 2/5 |
| Study 8: KD 0.06, decay 30 | mean_score_rank1 | 93 days | +0.748 | [-2.182, 3.677] | 3/5 |
| Study 8: replay-restricted KD 0.06, decay 50 | image_mapr | 93 days | +0.800 | [-2.275, 3.874] | 3/5 |
| Study 8: replay-restricted KD 0.06, decay 50 | image_rank1 | 93 days | +1.265 | [-2.665, 5.194] | 4/5 |
| Study 8: replay-restricted KD 0.06, decay 50 | mean_score_rank1 | 93 days | +0.964 | [-3.859, 5.787] | 3/5 |
| Study 8: KD 0.04, decay 50 | image_mapr | 93 days | +0.103 | [-1.100, 1.305] | 3/5 |
| Study 8: KD 0.04, decay 50 | image_rank1 | 93 days | +0.855 | [-0.940, 2.651] | 3/5 |
| Study 8: KD 0.04, decay 50 | mean_score_rank1 | 93 days | -0.860 | [-2.896, 1.176] | 0/5 |

All common-runtime gap-specific and horizon-specific comparisons are in reports/test/paired_contrasts.csv. Comparisons including archived PST and other historical context are separately reported in reports/test_with_archived_context/paired_contrasts.csv.
Test ranks are descriptive; they do not change the locked primary configuration.
