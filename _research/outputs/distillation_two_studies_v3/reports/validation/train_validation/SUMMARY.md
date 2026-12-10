# validation: train_validation

| Study | Status | mAP@5 (%) | Image Rank-1 (%) | Mean-score Rank-1 (%) | mAP difference vs replay (pp) | Observed outcome |
|---|---|---:|---:|---:|---:|---|
| Fresh + replay (reused) | COMPLETE | 92.065 � 1.688 | 95.058 � 1.298 | 96.299 � 1.095 | +0.000 | reference |
| Original embedding KD (reused) | COMPLETE | 91.436 � 2.080 | 94.667 � 1.495 | 95.708 � 1.423 | -0.629 | lower observed mean |
| Decaying embedding KD | COMPLETE | 91.995 � 1.923 | 95.161 � 1.214 | 96.441 � 0.899 | -0.070 | lower observed mean |
| Reliability-weighted decaying KD | COMPLETE | 91.855 � 2.071 | 94.988 � 1.437 | 95.975 � 1.081 | -0.211 | lower observed mean |
| Reliability + replay-age decaying KD | COMPLETE | 91.906 � 2.125 | 95.031 � 1.470 | 96.064 � 1.203 | -0.159 | lower observed mean |
| Cross-session reliability KD | COMPLETE | 91.799 � 2.204 | 95.040 � 1.724 | 96.567 � 1.234 | -0.266 | lower observed mean |
| Lower-strength decaying KD (0.06) | COMPLETE | 92.313 � 1.700 | 95.405 � 1.331 | 96.584 � 1.295 | +0.248 | higher observed mean |

Values are equally averaged over six forward pairs within each seed/fold, then over three seeds within each fold. The displayed SD is the sample SD of five seed-averaged fold means. Differences are percentage points (pp). Nominal 95% intervals use five fold-paired differences; training folds overlap and exploratory comparisons are not multiplicity-adjusted. A higher observed test mean is descriptive, not a test-based configuration-selection rule. All checkpoints use the native selection policy. Previously inspected test data remain retrospective follow-up evidence. Future elapsed-day gaps are evaluation labels; source session and gap are confounded. Studies may reuse identical checkpoints: old study 5 shares its S04 models with old study 4. Both new studies are exploratory. PENDING means no complete result exists.
