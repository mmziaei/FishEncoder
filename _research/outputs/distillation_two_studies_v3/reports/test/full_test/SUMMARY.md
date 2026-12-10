# test: full_test

| Study | Status | mAP@5 (%) | Image Rank-1 (%) | Mean-score Rank-1 (%) | mAP difference vs replay (pp) | Observed outcome |
|---|---|---:|---:|---:|---:|---|
| Fresh + replay (reused) | COMPLETE | 91.688 � 1.627 | 94.843 � 1.173 | 96.083 � 1.042 | +0.000 | reference |
| Original embedding KD (reused) | COMPLETE | 91.207 � 1.599 | 94.656 � 1.130 | 95.868 � 1.042 | -0.481 | lower observed mean |
| Decaying embedding KD | COMPLETE | 91.517 � 1.811 | 94.913 � 1.182 | 96.243 � 0.996 | -0.171 | lower observed mean |
| Reliability-weighted decaying KD | COMPLETE | 91.832 � 1.887 | 95.181 � 1.269 | 96.564 � 1.277 | +0.144 | higher observed mean |
| Reliability + replay-age decaying KD | COMPLETE | 91.748 � 1.752 | 95.214 � 1.175 | 96.528 � 1.337 | +0.060 | higher observed mean |
| Cross-session reliability KD | COMPLETE | 91.346 � 2.335 | 94.798 � 1.582 | 95.956 � 1.665 | -0.342 | lower observed mean |
| Lower-strength decaying KD (0.06) | COMPLETE | 91.681 � 1.964 | 95.106 � 1.234 | 96.278 � 1.223 | -0.007 | lower observed mean |

Values are equally averaged over six forward pairs within each seed/fold, then over three seeds within each fold. The displayed SD is the sample SD of five seed-averaged fold means. Differences are percentage points (pp). Nominal 95% intervals use five fold-paired differences; training folds overlap and exploratory comparisons are not multiplicity-adjusted. A higher observed test mean is descriptive, not a test-based configuration-selection rule. All checkpoints use the native selection policy. Previously inspected test data remain retrospective follow-up evidence. Future elapsed-day gaps are evaluation labels; source session and gap are confounded. Studies may reuse identical checkpoints: old study 5 shares its S04 models with old study 4. Both new studies are exploratory. PENDING means no complete result exists.
