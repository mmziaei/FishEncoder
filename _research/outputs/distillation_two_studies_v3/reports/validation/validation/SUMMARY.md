# validation: validation

| Study | Status | mAP@5 (%) | Image Rank-1 (%) | Mean-score Rank-1 (%) | mAP difference vs replay (pp) | Observed outcome |
|---|---|---:|---:|---:|---:|---|
| Fresh + replay (reused) | COMPLETE | 94.524 � 1.255 | 96.717 � 0.886 | 97.479 � 0.581 | +0.000 | reference |
| Original embedding KD (reused) | COMPLETE | 94.142 � 1.561 | 96.487 � 1.041 | 97.495 � 0.836 | -0.382 | lower observed mean |
| Decaying embedding KD | COMPLETE | 94.358 � 1.388 | 96.688 � 0.831 | 97.443 � 0.732 | -0.165 | lower observed mean |
| Reliability-weighted decaying KD | COMPLETE | 94.343 � 1.623 | 96.722 � 0.942 | 97.566 � 0.846 | -0.180 | lower observed mean |
| Reliability + replay-age decaying KD | COMPLETE | 94.386 � 1.681 | 96.776 � 1.041 | 97.602 � 0.855 | -0.137 | lower observed mean |
| Cross-session reliability KD | COMPLETE | 94.272 � 1.834 | 96.608 � 1.326 | 97.763 � 1.233 | -0.252 | lower observed mean |
| Lower-strength decaying KD (0.06) | COMPLETE | 94.596 � 1.478 | 96.759 � 1.096 | 97.620 � 1.028 | +0.072 | higher observed mean |

Values are equally averaged over six forward pairs within each seed/fold, then over three seeds within each fold. The displayed SD is the sample SD of five seed-averaged fold means. Differences are percentage points (pp). Nominal 95% intervals use five fold-paired differences; training folds overlap and exploratory comparisons are not multiplicity-adjusted. A higher observed test mean is descriptive, not a test-based configuration-selection rule. All checkpoints use the native selection policy. Previously inspected test data remain retrospective follow-up evidence. Future elapsed-day gaps are evaluation labels; source session and gap are confounded. Studies may reuse identical checkpoints: old study 5 shares its S04 models with old study 4. Both new studies are exploratory. PENDING means no complete result exists.
