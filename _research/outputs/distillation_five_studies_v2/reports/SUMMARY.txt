# Five-study comparison

Values are equally averaged over six forward pairs within each seed/fold, then over three seeds within each fold. The displayed SD is the sample SD of five seed-averaged fold means. Differences are percentage points (pp). Nominal 95% intervals use five fold-paired differences; training folds overlap and exploratory comparisons are not multiplicity-adjusted. A higher observed test mean is descriptive, not a test-based configuration-selection rule. All checkpoints use the native selection policy. Previously inspected test data remain retrospective follow-up evidence. Future elapsed-day gaps are evaluation labels; source session and gap are confounded. Studies may reuse identical checkpoints: study 5 shares its S04 models with study 4, so procedure rows are not independent training replications. PENDING means no complete result exists.

## validation: validation

| Study | Status | mAP@5 (%) | Image Rank-1 (%) | Mean-score Rank-1 (%) | mAP difference vs replay (pp) | Observed outcome |
|---|---|---:|---:|---:|---:|---|
| Fresh + replay (archived) | COMPLETE | 94.524 � 1.255 | 96.717 � 0.886 | 97.479 � 0.581 | +0.000 | reference |
| Original embedding KD (archived) | COMPLETE | 94.142 � 1.561 | 96.487 � 1.041 | 97.495 � 0.836 | -0.382 | lower observed mean |
| Decaying embedding KD | COMPLETE | 94.358 � 1.388 | 96.688 � 0.831 | 97.443 � 0.732 | -0.165 | lower observed mean |
| Reliability-weighted decaying KD | COMPLETE | 94.343 � 1.623 | 96.722 � 0.942 | 97.566 � 0.846 | -0.180 | lower observed mean |
| Age- and reliability-weighted decaying KD | COMPLETE | 94.386 � 1.681 | 96.776 � 1.041 | 97.602 � 0.855 | -0.137 | lower observed mean |

## validation: train_validation

| Study | Status | mAP@5 (%) | Image Rank-1 (%) | Mean-score Rank-1 (%) | mAP difference vs replay (pp) | Observed outcome |
|---|---|---:|---:|---:|---:|---|
| Fresh + replay (archived) | COMPLETE | 92.065 � 1.688 | 95.058 � 1.298 | 96.299 � 1.095 | +0.000 | reference |
| Original embedding KD (archived) | COMPLETE | 91.436 � 2.080 | 94.667 � 1.495 | 95.708 � 1.423 | -0.629 | lower observed mean |
| Decaying embedding KD | COMPLETE | 91.995 � 1.923 | 95.161 � 1.214 | 96.441 � 0.899 | -0.070 | lower observed mean |
| Reliability-weighted decaying KD | COMPLETE | 91.855 � 2.071 | 94.988 � 1.437 | 95.975 � 1.081 | -0.211 | lower observed mean |
| Age- and reliability-weighted decaying KD | COMPLETE | 91.906 � 2.125 | 95.031 � 1.470 | 96.064 � 1.203 | -0.159 | lower observed mean |

## test: full_test

| Study | Status | mAP@5 (%) | Image Rank-1 (%) | Mean-score Rank-1 (%) | mAP difference vs replay (pp) | Observed outcome |
|---|---|---:|---:|---:|---:|---|
| Fresh + replay (archived) | COMPLETE | 91.688 � 1.627 | 94.843 � 1.173 | 96.083 � 1.042 | +0.000 | reference |
| Original embedding KD (archived) | COMPLETE | 91.207 � 1.599 | 94.656 � 1.130 | 95.868 � 1.042 | -0.481 | lower observed mean |
| Decaying embedding KD | COMPLETE | 91.517 � 1.811 | 94.913 � 1.182 | 96.243 � 0.996 | -0.171 | lower observed mean |
| Reliability-weighted decaying KD | COMPLETE | 91.832 � 1.887 | 95.181 � 1.269 | 96.564 � 1.277 | +0.144 | higher observed mean |
| Age- and reliability-weighted decaying KD | COMPLETE | 91.748 � 1.752 | 95.214 � 1.175 | 96.528 � 1.337 | +0.060 | higher observed mean |

