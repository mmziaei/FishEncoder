# Seven-study comparison

Values are equally averaged over six forward pairs within each seed/fold, then over three seeds within each fold. The displayed SD is the sample SD of five seed-averaged fold means. Differences are percentage points (pp). Nominal 95% intervals use five fold-paired differences; training folds overlap and exploratory comparisons are not multiplicity-adjusted. A higher observed test mean is descriptive, not a test-based configuration-selection rule. All checkpoints use the native selection policy. Previously inspected test data remain retrospective follow-up evidence. Future elapsed-day gaps are evaluation labels; source session and gap are confounded. Studies may reuse identical checkpoints: old study 5 shares its S04 models with old study 4. Both new studies are exploratory. PENDING means no complete result exists.

## validation: validation

| Study | Status | mAP@5 (%) | Image Rank-1 (%) | Mean-score Rank-1 (%) | mAP difference vs replay (pp) | Observed outcome |
|---|---|---:|---:|---:|---:|---|
| Fresh + replay (reused) | COMPLETE | 94.524 � 1.255 | 96.717 � 0.886 | 97.479 � 0.581 | +0.000 | reference |
| Original embedding KD (reused) | COMPLETE | 94.142 � 1.561 | 96.487 � 1.041 | 97.495 � 0.836 | -0.382 | lower observed mean |
| Decaying embedding KD | COMPLETE | 94.358 � 1.388 | 96.688 � 0.831 | 97.443 � 0.732 | -0.165 | lower observed mean |
| Reliability-weighted decaying KD | COMPLETE | 94.343 � 1.623 | 96.722 � 0.942 | 97.566 � 0.846 | -0.180 | lower observed mean |
| Reliability + replay-age decaying KD | COMPLETE | 94.386 � 1.681 | 96.776 � 1.041 | 97.602 � 0.855 | -0.137 | lower observed mean |
| Cross-session reliability KD | COMPLETE | 94.272 � 1.834 | 96.608 � 1.326 | 97.763 � 1.233 | -0.252 | lower observed mean |
| Lower-strength decaying KD (0.06) | COMPLETE | 94.596 � 1.478 | 96.759 � 1.096 | 97.620 � 1.028 | +0.072 | higher observed mean |

### Locked selected policies

| Study | Status | mAP@5 (%) | Image Rank-1 (%) | Mean-score Rank-1 (%) | mAP difference vs replay (pp) | Observed outcome |
|---|---|---:|---:|---:|---:|---|
| Fresh + replay (reused) | COMPLETE | 94.524 � 1.255 | 96.717 � 0.886 | 97.479 � 0.581 | +0.000 | reference |
| Expanded validation-selected KD | COMPLETE | 94.847 � 1.454 | 97.052 � 0.843 | 97.799 � 0.637 | +0.324 | higher observed mean |
| Expanded validation-selected replay or KD | COMPLETE | 94.900 � 1.452 | 97.131 � 0.842 | 97.817 � 0.634 | +0.377 | higher observed mean |
| Previous locked KD policy | COMPLETE | 94.672 � 1.494 | 96.973 � 0.855 | 97.817 � 0.694 | +0.148 | higher observed mean |
| Previous locked unrestricted policy | COMPLETE | 94.808 � 1.481 | 97.095 � 0.843 | 97.925 � 0.616 | +0.285 | higher observed mean |

## validation: train_validation

| Study | Status | mAP@5 (%) | Image Rank-1 (%) | Mean-score Rank-1 (%) | mAP difference vs replay (pp) | Observed outcome |
|---|---|---:|---:|---:|---:|---|
| Fresh + replay (reused) | COMPLETE | 92.065 � 1.688 | 95.058 � 1.298 | 96.299 � 1.095 | +0.000 | reference |
| Original embedding KD (reused) | COMPLETE | 91.436 � 2.080 | 94.667 � 1.495 | 95.708 � 1.423 | -0.629 | lower observed mean |
| Decaying embedding KD | COMPLETE | 91.995 � 1.923 | 95.161 � 1.214 | 96.441 � 0.899 | -0.070 | lower observed mean |
| Reliability-weighted decaying KD | COMPLETE | 91.855 � 2.071 | 94.988 � 1.437 | 95.975 � 1.081 | -0.211 | lower observed mean |
| Reliability + replay-age decaying KD | COMPLETE | 91.906 � 2.125 | 95.031 � 1.470 | 96.064 � 1.203 | -0.159 | lower observed mean |
| Cross-session reliability KD | COMPLETE | 91.799 � 2.204 | 95.040 � 1.724 | 96.567 � 1.234 | -0.266 | lower observed mean |
| Lower-strength decaying KD (0.06) | COMPLETE | 92.313 � 1.700 | 95.405 � 1.331 | 96.584 � 1.295 | +0.248 | higher observed mean |

### Locked selected policies

| Study | Status | mAP@5 (%) | Image Rank-1 (%) | Mean-score Rank-1 (%) | mAP difference vs replay (pp) | Observed outcome |
|---|---|---:|---:|---:|---:|---|
| Fresh + replay (reused) | COMPLETE | 92.065 � 1.688 | 95.058 � 1.298 | 96.299 � 1.095 | +0.000 | reference |
| Expanded validation-selected KD | COMPLETE | 92.653 � 1.881 | 95.618 � 1.286 | 96.674 � 1.053 | +0.587 | higher observed mean |
| Expanded validation-selected replay or KD | COMPLETE | 92.638 � 1.873 | 95.633 � 1.295 | 96.710 � 1.079 | +0.572 | higher observed mean |
| Previous locked KD policy | COMPLETE | 92.207 � 1.968 | 95.267 � 1.363 | 96.262 � 1.060 | +0.142 | higher observed mean |
| Previous locked unrestricted policy | COMPLETE | 92.304 � 2.020 | 95.332 � 1.414 | 96.405 � 1.174 | +0.239 | higher observed mean |

## test: full_test

| Study | Status | mAP@5 (%) | Image Rank-1 (%) | Mean-score Rank-1 (%) | mAP difference vs replay (pp) | Observed outcome |
|---|---|---:|---:|---:|---:|---|
| Fresh + replay (reused) | COMPLETE | 91.688 � 1.627 | 94.843 � 1.173 | 96.083 � 1.042 | +0.000 | reference |
| Original embedding KD (reused) | COMPLETE | 91.207 � 1.599 | 94.656 � 1.130 | 95.868 � 1.042 | -0.481 | lower observed mean |
| Decaying embedding KD | COMPLETE | 91.517 � 1.811 | 94.913 � 1.182 | 96.243 � 0.996 | -0.171 | lower observed mean |
| Reliability-weighted decaying KD | COMPLETE | 91.832 � 1.887 | 95.181 � 1.269 | 96.564 � 1.277 | +0.144 | higher observed mean |
| Reliability + replay-age decaying KD | COMPLETE | 91.748 � 1.752 | 95.214 � 1.175 | 96.528 � 1.337 | +0.060 | higher observed mean |
| Cross-session reliability KD | COMPLETE | 91.346 � 2.335 | 94.798 � 1.582 | 95.956 � 1.665 | -0.342 | lower observed mean |
| Lower-strength decaying KD (0.06) | COMPLETE | 91.681 � 1.964 | 95.106 � 1.234 | 96.278 � 1.223 | -0.007 | lower observed mean |

### Locked selected policies

| Study | Status | mAP@5 (%) | Image Rank-1 (%) | Mean-score Rank-1 (%) | mAP difference vs replay (pp) | Observed outcome |
|---|---|---:|---:|---:|---:|---|
| Fresh + replay (reused) | COMPLETE | 91.688 � 1.627 | 94.843 � 1.173 | 96.083 � 1.042 | +0.000 | reference |
| Expanded validation-selected KD | COMPLETE | 92.083 � 1.778 | 95.393 � 1.145 | 96.816 � 0.951 | +0.395 | higher observed mean |
| Expanded validation-selected replay or KD | COMPLETE | 92.058 � 1.808 | 95.361 � 1.191 | 96.601 � 1.203 | +0.370 | higher observed mean |
| Previous locked KD policy | COMPLETE | 91.753 � 1.762 | 95.300 � 1.117 | 96.654 � 1.222 | +0.065 | higher observed mean |
| Previous locked unrestricted policy | COMPLETE | 91.822 � 1.675 | 95.228 � 1.204 | 96.528 � 1.358 | +0.134 | higher observed mean |

