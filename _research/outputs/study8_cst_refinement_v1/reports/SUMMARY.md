# Study 8: strict temporal validation

Strict validation identities are used as both query and gallery identities. Each score averages the six forward pairs within seed/fold, then the three seeds within fold. SD is across five seed-averaged fold means. Differences are percentage points. Nominal paired 95% t intervals use five fold differences; training folds overlap and these exploratory intervals are not independent biological replication or corrected for multiple comparisons. Same-session checkpoint selection and retrospective temporal validation remain unchanged. No test inference or test performance rows are used. The full dataset manifest is hashed only to verify archived data integrity.

| Method | mAP@5 (%) | Image Rank-1 (%) | Mean-score Rank-1 (%) |
|---|---:|---:|---:|
| Replay only (archived) | 94.524 � 1.255 | 96.717 � 0.886 | 97.479 � 0.581 |
| Study 7: KD 0.06; decay to epoch 50 (archived) | 94.596 � 1.478 | 96.759 � 1.096 | 97.620 � 1.028 |
| KD 0.04; decay to epoch 50 | 94.323 � 1.288 | 96.509 � 0.872 | 97.354 � 0.524 |
| KD 0.06; decay to epoch 30 | 94.665 � 1.568 | 96.963 � 0.986 | 97.782 � 0.852 |
| KD 0.06 on replay; active-sample mean | 94.663 � 1.211 | 96.930 � 0.814 | 97.764 � 0.592 |

All three new candidates are complete. Review the paired contrasts and each fold/seed/pair before choosing a method.
No test comparison has been run or unlocked.

Replay-only KD is normalized by replay count. KD gradients are zero for current embedding entries; shared parameters and batch normalization still couple samples.
The all-image candidates preserve native loss arithmetic. None changes the rolling teacher, replay data, architecture, task loss or checkpoint rule.
