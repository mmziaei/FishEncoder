# External ReID comparison

Official Luo BoT architecture and losses, adapted to the native fish training budget, transforms, validation and retrieval. K4 uses the upstream number of instances; K2 matches FishEncoder. No center loss or reranking, as in the upstream softmax_triplet recipe. S8 uses the official ResNet through layer2; S16 retains layer4 with last_stride=1. These controls do not isolate stride from depth or pretraining. PST and replay have different historical native schedules; comparisons within each regime are matched. All candidate comparisons are descriptive and predeclared; the manuscript replay-restricted KD reference was not Study 8's validation winner. Nominal paired fold t intervals average seeds and pairs before uncertainty; overlapping folds and recording sessions limit independence. Previously observed results are retrospective.

All values are mAP@5 percent, mean � sample SD across five folds (three seeds averaged within fold).

## PST_all10

| Regime / method | H1 | H2 | H3 | H4 | Horizon-balanced | Pair mean |
|---|---:|---:|---:|---:|---:|---:|
| pst / bot_resnet50_k2 | 49.80 � 0.97 | 30.32 � 2.00 | 16.04 � 2.46 | 9.45 � 1.87 | 26.40 � 1.72 | 33.17 � 1.55 |
| pst / bot_resnet50_k4 | 58.67 � 2.14 | 36.88 � 2.19 | 19.01 � 2.82 | 10.01 � 1.03 | 31.14 � 1.41 | 39.34 � 1.74 |
| pst / fishencoder_pst | 96.65 � 0.61 | 86.20 � 1.53 | 60.86 � 3.65 | 42.78 � 2.77 | 71.62 � 1.89 | 80.97 � 1.55 |
| pst / resnet50_s16_proto | 20.79 � 1.23 | 10.87 � 0.51 | 5.42 � 0.65 | 3.16 � 0.47 | 10.06 � 0.45 | 12.98 � 0.60 |
| pst / resnet50_s8_matched | 82.36 � 1.41 | 59.51 � 1.57 | 33.53 � 2.14 | 21.67 � 1.91 | 49.27 � 1.31 | 59.67 � 1.45 |

## matched6

| Regime / method | H1 | H2 | H3 | H4 | Horizon-balanced | Pair mean |
|---|---:|---:|---:|---:|---:|---:|
| control / fishencoder_fresh_only | 96.56 � 1.12 | 80.46 � 3.04 | 62.06 � 5.85 |  | 79.69 � 3.16 | 85.44 � 2.39 |
| control / fishencoder_joint_all | 98.21 � 0.63 | 87.88 � 3.77 | 72.16 � 7.06 |  | 86.08 � 3.72 | 90.42 � 2.64 |
| pst / bot_resnet50_k2 | 52.05 � 1.40 | 25.80 � 2.23 | 16.94 � 2.43 |  | 31.60 � 1.70 | 37.45 � 1.60 |
| pst / bot_resnet50_k4 | 62.20 � 2.40 | 32.97 � 3.46 | 20.39 � 3.79 |  | 38.52 � 3.02 | 45.49 � 2.78 |
| pst / fishencoder_pst | 97.34 � 0.68 | 83.46 � 1.96 | 65.09 � 6.04 |  | 81.97 � 2.82 | 87.34 � 1.92 |
| pst / resnet50_s16_proto | 21.64 � 1.16 | 8.31 � 0.35 | 5.68 � 1.00 |  | 11.88 � 0.67 | 14.53 � 0.75 |
| pst / resnet50_s8_matched | 84.14 � 1.61 | 53.30 � 2.35 | 35.12 � 3.93 |  | 57.52 � 2.46 | 65.69 � 2.08 |
| replay / bot_resnet50_k2 | 82.24 � 2.63 | 51.80 � 4.32 | 30.86 � 5.12 |  | 54.96 � 3.94 | 63.53 � 3.51 |
| replay / bot_resnet50_k4 | 85.67 � 2.60 | 57.02 � 4.32 | 34.85 � 4.97 |  | 59.18 � 3.76 | 67.65 � 3.43 |
| replay / fishencoder_replay | 98.77 � 0.54 | 89.91 � 2.25 | 73.94 � 5.01 |  | 87.54 � 2.38 | 91.68 � 1.63 |
| replay / fishencoder_replay_restricted_kd | 98.71 � 0.43 | 90.08 � 1.79 | 74.74 � 3.89 |  | 87.84 � 1.91 | 91.84 � 1.30 |
| replay / fishencoder_validation_winner_kd | 98.51 � 0.58 | 89.71 � 2.61 | 74.22 � 5.67 |  | 87.48 � 2.85 | 91.53 � 1.98 |
| replay / resnet50_s16_proto | 39.05 � 1.81 | 16.57 � 1.98 | 8.82 � 1.12 |  | 21.48 � 1.46 | 26.52 � 1.59 |
| replay / resnet50_s8_matched | 87.84 � 1.39 | 60.96 � 2.37 | 43.05 � 3.12 |  | 63.95 � 2.09 | 71.41 � 1.81 |

