| Configuration | Sequential init. | Replay | Emb. distill. | Image Rank-1 (%) | mAP@5 (%) | Mean-score Rank-1 (%) |
|---|---|---|---|---:|---:|---:|
| Fresh + replay | No | Yes | No | **96.72 ± 0.89** | **94.52 ± 1.25** | 97.48 ± 0.58 |
| Fresh + replay + distillation | No | Yes | Yes | 96.49 ± 1.04 | 94.14 ± 1.56 | **97.50 ± 0.84** |
| Fresh current-session pool only | No | No | No | 93.80 ± 1.45 | 89.59 ± 2.03 | 95.22 ± 1.39 |
| Fresh joint all labelled images | No | All labelled | No | 96.22 ± 1.24 | 93.64 ± 1.56 | 97.19 ± 0.92 |
