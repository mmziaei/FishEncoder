| Configuration | Sequential init. | Replay | Emb. distill. | Image Rank-1 (%) | mAP@5 (%) | Mean-score Rank-1 (%) |
|---|---|---|---|---:|---:|---:|
| Fresh + replay | No | Yes | No | **95.06 ± 1.30** | **92.07 ± 1.69** | **96.30 ± 1.10** |
| Fresh + replay + distillation | No | Yes | Yes | 94.67 ± 1.49 | 91.44 ± 2.08 | 95.71 ± 1.42 |
| Fresh current-session pool only | No | No | No | 91.35 ± 1.68 | 85.90 ± 2.16 | 93.38 ± 1.63 |
| Fresh joint all labelled images | No | All labelled | No | 94.78 ± 1.28 | 91.36 ± 1.53 | 96.07 ± 1.11 |
