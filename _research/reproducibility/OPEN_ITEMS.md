# Open items before a final release

The supplied evidence was sufficient to reconstruct the principal numerical comparisons,
but not to certify every reported component or execute the entire original GPU pipeline.

| Priority | Missing or unresolved | Action |
| --- | --- | --- |
| Intentionally excluded | Original single-seed six-way CST ablation (Supplementary S3) | Historical numerical archive excluded by author decision. Original dependent implementations retained; no claim to independently reproduce S3. |
| Postponed | Detector S13 | Separate detector addendum is outside this package. The saved split is image-level (425/75); final manuscript/R2R must not claim identity-disjoint detector validation. The 71 rejection records are not included. |
| Required | Qualitative S14 | Retrieve final `FigS_PST_CST_retrieval_examples.png` and exact seven selected rows. V7 row index has 133 entries; it does not identify the final selected seven. |
| Required | V9 margin diagnostic | Review the 19 out-of-bound PST evaluations. All 90 CST records reproduce exactly. Preserve provisional warnings; if adopting the retrospective values, explicitly disclose differences from archived PST and ensure the final selected qualitative cases are valid. |
| Required for historical source provenance | `run_reviewer_three_seeds.py` | Older executed SHA-256 `4dc6c784323bd04589d2e4575c1203dc03125da1ee4b78098af324c648e9797b`. Current SHA-256 `5632a276675f4e92f0549b408f7726856eab69123a9b44b290f478f1caa94985`. Preserve both versions separately if found; do not overwrite current driver, which later studies depend on. |
| Required for figure reproduction | Grad-CAM/guided backpropagation and PST learning curves | Recover original visualization code, selected checkpoint and input references. Original figures are available from the manuscript ZIP under `docs/legacy/figures/`; exact latest versions not verified. |
| Required for exact figure bytes | S11 checkpoint sensitivity plot | Two archived files not collected: `temporal_map5_vs_epoch.png`, `temporal_map5_vs_epoch.svg`. Underlying 2,836 evaluation records and tables present. |
| Required for full training/inference rerun | Raw data and model checkpoints | Use the original cluster data/outputs or transfer selected model weights separately. Checkpoint inventory is included; no checkpoint bytes are in this package. |
| Required for upstream runtime checks | ResNet Git checkout and pretrained weights | Restore actual clean Git checkout including `.git`, at commit `3da7e6f03164a92e696cb6da059b1cd771b0346d`. Original weights SHA-256 `19c8e3572231adff6824a2da93fd67b5986919a2e65f8b6007eab4edee220097`. Snapshot contains verified files but not Git metadata. |
| Required for full encoder reuse provenance | Earlier `V5CT_V02FAUG` project and encoder ablation source archive | Recover original `encoder_ablation_causal_saturation_aware_v2 (copy 1)(1).zip` if available, and referenced historical checkpoints if the training/audit runner requires them. |
| Optional archival completeness | Original standalone result ZIPs and complete training histories | Existing archives and all checkpoint paths are listed in `collection/`; not needed to regenerate the available summary tables. |
| Required for full GPU certification | Historical CUDA/PyTorch/timm/NumPy/OpenCV environment | Recover environment export and pretrained cache; run native GPU smoke tests against a separate destination, without modifying original outputs. |

## V9 diagnostic note

The common-runtime adopted CST results are intact. The original CST error counts
(1,397 = 626 + 391 + 380) are exactly reproduced. The Figure 6 median paired differences
match the manuscript rounding. The matched PST comparison nevertheless contains 19
out-of-bound evaluations (71 bounded; 90 total). Mean pair-level mAP@5 drift ranges
from -0.0383 to +0.0885 percentage points. The existing diagnostic review marker is
not an error that can be cleared by repackaging. No selection, training or archived
prediction has been changed.
