---
tags:
- computer-vision
- animal-reidentification
- fish
- pytorch
---

# FishEncoder: longitudinal rainbow trout re-identification

**Publication package prepared from the already trained original experiments.** No new training, checkpoint selection or changes to the scientific implementation are required to use the public entry points. This starter archive includes the code, frozen model catalogue and reported numerical results; **checkpoint and ROI image bytes must be collected separately** before image-based reevaluation. See [release limitations](#scope-and-limitations).

## Start here

| File | Purpose |
|---|---|
| `PST.py` | Per-session training (PST) experiment: reproduce archived reports or evaluate existing PST models |
| `CST.py` | All nine manuscript-facing CST validation configurations; adopted CST and matched controls on held-out test queries |
| `reproduce_results.py` | Rebuild all available numerical tables from archived evidence, without models or GPU |
| `prepare_models.py` | Plan, collect and verify existing checkpoints and optional exact ROI dataset |
| `automatic_frame_control.py` | Optional continuous-video OBB + eye + FishEncoder known-set control; uses existing weights |
| `experiments/` | Encoder ablation, external baselines, checkpoint sensitivity and the separate video control |
| `models/` | Organized checkpoint folders and original source-to-destination catalogue |
| `results/` | Archived manuscript-facing tables, with provisional or omitted items explicitly marked |
| `data/` | Exact ROI manifest, frozen identity roles and expected layout |
| `_research/` | Preserved original implementation, historical runners, locks and evidence; not the public entry points |

## 1. Reproduce the archived results (CPU, no checkpoint files needed)

From the repository root, using an existing compatible Python environment:

```bash
pip install -r requirements-reporting.txt
python reproduce_results.py --out results_regenerated
python CST.py --mode report --out runs/cst_report
python PST.py --mode report --out runs/pst_report
python -m unittest discover -s tests -v
```

The full report verifies 1,210 collected evidence files and 36 numerical anchors. It regenerates the available CSV/JSON reports. It does **not** make new predictions or claim to independently rerun training. `results/` is the frozen copy of the organized archived results. New runs must use fresh output directories. PST/CST and the original supporting experiment entry points default to reporting, not training. The optional automatic video-control launcher requires explicit input paths. Use `--mode plan` to enumerate the frozen checkpoint jobs without loading models.

## 2. Collect the original models (author only)

Run on the machine containing the original trained checkpoints. Keep the original project unchanged. The following commands plan and then collect all nine CST candidates plus the main PST/controls.

```bash
OLD="$HOME/PycharmProjects/Fish_temporal_reidentification_rev2"
python prepare_models.py --profile cst
python prepare_models.py --profile cst --source-root "$OLD" --copy
python prepare_models.py --profile cst --check
```

For a smaller first validation, add `--seed 42 --fold 1` to the collection and verification commands. No new models are generated. Collection uses exact original source paths, expected sizes and original checkpoint hashes, or hashes extracted from verified original completion markers. Each copy is hashed before it becomes visible. Existing matching copies are reused; conflicting files are refused. A partially completed copy can be resumed with the same command. Do not copy model directories manually or rename files independently of the manifest.

| Profile | Physical weight/snapshot files | Approximate size |
|---|---:|---:|
| `main` | 240 | 30.59 GiB |
| `cst` (main + all nine CST) | 540 | 68.83 GiB |
| `encoder` (main + other encoder candidates) | 660 | 84.21 GiB |
| `external` (main + external baselines) | 660 | 59.45 GiB |
| `plateau` (optional diagnostic only) | 724 | 7.54 GiB |
| `all` | 2,104 | 158.84 GiB |

These are inventory-based estimates, excluding small markers, code/results and images. Profiles share files; collecting `all` after a smaller profile reuses matching existing copies. The 405 logical CST model entries correspond to 390 distinct weight files, because 15 first-transition checkpoints are deliberately shared. The catalogue also reuses main checkpoints across experiments rather than making unnecessary duplicates. `models/manifest.csv` maps every logical model entry to its canonical path, seed, fold, stage and epoch. `models/checkpoint_files.csv` maps each physical file back to the original project. `models/model_index.json` is the hash-locked machine-readable source of truth.

If dataset redistribution is permitted, copy the exact original pre-extracted ROIs too:

```bash
python prepare_models.py --profile cst --source-root "$OLD" --copy --copy-data
```

Otherwise, provide access to the matching dataset separately. `--data-root` can point at an existing dataset and no copy is required. Never change identity names, pool/support membership or image bytes.

## 3. Evaluate the existing trained models

Use the original CUDA environment where possible. The original reported training/evaluation environment used PyTorch 2.5.1+cu121, torchvision 0.20.1+cu121, timm 1.0.15, NumPy 2.4.6, Pillow 11.1.0, OpenCV 5.0.0, and an NVIDIA A100 80GB PCIe. `requirements.txt` and `requirements-revision.txt` list dependencies, not an exact environment lock. On another GPU or package version the runner stops unless `--allow-runtime-difference` is explicitly supplied. This flag acknowledges a new evaluation environment; it does not promise equality to the archived results.

First run one small checkpoint-based validation from the original prepared images, after collecting seed 42/fold 1:

```bash
python CST.py --mode evaluate --phase validation \
  --variant kd06_replay_mean_decay50 --seed 42 --fold 1 --source S04 \
  --data-root "$OLD/data" --device cuda:0 --trust-checkpoints \
  --out runs/cst_smoke
```

Model construction uses the original modules with `pretrained=False`, then loads the verified trained state dictionary strictly. The entry points use the native image preprocessing, embeddings and retrieval metrics, not a new loss or model. They never instantiate an optimizer or choose a checkpoint from new metrics. They verify the original source files, collected evidence and all ROI hashes before inference, and verify model bytes, identity roles, checkpoint epoch and available config hashes before loading. Only use `--trust-checkpoints` for weights you trust: original PyTorch checkpoint files can contain pickle data. No initial pretrained weight download is needed for these evaluation entry points.

After collecting the complete `cst` profile, and passing the small evaluation:

```bash
python PST.py --mode evaluate --data-root "$OLD/data" --trust-checkpoints \
  --out runs/pst_test
python CST.py --mode evaluate --phase validation --variant all \
  --data-root "$OLD/data" --trust-checkpoints --out runs/cst_validation
python CST.py --mode evaluate --phase test --variant matched \
  --data-root "$OLD/data" --trust-checkpoints --out runs/cst_matched_test
```

If the ROIs are present in `data/`, omit `--data-root`. The model default is `models/`; use `--models-root` to point to a separately collected/downloaded model directory. Use `--mode plan` with the same arguments first to inspect the requested scope. `--seed`, `--fold`, `--source` and `--variant` permit smaller reevaluations. Validation is the nine reported candidates; `--phase test --variant all` means adopted CST plus replay-only, and `matched` includes PST, fresh-only and joint training too. The other seven CST candidates cannot be tested through this interface. The full planned forward rows are 150 PST, 810 CST validation, 450 matched test (90 per method). Output includes per-checkpoint records, aggregate metrics for complete grids, raw comparisons to archived values, environment information and a completion marker. Interrupted runs keep completed per-checkpoint records; rerun in a new destination (no automatic evaluation resume). Numerical drift is recorded, not silently replaced or suppressed.

## Optional: automatic frame-selection control

The separate continuous-video experiment supplied by the author is integrated
through `automatic_frame_control.py`. It uses the original trained OBB, eye
and native CST checkpoints, and the original multi-session ROI gallery. It is
not a new PST/CST variant, and its known-set membership metric is not exact
identity accuracy. See [the control instructions](experiments/frame_control/README.md)
for explicit input paths, read-only preflight, exact checkpoint verification,
original settings and reporting limitations. Its original implementation is
preserved verbatim alongside a narrowly adapted publication entry point.
The actual video, detector weights and scored control outputs are not supplied.

## 4. Scientific protocol

311 fish, five fixed identity-disjoint folds, seeds 42/123/2026. Dataset session names S03/S04/S05/S06/S07 correspond to manuscript S1/S2/S3/S4/S5 (days 0/29/59/101/122). Validation uses validation identities, while held-out testing queries the full 311-identity gallery. Five gallery and five query observations per identity; mAP@R=mAP@5 under this five-reference setup. Use the original files, including the disclosed repeated image content within individual sessions.

The adopted FishEncoder is `s8_mixstyle_gem_bn`: stride-8 ConvNeXt-Small, training-only MixStyle, bias-free projection, channel-wise GeM, BNNeck and L2-normalized 512-D descriptors. The original training uses Euclidean prototypical triplet loss. Adopted CST is `kd06_replay_mean_decay50`, with fresh student, frozen previous teacher, cumulative replay and replay-only mean cosine embedding distillation. Weight 0.06 for epochs 1-10, decaying to zero at epoch 50. All nine CST policies are registered in `CST.py`; the detailed original configuration parameters and trained model mappings are in `models/model_index.json`. The retrospectively restricted nine-candidate reporting decision is preserved; the original unrestricted selection record is not rewritten. The unreported tenth candidate has no public evaluation entry or requested checkpoint.

## 5. Hugging Face distribution checklist (author)

Use a private repository for the initial transfer. Upload this tree, including `_research/`, the complete catalogue, verified checkpoint folders and their completion markers. Provide the exact dataset bytes or an accessible separate dataset repository and instructions. The large files should be transferred as large-file assets using Hugging Face's supported client, rather than zipped into one huge archive. Do not upload transient runs, caches, personal absolute-path logs or manuscript drafts without review. If removing any hash-protected material, the existing verification contracts will fail; review and version such a change explicitly rather than silently deleting it. Verify the download in a fresh directory with `python reproduce_results.py`, `python prepare_models.py --profile cst --check`, and a small actual inference test. The original model/data/code redistribution rights and final repository identifier are author decisions. No third-party repository has been created or uploaded by this package.

## Scope and limitations

- This is a publication **candidate**, not a certified end-to-end rerun. The checkpoint catalogue and plans were verified against original inventory/locks/archived records; actual checkpoint and ROI bytes have not been transferred to the preparation environment. A real GPU test and verification of the collected weights/data are required before advertising fully working inference.
- Full native training drivers remain unchanged under `_research/`. Their historical path/runtime dependencies and selection locks are preserved, not certified portable. See `_research/docs/publication/NATIVE_EXECUTION.md` for the native training workflow. The public entry points intentionally use existing weights instead of retraining.
- The historical single-seed CST ablation numerical archive is intentionally excluded. The standalone ROI detector training/evidence component remains postponed; the separately supplied automatic frame control is now optional, with its trained detector inputs and original scored outputs still required. The final qualitative seven-case figure is missing, and the original margin diagnostic review-required marker remains. Its archived PST reevaluation drift must not be presented as exact reproduction. The principal numeric reports remain independently reproducible from the provided CSV evidence.
- Original unrestricted selection records and supporting development implementations remain for provenance and imports. The older historical reviewer-runner checksum differs from the currently available source; it is documented rather than reconstructed. The reference manuscript snapshots are not the final corrected submission. See `_research/reproducibility/OPEN_ITEMS.md` and `REPORT_MAPPING.md` for precise evidence gaps.
- The original code and third-party licenses, original identities and paths, dataset access, model redistribution and final supplementary-material correspondence require author review. No new license is asserted here. No new scientific result is claimed by this package.
