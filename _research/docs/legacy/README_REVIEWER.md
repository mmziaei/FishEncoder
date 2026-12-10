# Reviewer revision: three-seed PST and CST experiments

## Start here (PyCharm, no terminal commands needed)

1. Extract this ZIP into a **new** directory, not over the existing manuscript project. Open the extracted `FishEncoder_temporal_training` as your PyCharm project. Keep your original trained models and reports unchanged.
2. In `run_reviewer_three_seeds.py`, set `DATA_ROOT` to the existing five-session dataset. The default uses local `data/` if S03 exists; otherwise it points to `C:\Users\matlab\Desktop\Madi\train_support_pool_all_311_AUG`. Do not copy/delete extra pool images just to force equal counts. Each identity must have five support images and at least five pool images. The original training loader uses all eligible current images, whereas enrollment uses the first five sorted images.
3. Select your original CUDA-enabled Python interpreter (e.g. CUDA13). The package retains the uploaded `requirements.txt`. Use the same installed library versions for all three seeds. Model initialization may need the pretrained timm weights already cached or downloaded.
4. Right-click `run_reviewer_three_seeds.py` and run it. Recommended first set `MODE = 'audit'` to check the actual local GPU path without training. `MODE = 'plan'` only prints the job counts and checks the reference roles; no GPU/data required. `MODE = 'train_validate'` (default) automatically runs the mandatory preflight and then all training and validation. `MODE = 'test'` is a separate phase, permitted only after successful training, evaluation and configuration locking.
5. After the audit passes, change **only MODE** to `train_validate`. After completion, examine both validation tables and `selection_lock.json`, then change **only MODE** to `test` for the locked test evaluation. Do not modify the selection JSON or choose a different rule after viewing results.

```python
SEEDS = (42, 123, 2026)
FOLDS = (1, 2, 3, 4, 5)
FAST_S8 = True
TRAIN_WORKERS = 4
EVAL_WORKERS = 0
CACHE_EVAL_GIB = 3.0
MODE = 'train_validate'
```

If the stride-8 audit fails, do not bypass it. Set `FAST_S8 = False` **and use a fresh OUT directory** before starting the full experiment. This preserves full original execution, rather than treating NaN or mismatched gradients as equivalence. A successful sampled audit is not a proof of bitwise-identical full training trajectories. If the evaluation-cache audit fails, set `CACHE_EVAL_GIB = 0` in a new output directory. No training augmentation is cached. The GPU, software, dataset byte hashes and source settings are recorded and checked on restart. Changing settings other than MODE requires a new OUT directory; do not mix runs performed under different protocols. The source code cannot be changed mid-run. Interrupted runs without completion markers are preserved in renamed folders and retrained; fully completed jobs are reused only after checking their checkpoint hashes and settings. This is job-level resume, not epoch-level resume. Avoid running two instances against the same OUT.

## Design and scope

- Three **new matched** training seeds (42, 123, 2026), all with the original five identity folds recovered from the manuscript archives. The seed-specific PST S03 teacher is trained anew. No old seed-42 test numbers are pooled into the new results.
- PST: four Table S2 candidates (`orig_gap`, `orig_gem_bn`, `s8_gem_bn`, `s8_mixstyle_gem_bn`); four source sessions S03–S06, ten forward pairs per fold. Optional fusion variants (`INCLUDE_FUSION_VARIANTS = True`) add 120 PST jobs. The first two candidates genuinely use stride-16 features, so they are NOT shortened.
- CST: six original embedding-only ablation configurations and two controls (`fresh_only`, `joint_all`); three adaptation stages S04–S06, six forward pairs per fold. Fresh-only uses the current pool; joint uses all available pool+support images of training identities from the sessions seen so far. Both controls use the archived CST schedule. Joint intentionally has greater labelled-data access, and is not a fixed-replay method. Replay contains original identity labels and the first four sorted pool images per earlier session/identity; replay manifests are checked against this plan.
- Default `CST_ENCODER_POLICY = 'validation_selected'`: architecture is chosen independently in each outer fold from strict temporal validation scores averaged over the three seeds and ten pairs. CST uses that same architecture consistently for all eight methods in the fold. If S8+MixStyle wins, the original CST model class is retained. If another encoder wins, this is a revised validation-selected pipeline; the CST table is conditional on the fold-selected encoder and must not be labelled an exact fixed-S8 reproduction. The actual teacher is checked for strict load and embedding agreement. If preserving the original S8 for all CST runs is essential, set `CST_ENCODER_POLICY = 'fixed_s8'` **before starting a separately named experiment**, and describe it as a conditional fixed-encoder study, not independent whole-pipeline architecture selection. The PST matched comparator then uses the same encoder as CST.
- The strict validation-only gallery (62/63 held-out validation identities) is the **primary** configuration selection. Train+validation gallery (248/249 identities) is sensitivity analysis. Same-session checkpoint selection remains unchanged, using train+validation gallery and validation queries. Future validation sessions are used for offline configuration selection, never for within-run checkpoint selection, early stopping or gradients. It would be inaccurate to claim that all future-session observations were excluded from hyperparameter/configuration selection.
- Selection uses equal mean of all forward pairs in each seed/fold, then equal mean across the three seeds for that fold, with mAP@5 as primary. Exact ties use the predeclared order in the runner. Controls are reported separately and do not compete for the label "CST variant"; if a control outperforms selected CST, report it. The lock contains each fold's chosen encoder and CST variant, raw validation file hashes and completed checkpoint hashes.
- Test phase evaluates selected PST, selected CST, the original fresh+replay+distillation and replay-only candidates, and the two controls. It uses all 311 gallery identities and only outer-test queries. Other original ablation variants are evaluated on validation, not on new test queries unless selected. Selected-method rows are aliases of existing computed results, not duplicate inference. Final testing and prespecified same-session/plateau diagnostics are performed only after selection is locked. Historical use of these same outer-test identities in the submitted manuscript remains a limitation; this is a retrospective corrected protocol, not an independent new untouched dataset.
- External ResNet/re-ID baseline comparison is **deferred**. It remains a reviewer requirement; do not claim it is addressed by these internal controls.

### Training job counts (default)

| Study | Calculation | Training runs | Forward validation pairs per gallery |
|---|---|---:|---:|
| PST encoder ablation | 3 seeds × 5 folds × 4 variants × 4 source sessions | 240 | 600 |
| CST six-way | 3 × 5 × 6 × 3 adaptation stages | 270 | 540 |
| Two CST controls | 3 × 5 × 2 × 3 | 90 | 180 |
| Total | | 600 | 1,320 |

Both validation gallery scopes produce 2,640 retrieval evaluations. The model is not retrained per query session. This is a substantial experiment, not 60 extra CST runs. Budget substantial GPU time and disk (best weights alone may be roughly 80+ GB; actual size depends on architecture, and partial runs/snapshots can add more). To reduce disk, the final CST checkpoint is removed from each new completed job by default; the best and planned plateau snapshots are retained. Existing original outputs are not deleted.

## What was preserved

`reviewer_reference.json` contains the archived PST configurations (24 source/variant combinations), final manuscript CST configurations (six) and fixed original fold roles. It intentionally excludes old test performance from the selection rule. The actual archived PST settings used here are 300 epochs, minimum LR 1e-6, weight decay 5e-4, warm-up 10, patience 50 and both pool/support. CST uses 400 epochs, minimum LR 5e-6, weight decay 1e-4, warm-up 5, patience 50 and the original 3-epoch backbone freezing. Both use P=32/K=2, 512-D embeddings, 128-square input, prototype triplet margin 1.0 and initial LR 3e-4. CST distillation is cosine embedding loss only (weight 0 or 0.1), with no KL logits. MixStyle settings remain 0.5/0.3. Train CLAHE p=0.5; eval CLAHE p=1 with fixed clip limit 1.5 and tile 8. Original `src/model.py`, augmentations and losses are retained. Hyperparameters are held fixed, not newly tuned; their historical selection rationale still needs to be disclosed to the reviewers.

The optimized path behaves like `out_indices=(0,1)` at runtime but preserves all registered parameters/state keys and initialization. A local equivalence audit compares outputs, finite gradients, RNG, optimizer state, matched AMP skips and subsequent finite updates. It runs for each eligible PST and CST stride-8 architecture. The deterministic image cache verifies its tensor outputs and Python RNG consumption; stochastic training transformations are never cached.

## Main files generated

```
outputs/reviewer_three_seeds/
  experiment_design.json
  dataset_manifest.csv
  dataset_image_counts.csv
  identity_roles.json
  stride8_equivalence_audit.json
  eval_cache_stats.json
  seed_0042/pst/.../fold_01/
  seed_0123/pst/.../fold_01/
  seed_2026/pst/.../fold_01/
  seed_*/cst/.../fold_01/
  selection_lock.json
  reports/
    PST/validation/validation/
    PST/validation/train_validation/
    PST/validation_selection.json
    CST/validation/validation/
    CST/validation/train_validation/
    CST/validation_selection.json
    pst_to_cst_teacher_compatibility.csv
    checkpoint_selection_audit.csv
    checkpoint_selection_summary.json
    training_data_access.csv
    final_test/
      PST/
      CST/
      pst_raw.csv
      cst_matched_raw.csv
      rank1_four_combinations_and_error_roles.csv
      same_session_test_diagnostic_raw.csv
      gain_and_relative_deficit_by_horizon.csv
      gain_and_relative_deficit_by_pair.csv
      matched_temporal_map5_vs_days.png
      plateau_diagnostic_raw.csv (if eligible)
      plateau_checkpoint_test_spread.csv (if eligible)
      COMPLETE.json
```

Each validation or test summary folder contains `paper_table.csv`, `paper_table.md`, `paper_table.tex`, `by_seed_fold_percent.csv`, `by_seed_percent.csv`, `by_fold_percent.csv`, `fold_rankings.csv`, `summary.csv`, pair/horizon summaries and paired contrasts where applicable. The table uses the sample SD over the five seed-averaged fold means; per-seed scores are separate. Nominal 95% paired t intervals use five fold differences after averaging seeds and pairs (overlapping training folds limit inference; do not treat 90 pairs or 15 seed-fold combinations as independent). The four Rank-1 combinations distinguish individual gallery images vs normalized identity centroids and single query vs mean of five query scores. For five-query individual-gallery Rank-1, take the top gallery image by mean query cosine score and compare its identity. Error roles classify wrong individual-image rank-1 predictions by the predicted fish's fold role. Separate diagnostics do not enter the forward tables or selection.

Plateau diagnostic: predeclared seed 42, fresh replay+distillation, epochs 30 and 60 if same-session validation mAP@5 >= 99%, plus the selected epoch if it is on the plateau. Only these available snapshots are tested after lock; the sampled spread is not the maximum spread of all possible checkpoints. If fewer than two distinct qualifying epochs are available for a pair, the plateau variability is not established. Do not report this as a complete evaluation of every epoch.

## Verification and limits

The package was compiled and checked using CPU-only synthetic reporting/completeness, resume and early-exit tests. All archived config fields were checked against the uploaded dataclasses. No GPU, original image files or pretrained weights were available for end-to-end training in the packaging environment; local preflight is mandatory. Other reviewer concerns (detector leakage, independent frame sampling, image/session effects, true independent external baseline, original hyperparameter selection history, architecture/FLOP reporting) need separate evidence or manuscript edits. The code does not guarantee that a particular configuration will win.
