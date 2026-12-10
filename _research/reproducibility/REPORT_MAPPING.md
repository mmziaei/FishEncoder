# Manuscript-to-evidence map

All paths under `outputs/` retain their original cluster-relative names.

| Manuscript | Main source implementation | Original evidence | Organized result |
| --- | --- | --- | --- |
| S1 architecture | `src/model.py`, `src/augmentations.py`, `src/losses.py` | Encoder design and selected configuration | Original source |
| S1.2 encoder ablation | `run_encoder_selection_three_seeds_v2.py` | `encoder_selection_three_seeds_v2/reports/{validation,test}/raw.csv` | `results/01_encoder_ablation/` |
| S2 diagnostics | Original PST and CST drivers | `encoder_selection_three_seeds_v2/reports/checkpoint_selection_audit.csv`, histories in reviewer and Study 8 archives | `results/02_training_diagnostics/` |
| S3 historical six-way | `src/run_cst_sixway_ablation_identity_disjoint_temporal_cv_rerun.py` | Original single-seed numerical archive intentionally excluded | `results/03_historical_cst_ablation/` scope placeholder |
| S4/main PST | `run_reviewer_three_seeds.py` (historic hash discrepancy documented), `parallel_reviwer.py` | `reviewer_three_seeds_parallel/reports/final_test/pst_raw.csv` | `results/04_pst_temporal_performance/` |
| S5 efficiency | `profile_locked_fishencoder_s8.py`, original CST histories | `locked_s8_efficiency/`, 45 adopted CST training histories | `results/05_computational_efficiency/` |
| S6 prior literature | Manuscript only | Supplementary text | No executable experiment |
| S7 protocol | Original `src/` and revision runners | Experiment designs, identity roles, dataset and replay manifests | `reproducibility/`, original evidence |
| S8 selection | Distillation Studies 1–8 drivers | `study8_cst_refinement_test_v1/reports/validation/raw.csv` (all ten candidates) | `results/06_cst_validation/` (restricted nine) |
| S9/main matched | `run_study8_locked_test_v3.py`, original reviewer driver | `common_runtime_raw.csv` and `cst_matched_raw.csv` | `results/07_matched_pst_cst/` |
| S10 fusion | Original retrieval evaluation | `common_runtime_raw.csv` (adopted CST only) | `results/08_query_gallery_fusion/` |
| S11 checkpoint sensitivity | `run_r5_m2_plateau_sensitivity.py` | `r5_m2_plateau_sensitivity_s03/reports/` | `results/09_checkpoint_sensitivity/` |
| S12 external | `run_external_reid_three_seeds.py` | `external_reid_three_seeds_v1/reports/comparison/raw_with_references.csv` | `results/10_external_baselines/` |
| S13 ROI | `run_R5_M3_roi_session_statistics.py` | `revision_R5_M3_roi_statistics/` | `results/11_roi_statistics/` |
| S13 detector | Separate detector addendum (not bundled) | Image-level split and validation evidence collected separately | Postponed |
| Main Fig. 6 | `run_p08_study8_matched_identity_margins_v9.py` | `revision_P08_study8_replay_restricted_margins_v9/` | `results/12_identity_margins_PROVISIONAL/` |
| Main Fig. 7 | `run_R4_Q4_1_temporal_performance_v3.py` | Main raw PST and CST tables | `results/04_pst_temporal_performance/`, `results/07_matched_pst_cst/` |
| S14 retrieval | `export_retrieval_failure_visuals_v7.py`, compact exporter, V9 | Row index, candidate metadata and audit | `results/13_retrieval_examples/` open item |

## Preserve historical records

The original six-way single-seed ablation is not the newer three-seed CST comparison.
The original unrestricted Study 8 winner is not the adopted manuscript configuration.
Do not collapse these into one result set. The nine-candidate reporting filter and
all statistical calculations are implemented in `reporting/reproduce_publication.py`;
the historical source and lock remain untouched.

## Original training driver run order

1. Original PST/reviewer three-seed study (archived exact data and split required).
2. Original distillation five studies and two studies; preserve their dependencies.
3. Study 8 validation (`run_study8_cst_refinement.py`) and original locked test V3.
4. Encoder ablation V2 and checkpoint sensitivity (each has its own archived design).
5. External ResNet core profile (requires exact upstream Git checkout and weights).
6. Reporting and analyses. New reporting script consumes recorded metrics only.

This is a provenance map, not permission to rerun incomplete training directories. Use
original cluster outputs or separate fresh destinations for model runs.
