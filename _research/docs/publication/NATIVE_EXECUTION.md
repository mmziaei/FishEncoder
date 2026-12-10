# Native execution guide

The active publication workflow is **offline result reproduction**. This guide is for future optional reruns, not a requirement to execute them now.

## Existing environment and data

Keep the original CUDA environment rather than updating packages immediately. Historical metadata in `outputs/reviewer_three_seeds_parallel/experiment_design.json` records torch 2.5.1+cu121, torchvision 0.20.1+cu121, timm 1.0.15, NumPy 2.4.6, OpenCV 5.0.0, Pillow 11.1.0. Other studies record their own runtime; these are archived observations, not a tested universal environment pin. Save a separate local environment export with `python -m pip freeze` and, for Conda, `conda env export`. Do not replace the original software environment for the sake of this repository.

The `publication.check --data-root` audit checks each relative filename, size, content hash and identity directory. The `publication.smoke` test uses original code with synthetic data; passing it does not demonstrate training or retrieval accuracy.

## Portable command generation

`python -m publication.commands --archive-root OLD --data-root DATA --work-root NEW` prints native plan commands with absolute paths generated from your supplied directories. The `NEW` directory must be outside the publication repo, original archive and dataset. Use `--study NAME` to restrict the plan; `--phase train` or `--phase test` prints optional computation commands. No command is executed. Do not paste the whole list as an automatic workflow. The command generator deliberately uses existing original archive dependencies; it does not chain the new outputs into a prospective end-to-end rerun. Before execution verify the old source files with the recorded checksums and verify all native prerequisites. A smaller requested concurrency (default 2) is a resource setting for a new run, not the original recorded execution setting.

| Study | Native entry point | Scope / prerequisite |
| --- | --- | --- |
| PST and original controls | `parallel_reviwer.py plan/train/test` | Linux; full archive reference; 60 PST + 180 control/legacy CST stage fits if training. Separate validation and test. |
| Five and two distillation studies | `run_distillation_study.py`, `run_distillation_two_studies.py` | Original prior reviewer output and prior validation records/checkpoints. |
| Study 8 | `run_study8_cst_refinement.py plan/train_validate` | Requires original prior reviewer and Study 7 artifacts. All three native Study 8 candidates, 135 fits, not an adopted-only driver. |
| Historical locked Study 8 test | `run_study8_locked_test_v3.py --mode plan/test` | Requires all 225 original locked checkpoint bytes and metadata; historical unrestricted selection retained. 450 evaluation rows. Adopted CST is only a subset. Archived approval was `BOUNDED_REPEATABLE`, not `STRICT_PASS`. An explicit bounded-acceptance flag is required if a fresh native audit does not meet strict reproduction. No such override is auto-generated. |
| Encoder comparison | `run_encoder_selection_three_seeds_v2.py --mode plan/train_validate/test` | Eight candidates, verified recent S8 reuse, original earlier-project provenance; legacy location supplied with `--legacy-root` if necessary. |
| External ResNet | `run_external_reid_three_seeds.py --mode plan/train_validate/test` | Core four-variant profile; original baseline checkout and official weights; original reference outputs. |
| Checkpoint sensitivity | `run_r5_m2_plateau_sensitivity.py --mode plan/train/test` | Original S03 reviewer checkpoints; full sampling interval `--every 1`. |

The generated `--phase test` commands for a newly trained experiment assume its own complete matching validation artifacts in `NEW`. They cannot consume this evidence-only bundle as a resume directory. Historical V3 instead references the original completed Study 8. Do not weaken the original source-hash, dataset-hash, role, runtime, or selection checks when adapting paths. Some runners have absolute historical references; the generated commands are based on their actual CLI interfaces, but full execution with those dependencies has not been tested here. If a native path/integrity check fails, restore the original location or use the original environment; do not edit the locks.

## External dependency

Upstream: https://github.com/michuanhaohao/reid-strong-baseline.git ; commit `3da7e6f03164a92e696cb6da059b1cd771b0346d`. Original weights: https://download.pytorch.org/models/resnet50-19c8e357.pth ; SHA-256 `19c8e3572231adff6824a2da93fd67b5986919a2e65f8b6007eab4edee220097`. Use the original clean checkout with `.git` and verified weights. The bundled snapshot is provenance evidence only. See `reproducibility/external_upstream.json`.

## Reproduction hierarchy

1. Offline reporting: exact archived metric aggregation, no model computation.
2. Synthetic tensor/model smoke: code paths and gradient checks, not metrics.
3. Optional locked-checkpoint smoke: hashes and strict state loading, synthetic input only.
4. Full native inference or retraining: requires original raw data/weights/runtime and historical execution contracts; not certified by the preceding checks.
