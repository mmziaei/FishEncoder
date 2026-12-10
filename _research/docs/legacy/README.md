# FishEncoder Temporal Re-identification Training

Minimal training repository for the longitudinal rainbow trout re-identification experiments. The repository keeps only the code required by the two training entry points used for the PST and CST experiments.

## Main training scripts

### PST / encoder ablation

```bash
python src/encoder_ablation_identity_disjoint_cv_runner_allsessiontests.py
```

This runner trains the configured encoder variants independently at each source session and evaluates them on later sessions using the identity-disjoint temporal cross-validation protocol.

### CST ablation / rerun

```bash
python src/run_cst_sixway_ablation_identity_disjoint_temporal_cv_rerun.py
```

This runner uses the PST checkpoint from `S03` as the baseline checkpoint and performs the configured continual cross-session transfer experiment.

> Note: the uploaded rerun script currently has only `fresh_replay_distillation` enabled in `DEFAULT_VARIANTS`. This behavior has been preserved. The repository cleanup does not change the experiment configuration.

## Repository structure

```text
FishEncoder_temporal_training/
├── README.md
├── requirements.txt
├── .gitignore
├── data/
│   └── README.md
├── outputs/
│   └── .gitkeep
└── src/
    ├── __init__.py
    ├── encoder_ablation_identity_disjoint_cv_runner_allsessiontests.py
    ├── run_cst_sixway_ablation_identity_disjoint_temporal_cv_rerun.py
    ├── causal_identity_disjoint_temporal_cv_rankme.py
    ├── main_continual_identity_disjoint_temporal_cv_sixway_ablation_rerun.py
    ├── main_baseline_identity_disjoint_temporal_cv_V6_full_gallery_test_valid_all.py
    ├── model.py
    ├── data.py
    ├── augmentations.py
    ├── losses.py
    ├── samplers.py
    └── utils.py
```

The long companion-module filenames are retained because the two entry-point scripts load them directly. Historical experiments, plotting utilities, temporary outputs, PDFs, CSV exports, and unrelated scripts have been removed.

## Dataset location

The default dataset root is now the repository-level `data/` directory. No absolute `/home/...` path is required.

Place the dataset in this structure:

```text
data/
├── S03/
│   ├── pool/
│   │   ├── <identity_001>/
│   │   │   ├── image_01.jpg
│   │   │   └── ...
│   │   └── <identity_002>/
│   └── support/
│       ├── <identity_001>/
│       └── <identity_002>/
├── S04/
│   ├── pool/
│   └── support/
├── S05/
│   ├── pool/
│   └── support/
├── S06/
│   ├── pool/
│   └── support/
└── S07/
    ├── pool/
    └── support/
```

Identity directory names should be consistent between sessions and between `pool` and `support`. The experiment defaults expect five images per identity in each split. The CST publication configuration also expects 311 identities unless overridden with command-line arguments.

## Installation

Python 3.11 is recommended.

Create and activate a virtual environment:

```bash
python -m venv .venv
source .venv/bin/activate
```

On Windows PowerShell:

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
```

Install dependencies:

```bash
python -m pip install --upgrade pip
pip install -r requirements.txt
```

For GPU training, install the PyTorch and torchvision builds appropriate for the CUDA version on the training machine before or while installing the remaining dependencies.

## Recommended run order

### 1. Check the PST configuration without training

```bash
python src/encoder_ablation_identity_disjoint_cv_runner_allsessiontests.py --dry_run
```

### 2. PST smoke test

Run one fold, one source session, and the encoder needed by CST:

```bash
python src/encoder_ablation_identity_disjoint_cv_runner_allsessiontests.py \
  --variants s8_mixstyle_gem_bn \
  --updates_to_run S03 \
  --folds_to_run 1
```

### 3. PST full run

Run the PST script with its configured defaults:

```bash
python src/encoder_ablation_identity_disjoint_cv_runner_allsessiontests.py
```

By default, outputs are written under:

```text
outputs/encoder_ablation_causal_saturation_aware_v2/
```

The checkpoint expected by CST is located under:

```text
outputs/encoder_ablation_causal_saturation_aware_v2/
└── train_S03_val_S03/
    └── s8_mixstyle_gem_bn/
        ├── fold_01/best_checkpoint.pt
        ├── fold_02/best_checkpoint.pt
        ├── fold_03/best_checkpoint.pt
        ├── fold_04/best_checkpoint.pt
        └── fold_05/best_checkpoint.pt
```

### 4. CST smoke test

After the corresponding PST checkpoint for the selected fold exists:

```bash
python src/run_cst_sixway_ablation_identity_disjoint_temporal_cv_rerun.py \
  --folds_to_run 1
```

### 5. CST full run

```bash
python src/run_cst_sixway_ablation_identity_disjoint_temporal_cv_rerun.py
```

By default, CST outputs are written under:

```text
outputs/cst_sixway_ablation_embedding_distill_trainval_blind_v2_rerun/
```

## Using a different dataset or output directory

The repository-local paths are only defaults. They can still be overridden from the command line.

PST example:

```bash
python src/encoder_ablation_identity_disjoint_cv_runner_allsessiontests.py \
  --data_root /path/to/data \
  --out_root /path/to/pst_outputs
```

CST example:

```bash
python src/run_cst_sixway_ablation_identity_disjoint_temporal_cv_rerun.py \
  --data_root /path/to/data \
  --baseline_output_root /path/to/pst_S03_variant_output \
  --out_root /path/to/cst_outputs
```

## Reproducibility notes

- The default ordered sessions are `S03 S04 S05 S06 S07`.
- The publication protocol uses five identity-disjoint folds.
- Future-session testing is kept blind during checkpoint selection with `test_every=0`.
- Model weights from `timm` are downloaded automatically when pretrained initialization is enabled and the weights are not already cached.
- Training outputs and local datasets are excluded from Git by default; see `.gitignore`.
