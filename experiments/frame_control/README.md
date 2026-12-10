# Automatic frame-selection control: OBB + eye + FishEncoder

This is an **optional, separate inference-only experiment**. The principal
PST/CST pipeline, source locks, model catalogue and archived numerical reports
are unchanged. It uses three existing trained models, never retrains, and never
chooses a new checkpoint from control scores. The original supplied source,
README and synthetic test are preserved verbatim in `original/`.

## Run with the existing models

Use the author's already working Python/CUDA environment. The optional
`requirements-frame-control.txt` lists dependencies; it is not an environment
lock. In particular use the original Ultralytics version and detector inference
settings, not an arbitrary new installation or a different checkpoint.

From the publication repository root:

```bash
python automatic_frame_control.py --help
```

Set these variables to the **exact** inputs of the completed control experiment
(the supplied ZIP did not identify those file paths or hashes):

```bash
VIDEOS=/path/to/original_five_fish_videos
OBB=/path/to/original_dorsal_flank_obb_checkpoint.pt
EYE=/path/to/original_eye_detector_checkpoint.pt
REID=/path/to/original_control_CST_best_checkpoint.pt
GALLERY=/path/to/original_pre_extracted_ROI_data
```

First use read-only preflight:

```bash
python automatic_frame_control.py \
  --videos "$VIDEOS" --obb-model "$OBB" --eye-model "$EYE" \
  --reid-model "$REID" --gallery-root "$GALLERY" \
  --output runs/automatic_frame_control_01 \
  --trust-checkpoints --verify-publication-gallery --preflight-only
```

Then use the exact original run settings, replacing the default flags below
if the original settings were different. Remove `--preflight-only` to run:

```bash
python automatic_frame_control.py \
  --videos "$VIDEOS" --obb-model "$OBB" --eye-model "$EYE" \
  --reid-model "$REID" --gallery-root "$GALLERY" \
  --output runs/automatic_frame_control_01 \
  --trust-checkpoints --verify-publication-gallery \
  --det-device 0 --reid-device cuda:0
```

Do **not** substitute a seed, fold, stage or checkpoint for the original control
model. It can be referenced from its original cluster path or its organized
`models/CST/.../best_checkpoint.pt` path after `prepare_models.py` has collected
it. The launcher checks its exact hash/size against the frozen model catalogue,
verifies the associated completion marker when available, and validates the
checkpoint's fold, seed, stage, epoch, roles and available config hash. For an
original native CST checkpoint not represented in the catalogue, pass its
independently recorded `--reid-sha256`; that verifies bytes only, not membership
in the manuscript catalogue. For the two detector weights, the launcher records
SHA-256 and accepts `--obb-sha256` and `--eye-sha256` to compare against the
original run's recorded hashes. These detector models are not in the existing
model catalogue. Use only trusted weights (`--trust-checkpoints` covers all
three pickle-capable model files). When the exact original configuration must
be supplied separately, use `--config` as in the original script.

The repository root is resolved automatically to the preserved `_research/`
native code. `--gallery-root` defaults to `data/`. The public launcher refuses
existing output directories and paths overlapping original code, weights,
results or input directories. It does not copy, split or modify datasets.
`--verify-publication-gallery` verifies the actual four-session subset against
the original hash manifest (12,440 entries with both splits, 6,220 with one).
If the original control gallery was different, omit this flag and document the
actual gallery and its differences; the original script still hashes its
actual gallery images, checks identity counts and rejects cross-ID duplicates.
Do not silently remove duplicate images or change thresholds.

## Integration changes (no change to scoring or selection)

- The original import `src.cst_training` does not exist in this archive. The
  actual native CST and baseline module names are resolved explicitly and
  their locations checked. The public launcher defaults to `_research/`.
- The original native checkpoint loader initializes pretrained ConvNeXt then
  loads a complete state dict. The integrated version constructs the same
  native `FishEncoder` with identical architecture settings and
  `pretrained=False`, then strictly loads all checkpoint tensors. This avoids
  a redundant network fetch or reliance on an ImageNet cache. The classifier
  remains frozen, as in the original CST loader. The full native forward is
  used, not a new encoder. Real checkpoint inference still requires validation.
- The saved checkpoint's config/roles and native evaluation transform remain
  the source of truth. The original image loader, gallery ordering, OBB and eye
  detection, association, geometry, warping, track matching, thresholds,
  fusion, retrieval scores, rejection/reporting and annotated-video code
  remain unchanged. No new fast path is introduced.
- Extra safeguards are confined to the launcher and checkpoint interface.
  The preflight metadata is included in `run_settings.json`. Original output
  names, schemas and completion marker behavior are preserved.
- `reproduce_results.py` still regenerates the same archived main results; it
  does not regenerate the control from archived CSVs. This ZIP did not contain
  the original scored control outputs. See `results/14_automatic_frame_control/`.

## Protocol and interpretation

The supplied control uses the five known PIT IDs 2411452, 2410994, 2643125,
2643109 and 2411772. Retrieval is against the entire 311-identity multi-session
reference gallery, not restricted to those five. The five IDs are used only
for checking whether the predicted identity belongs to the known set. It uses
S03–S06 (manuscript S1–S4), both pool and support by default, all reference
images; it is **not the original five-image, single-session matched PST/CST
protocol**. Correct orientation and track continuity require visual auditing.
Predictions of the wrong one of the five fish cannot be identified without
independent per-observation true identity labels. Detector confidence is not
localization accuracy. Read `original/FRAME_CONTROL_README.md` for the supplied
complete scientific protocol, all defaults, thresholds, output definitions,
known-set denominators and limitations. The command in that original README
is historical; use the integrated launcher above for this repository.

## Verify without trained models

```bash
python -m unittest discover -s tests -v
python experiments/frame_control/test_frame_control_synthetic.py
```

The supplied synthetic test exercises a mocked 12-frame video, rejection,
orientation, five-frame groups, summaries and annotated video generation.
Actual inference with the three trained checkpoints, original control video,
original settings and gallery must still be verified on the original machine.
The archived control outputs, video and model redistribution permissions must
be resolved before releasing the full control experiment publicly.
