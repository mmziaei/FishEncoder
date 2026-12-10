# Collect the complete publication inference package

Use this additive release interface with the existing FishEncoder publication
repository. No previously supplied scientific source, result, selection record,
manifest or README is overwritten. This is an inference/reproduction release,
not a new training workflow or a certification of all historical experiments.

## Start from a clean directory

Extract the full updated ZIP to a **new** directory (not over the original
research project). If the complete preceding `FishEncoder_HF_with_frame_control`
release is already installed, you can instead extract the small release-tools
addendum into that directory with `unzip -n`. The base verification requires
all 1,395 files from that preceding complete ZIP to be byte-identical. If an
older or edited base fails verification, use a fresh extraction of the complete
new ZIP instead. Do not repair a mismatch by weakening or regenerating the
frozen manifest. Never delete or overwrite the original training repository.

Use the already working CUDA environment. Do not install or upgrade packages
just because a version is listed in a requirements file. Confirm redistribution
permission before transferring the ROI images, videos, original model weights,
third-party code or associated metadata to any external repository.

## 1. Static test (no trained models required)

```bash
python release_package.py static --out runs/release_static
```

This checks the previous release, all new helper files, native source integrity,
regenerates and compares the archived numeric reports, runs both unit test suites,
and exercises the earlier and later automatic-control implementations on a
mocked 12-frame video. This does not claim that real checkpoint inference works.

Report comparison is portable across numerical-library versions: the 107
frozen report paths, column order, row order, discrete fields, and missing values
must match. Copied evidence files still require exact SHA-256. Only recalculated
continuous CSV values may differ within `max(1e-12, 1e-12*max(abs(a),abs(b)))`
in native units. `REPORT_COMPARISON.json` records both hashes and every
affected table's differing-cell count, maximum deltas and examples. A substantive
difference fails the test. The 36 manuscript anchors, original data/model
checksums, and GPU numerical comparison criteria are unchanged.


## 2. Plan the complete collection, then collect

```bash
python release_package.py plan
python release_package.py collect
```

The default paths come from the original completed control's saved settings:

- Original research: `/home/dev/PycharmProjects/Fish_temporal_reidentification_rev2`
- Original ROI data: `SOURCE_ROOT/data`
- Original continuous videos: `/home/dev/Desktop/Madi/5_videos`
- Original OBB weight: `/home/dev/Desktop/Madi/id-data/Detector_OBB_ROI_3/train/weights/best.pt`
- Original eye weight: `/home/dev/Desktop/Madi/id-data/FIN_FISH_EYE/train19/weights/best.pt`
- Completed control output: `/home/dev/Desktop/out_control_v3`

Use `--source-root`, `--data-root`, `--videos`, `--obb-model`, `--eye-model`, or
`--control-run` only if an original asset has been relocated. Byte verification
still applies; do not substitute a different model, recording or run. To print
catalogue sizes without reading the cluster, use `plan --inventory-only`.

The full catalogue requests **2,104 existing weight/snapshot files (158.843 GiB)**
and 885 frozen completion-marker files. The original 15,550 ROI entries occupy
about 0.147 GiB. Additional detector/video/control-result bytes are calculated
from their actual original paths. Disk space is checked before copying. This
includes the nine reported CST candidates, PST, all matched controls, the
encoder selection experiments, external comparisons, and retained diagnostic
checkpoint snapshots. The original selected CST control checkpoint is already
in the catalogue at `models/CST/kd06_replay_mean_decay50/seed_0042/fold_01/S05/`
(`S05` in code is manuscript S3), and its recorded SHA-256 must match. It is not
copied a second time. No unreported tenth CST checkpoint is requested.

`collect` copies the actual original bytes, not newly generated weights or
predictions. It validates marker contracts, sizes, hashes, and the original
video-control run's saved settings, provenance and raw tables. It verifies the
12,440-entry four-session control gallery against the exact data manifest and
recalculates the original control counts, known-set metrics, fusion membership,
and ROI/confidence statistics. It records SHA-256 receipts for all collected
assets. Copying is resumable: repeat the same command after an interruption.
Matching files are reused; conflicting files are refused. Do not edit the
original results to make the check pass. A failure during copying may leave
already verified copies, but never changes the original data or checkpoints.

The organized locations are:

- `models/`: all original catalogue weights and completion markers, plus
  `frame_control/obb_best.pt` and `frame_control/eye_best.pt`.
- `data/S03` through `data/S07`: exact pool/support ROI data.
- `data/frame_control/videos/`: exactly the three original input recordings.
- `results/`: all existing manuscript-facing archived reports; original control
  tables, annotated videos and audit images in
  `results/14_automatic_frame_control/original_run/`.
- `release_assets/receipts/`: hash-named immutable asset collection receipts.

The original standalone detector-training evidence remains postponed by the
author's prior decision. Its two existing trained detector weights are now
required because the automatic control uses them. The original historical
single-seed six-way CST results remain intentionally excluded.

### Final author-selected materials

The collector also requests two exact original checkpoint-sensitivity plots and
five hash-identified *provisional* V9 visual files if still available. They are
never relabelled as verified final figures. The final qualitative retrieval
figure and exact selected-row index, latest Figure 6, and edited Supplementary
Video V1 could not be located uniquely from the old inventory. Pass the exact
final files explicitly if they are available. For example:

```bash
python release_package.py collect \
  --qualitative-figure /path/to/FigS_PST_CST_retrieval_examples.png \
  --qualitative-index /path/to/exact_selected_rows.csv \
  --final-fig6 /path/to/final_figure6.png \
  --supplementary-video /path/to/final_Supplementary_Video_V1.mp4
```

These files are recorded as author-supplied, not independently proven to be the
final submitted figure or selected cases. Missing optional visual files do not
block inference tests, but are explicitly listed in the verification report.
The original V9 review-required marker remains. Original visualization source
scripts and the older historical runner remain documented provenance gaps in
`_research/reproducibility/OPEN_ITEMS.md`.

## 3. Test the whole package on real trained models

Start with a fixed, representative inference test of **every public experiment
family and configuration**. It first repeats static verification, independently
rehashes all 2,104 model/snapshot files and original markers, all 15,550 ROIs, the
two detector weights, the original videos and the collected outputs. Then it
runs the original native model/loss smoke tests and 136 forward pair evaluations
(44 logical model jobs), including all nine CST candidates on validation,
all five matched test methods, all eight encoder candidates in both phases,
all external baseline families in both regimes, and two original plateau
snapshots. The original shorter 2,576-frame video is processed with all three
original weights, the original 12,440-entry gallery and original thresholds.
The older optional public control launcher is exercised via preflight and its
synthetic test; the scored control is reevaluated with the later supplied
native-loader source, which is preserved verbatim in `release_tools/`.

```bash
python release_package.py test --level smoke --device cuda:0 \
  --trust-checkpoints --out runs/release_smoke
```

If it completes, inspect `runs/release_smoke/RELEASE_CHECK.json` and all metric
comparison records. Do not change runtime tolerances or select different weights
in order to pass a smoke test. If the original software/hardware environment is
not available, `--allow-runtime-difference` explicitly acknowledges a different
runtime; the differences are still reported and must be reviewed.

For exhaustive reevaluation of **every supported forward row** (7,936 rows,
2,929 logical jobs, including every diagnostic snapshot) and all three original
continuous videos (28,016 archived frames):

```bash
python release_package.py test --level full --device cuda:0 \
  --trust-checkpoints --out runs/release_full
```

This is a potentially lengthy inference workload, not training. No optimizer
step, checkpoint reselection, image repartition, or original-result replacement
occurs. Output directories must be new. Execution failures and differences
from archived metrics are distinct statuses. A successful process exit does
not imply bitwise equality or scientific validity. The control checks known-set
membership (not exact identity accuracy); physical track continuity/orientation
still require visual auditing. The later supplied control source is consistent
with the saved settings/native-loader metadata, but the original provenance
JSON did not record the executed script's own SHA-256. New comparisons therefore
provide the necessary practical verification, not an assertion of prior exact
source identity. The native training drivers remain historical and are not
certified relocated training workflows. Archived efficiency and qualitative
reports are checked as evidence, not automatically regenerated by running a new
GPU benchmark or new qualitative selection.

## 4. Review the upload list and verify the download

For an offline verification of all collected assets and reports, without GPU:

```bash
python release_package.py verify --out runs/release_verified
```

Both `verify` and `test` generate `upload_manifest.tsv`, an exact allow-list of
verified paths, bytes, and SHA-256 hashes. Review `ASSET_VERIFICATION.json`
for missing final materials and unlisted local files. Upload only the reviewed
manifest paths, not transient runs, private logs, unused experimental weights,
ZIPs or cache directories. The `release_assets/receipts/` files must accompany
the published model catalogue. Review all original paths, code and metadata for
privacy and redistribution permissions; do not publish automatically from
this tool. If any locked content needs redaction, prepare and verify an explicit
new release rather than silently editing it. After uploading to a private
Hugging Face repository, download into a separate fresh directory and rerun
`verify` and a smoke test there before public release. No HF upload is triggered
by these tools.
