# Automatic frame-selection control (OBB + eye + FishEncoder)

## Purpose and limitations

Read-only, additional automatic frame-selection/known-set retrieval experiment for
videos containing the five known PIT IDs 2411452, 2410994, 2643125, 2643109,
2411772. It does not train, change, or replace any existing model or result.
All five IDs are used only for scoring AFTER retrieval over the full gallery.
It is not exact identity accuracy when the per-detection true ID is unknown.

## Install/run

Copy `run_automatic_frame_control.py` into the root of your final FishEncoder
repository (the directory with `src/cst_training.py`). Use the same Python
virtual environment as the trained models: torch, torchvision, Pillow, numpy,
pandas, opencv-python (or opencv-python-headless), ultralytics, and all the
original repository dependencies (e.g. timm). Do not upgrade your working
training environment merely to run this script.

Linux example (replace all paths):

```bash
python run_automatic_frame_control.py \
  --repo-root /path/to/Fish_temporal_reidentification \
  --videos /path/to/five_fish_videos \
  --obb-model /path/to/flank_obb/best.pt \
  --eye-model /path/to/eye_detector/best.pt \
  --reid-model /path/to/final_cst/fold_01/best_checkpoint.pt \
  --gallery-root /path/to/data \
  --output /path/to/outputs/automatic_frame_control_run01
```

Windows/PyCharm: use the same command in one line in the terminal, with quoted
Windows paths, or put the arguments (excluding the python command and script
name) in Run > Edit Configurations > Parameters. If GPU is unavailable, add
`--det-device cpu --reid-device cpu`. Default is GPU 0 for YOLO and automatic
CUDA/CPU for Re-ID. If a detector has multiple classes, set `--eye-class N` and/or
`--obb-class N` to the correct class indices. Default input sizes are 1088 for
both detectors; match the eye model's validated inference settings using
`--eye-imgsz` if different. `--help` lists every option. Set the thresholds
before the scored run using a separate calibration video, not by maximizing
known-set scores on the evaluation video.

The native `src.cst_training.Config`, `load_model_checkpoint`, and
`baseline.make_eval_loader`/`collect_embeddings` are used. The checkpoint must
be a native checkpoint containing `train_identity_to_label`; the saved config
is used if present, otherwise provide the exact native JSON using `--config`.
Loading is strict: incompatible checkpoints fail rather than skip parameters.
Choose the pre-specified final checkpoint/fold/seed appropriate to the video
recording date; do not select the best on these control results. Review
`known_id_checkpoint_roles.csv`. If an identity is in training, the result
is not an unseen-identity test. If videos precede the checkpoint's training
or gallery sessions, the setup is retrospective, not forward prediction.

## Gallery layout

```
data/
  S03/
    pool/2411452/*.png
    support/2411452/*.png
    ... (all other identities)
  S04/...
  S05/...
  S06/...
```

Both pool and support, all available images of all identities from S03-S06,
are used by default. These must be pre-extracted dorsal-flank ROIs, not raw
full-frame images. Exact duplicate files are logged with SHA-256; included by
default to meet the all-images requirement, or use `--deduplicate-gallery` if
pre-specified. Cross-ID duplicate bytes cause an error. Missing target IDs or a
gallery other than 311 unique identities cause an error by default. Only change
`--expected-ids` after verifying actual enrollment. The full gallery is larger
than the manuscript's five-reference/single-session gallery. This is a separate
multi-session control, not a directly matched replication of the main protocol.
Use independent control video clips; ensure no query frame or near-duplicate
from the same source clip is in the gallery or used for training/calibration.
File hashes of ROIs alone cannot prove source-clip independence.

## Automatic direction and crop

For each decoded frame run the OBB and eye models. The four OBB corners define
a long axis u (signed toward image right) and perpendicular v (toward image
bottom). Let c be ROI center, L length and H height; let e be eye center.
Compute s = dot(e-c,u)/L and t = dot(e-c,v)/H. With the default starting gate:

- 0.30 <= abs(s) <= 1.10; -0.60 <= t <= 1.50.
- Unique eye for a ROI AND unique ROI for the eye. Ambiguous/missing eye: reject.
- s < 0: left-facing; s > 0: right-facing. Only left-facing ROIs pass direction.
- Reject clipped/degenerate ROIs, sides <12 pixels, aspect <1.15, or tilt >45 deg.

The eye is expected beside/outside the dorsal-flank ROI; it is not required to
be inside the OBB. It is not included in the re-ID crop. A perspective warp
rectifies the ROI to head-left, then the native test transform is applied.
These geometry/confidence thresholds are adjustable engineering starting
values, not validated biological constants. Ensure the video is not mirrored,
and audit that head-left corresponds to the flank used in the training data.
Check the rectified crops are consistent with the training ROI extractor.

## Retrieval and five-frame fusion

Single-frame image Rank-1: maximum cosine similarity to an individual gallery
image. Single-frame centroid Rank-1: maximum cosine similarity to the normalized
mean of each enrolled identity's gallery embeddings. Both are scored for
known-set membership. Fused Rank-1: mean of five per-frame centroid score vectors
and argmax over all enrolled identities. It is not top-5 accuracy.

The track association uses consecutive-frame rotated IoU, not predicted
identity. Only unambiguous one-to-one geometric matches carry over. A rejected
ROI, track interruption, ambiguous association, or excessive group span clears
the fusion buffer. Groups use 5 distinct samples spaced at least 0.25 s apart
and at most 3.0 s from first to last (adjustable). Groups do not overlap in
sampled frames. The output lists all five frame indices. Fusion is provisional
until continuity is visually checked: geometric tracking can switch fish in
crowded/occluded scenes. Never combine frames using the predicted PIT ID.
If reliable tracking is unavailable, report only the single-frame result or
use `--no-fusion`. The matched-group single-centroid score is the appropriate
comparison for isolating the effect of fusion. There may be zero eligible groups;
metrics with zero denominators are blank/null, not zero percent.

## Outputs

The output directory must be new and outside the video input directory. An
INCOMPLETE marker is removed only after successful table export. An optional
DECODE_WARNING.txt flags a mismatch between decoded and reported frame counts.

| File | Contents |
|---|---|
| reviewer_table.csv | Compact video-level and pooled main control results |
| summary.csv / summary_total.json | Complete counts, metrics, and confidence/ROI stats |
| confidence_and_roi_summary.csv | Min/max/mean/population SD of OBB confidence, associated eye confidence, ROI width, height, area (px/px2) for all/accepted detections |
| frames.csv | Every decoded frame, counts of eye and OBB detections, acceptance |
| detections.csv | Every thresholded OBB detection, geometry, eye association, rejection status, predictions, cosine similarity, margin |
| eye_detections.csv | Every thresholded eye detection and whether uniquely associated |
| fusion_groups.csv | Nonoverlapping five-frame groups, predictions, scores, individual hit counts |
| predicted_id_counts.csv | Count of predictions for each of the 5 IDs plus out-of-set |
| rejection_reasons.csv | Rejected detection breakdown, plus accepted count |
| gallery_manifest.csv / gallery_counts.csv | Provenance, hashes, inclusion, session/split/ID counts |
| known_id_checkpoint_roles.csv | Train, validation, test, or unknown role for each known fish |
| video_decode_audit.csv | Video metadata/decoded count, fps, annotated output path |
| videos/*.mp4 | Green in-set, red out-of-set, yellow rejected; cyan eye marker and association line; per-frame ID, running counts, fusion label when a group finishes. No audio passthrough. |
| audit_frames/ / direction_audit_template.csv | Systematically spaced original frames, for independent visual audit |
| run_settings.json / run_provenance.json / effective_reid_config.json | Settings, input model/video hashes, library versions, native configuration |

## Reporting to reviewers

Report the denominator: frames and detected ROI instances are different.
Frame acceptance is the proportion of all decoded frames with >=1 accepted
left-facing ROI. It is not the fraction of all biological left-facing fish
successfully detected. Detector confidence is not detector precision, recall,
or accuracy. For an independent check, manually annotate a representative
sample of original frames for true left/right/uncertain fish and true ROIs;
match the detected ROI and associated eye to that annotation. Report direction
accuracy, false acceptances and missed left-facing fish, with denominator and
sampling scheme. Audit fusion track continuity separately. Actual exact PIT
identity accuracy requires independent true IDs for individual observations.
Report video-level counts and describe correlated observations (adjacent frames
are not independent); do not compute a naive binomial confidence interval over
all frames. If only five known fish are present, set membership can identify
out-of-set errors but cannot identify substitutions between those five fish.
Do not claim this is a full manual-vs-automatic accuracy comparison unless a
matched independently labeled manual reference is available.

## Verification

The supplied script was syntax-checked and its geometry, rejection, reporting,
video output and fusion logic were exercised with a synthetic 12-frame video and
mock detector/embedding outputs. Actual checkpoint loading and inference with
your trained models and images have not been tested here. Run with the final
repository and inspect the audit frames before using the results in the paper.
