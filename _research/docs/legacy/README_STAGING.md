# FishEncoder: longitudinal rainbow trout re-identification

**Publication repository staging release — 2026-12-09**

Companion code and experimental evidence for *Longitudinal rainbow trout re-identification
over growth periods: learning adaptable visual representations*.

This package consolidates the earlier FishEncoder training repository and the revision
experiments. It is an evidence-backed staging release, **not yet a fully self-contained GPU
reproduction or a final public release**. See `reproducibility/OPEN_ITEMS.md` before release.

## Quick start: reproduce available numerical tables without training

From the repository root, using Python 3.11 or a compatible environment:

```bash
python -m pip install -r requirements-reporting.txt
python reporting/reproduce_publication.py --out results_regenerated
python -m unittest discover -s tests -v
```

`results/` already contains the output generated from the supplied archived raw CSV records.
The reporting script verifies the SHA-256 of every collected file, validates exact
seed/fold/session-pair coverage and gallery counts, and recalculates fold-level statistics,
paired intervals, horizon-balanced and equal-pair summaries. It refuses to overwrite an
existing directory. It does not import the training pipeline or load models.

The existing CPU unit tests also exercise the original report/selection logic, checkpoint
integrity, reference roles and stride-8 toy-network equivalence. They do not prove GPU
training equivalence. PyTorch is needed for the original toy-network test.

## Repository layout

| Path | Purpose |
| --- | --- |
| `src/` | Original FishEncoder architecture, loss, augmentation, data, sampler, retrieval and historical trainers. Unmodified. |
| Root `run_*.py`, `reviewer_*.py` | Exact collected study drivers and orchestration. Unmodified; some retain development modes/defaults. |
| `external/reid-strong-baseline/` | Collected upstream ResNet source snapshot and its license. |
| `outputs/` | Original relative paths of collected research evidence: raw metrics, experiment designs, locks, training histories, audits. Not a complete set of training artifacts. |
| `results/` | Manuscript-facing reports. Do not mix with the original immutable archived outputs. |
| `reporting/` | New non-training report aggregation. |
| `docs/legacy/` | Original README and reviewer instructions, preserved verbatim as historical documentation. |
| `docs/manuscript_reference/` | Supplied December 9 main and supplementary LaTeX snapshots (reference only; not a full compilable manuscript). |
| `reproducibility/` | File hashes, original cluster inventory extracts, provenance, report mapping and unresolved items. |
| `tests/` | Existing CPU-only tests. |

## Publication configuration

- Dataset sessions S03, S04, S05, S06 and S07 correspond to manuscript S1–S5.
- Fixed five identity folds and seeds 42, 123 and 2026.
- FishEncoder: `s8_mixstyle_gem_bn`.
- Adopted CST: `kd06_replay_mean_decay50`. Replay-only control: `fresh_replay`.
- Archived unrestricted Study 8 primary: `kd06_decay30`. The manuscript comparison is
  restricted to nine candidates; the complete original record is preserved. The reporting
  filter does not modify a selection lock or select a model from test scores.
- Main PST: `reviewer_three_seeds_parallel/reports/final_test/pst_raw.csv`.
- Adopted CST and replay: `study8_cst_refinement_test_v1/reports/common_runtime_raw.csv`.
- Fresh-only and joint training: archived matched test records.
- External baseline: four ResNet configurations, `core` profile, replay without KD.
- External FishEncoder PST reference uses locked encoder reevaluation, not the main PST
  record (42.78% versus 42.72% at 122 days).
- Fold statistics: average seeds within fold and pair; average pairs within horizons;
  equal-horizon averages for HB; sample SD across five folds; nominal paired t intervals.

## Original training entry points and caution

**Do not run a training driver with its default mode against this evidence-only `outputs/`
directory.** Several original drivers default to training or `all`, and the archive lacks
model weights and the full runtime state. No training logic or defaults were rewritten to
force the manuscript's adopted configuration.

Restore the original data, checkpoints and runtime at the recorded paths or use explicit
supported CLI path overrides and a separate writable training output location. Inspect each
driver's `--help` or documented settings before running. Some historical drivers require
specific settings in the script and absolute archive paths. Do not relax source-hash,
selection-lock or dataset-integrity checks. See `reproducibility/REPORT_MAPPING.md` and the
original experiment designs.

The earlier training instructions are retained in `docs/legacy/`. The `requirements.txt`
file is the original baseline dependency list, not a fully locked environment. The
additional revision dependencies are in `requirements-revision.txt`. Exact runtime
metadata is retained in experiment design and audit JSON files.

## Dataset and weights

The raw dataset and model checkpoints are not included. Retain the original five-session
pool/support file layout under `data/` (see `data/README.md` and recorded dataset manifests).
Do not deduplicate the archived image contents or change fold assignments. The archived
duplicate-content audit documents within-session overlap, already disclosed in the
supplementary material.

The ResNet runner requires a real clean upstream Git checkout (including `.git`) and
official pretrained weights. The collected source snapshot is evidence only; it is not
a Git checkout. Use the original cluster checkout or a separate verified clone at
`3da7e6f03164a92e696cb6da059b1cd771b0346d` and the original weight file with the SHA-256
recorded in `reproducibility/external_upstream.json`.

## Releasing the repository

The original historical six-way CST results, detector training evidence, original
attribution/learning-curve source, exact final qualitative figure and older reviewer
runner still need recovery. The V9 margin/retrieval analysis remains provisional:
its CST reproduction was exact, but 19 matched PST reevaluations exceed the diagnostic
tolerance. Keep that warning and disclose the retrospective reevaluation if using the
derived figures. Do not replace the main results with V9 recalculated PST numbers.

Review the archive for local filesystem paths, metadata and applicable licenses before
public distribution. No new license for the author's research code has been chosen.
