# FishEncoder — longitudinal rainbow trout re-identification

Companion research code and archived experimental evidence for *Longitudinal rainbow trout re-identification over growth periods: learning adaptable visual representations*.

**Release candidate (9 December 2026).** The primary scope is the revised FishEncoder, per-session training (PST), adopted cross-session transfer (CST), matched controls and external comparisons. The historical six-way single-seed numerical archive and YOLO detector are intentionally outside this package's active scope. This is not a self-contained training-data or model-weight release.

## Start here: reproduce the recorded results

Use the existing research Python environment. Offline table reproduction requires NumPy and pandas only; the unit tests and tensor smoke also require PyTorch. No pretrained downloads, dataset or GPU are needed for table reproduction.

```bash
python -m pip install -r requirements-reporting.txt  # only if needed
python -m publication.check
python reporting/reproduce_publication.py --out results_regenerated
python -m unittest discover -s tests -v
python -m publication.smoke --device cpu --tensor-only
```

The reporting script verifies 1,210 collected files, validates the seed/fold/pair grid, and regenerates principal manuscript-facing statistics with 36 numerical anchor checks. `results/` contains the already generated reports. Choose a new name if `results_regenerated` exists. The original CPU tests are separate from the real-model smoke test.

## Method and dataset

| Item | Adopted protocol |
| --- | --- |
| Dataset | 311 PIT-verified rainbow trout; five recording sessions over 122 days |
| Session mapping | S03/S04/S05/S06/S07 = manuscript S1/S2/S3/S4/S5; days 0/29/59/101/122 |
| Partitions | Five fixed identity-disjoint folds, three training folds, one validation fold, one test fold; seeds 42, 123, 2026 |
| Encoder | `s8_mixstyle_gem_bn`: pretrained ConvNeXt-Small, original stem, stride-8 features, MixStyle p=0.5 and alpha=0.3 during training, bias-free 192-to-512 projection, channel-wise GeM, BNNeck, L2 normalization |
| Metric loss | Euclidean prototypical triplet loss, margin 1 |
| PST | Separate per-source-session model, pool + support training images from training identities |
| Adopted CST | `kd06_replay_mean_decay50`: fresh pretrained student, frozen previous selected teacher, cumulative replay, same augmented minibatch, task loss on all samples, cosine KD mean restricted to replay samples |
| KD schedule | 0.06 for epochs 1–10; linear decay to zero at epoch 50 |
| Replay | Four fixed historical pool images per identity per earlier session; five current pool images per training identity |
| Evaluation | Full 311-identity gallery, held-out test queries, five gallery and five query observations per identity; mAP@5 and Rank-1 |

See `data/README.md` for the expected layout. The data are not included. Do not deduplicate identical image bytes or change identity folds. The manifest contains the actual 15,550 file entries, including the disclosed within-session content overlap.

### Configuration provenance

The manuscript adopts `kd06_replay_mean_decay50` using a retrospectively restricted nine-candidate comparison. The original unrestricted selection record (`kd06_decay30`) is preserved exactly; the publication reporting filter selects the adopted row without altering any training or test lock. The configuration assessment is not an independent prospective test. Historical CST implementations remain because revised drivers depend on their code. Their original single-seed numerical outputs are not bundled.

The main PST record and the external-comparison FishEncoder PST reevaluation are distinct sources. Do not substitute one for the other. The reported CST records come from the original common-runtime locked test, which accepted a bounded validation reproduction audit, not a bit-identical replay of all earlier validation metrics. See `reproducibility/REPORT_MAPPING.md` and the archived audit files.

## Run a lightweight smoke test on the research machine

```bash
python -m publication.smoke --device cuda:0
```

For strict loading of two predetermined original checkpoints (seed 42, fold 1, PST S03 and adopted CST S06):

```bash
python -m publication.smoke --device cuda:0 --checkpoint-root /path/to/original/project
```

The latter checks checkpoint SHA-256 against both completion markers and archived locks, then checks the configuration, identity roles and state-dict loading. It loads only the author's own hash-matched checkpoints. The original project contains the weights; they are not in this archive. Both smoke modes use synthetic data, no optimizer updates and no held-out query evaluation. The model construction uses `pretrained=False` to avoid downloading weights. A passing smoke test is not a certification of full experiment reproduction.

Verify the real dataset independently, without copying or changing it:

```bash
python -m publication.check --data-root /path/to/original/project/data
```

## Native training and evaluation (optional; not required now)

The original research drivers remain in their original locations because they import each other and enforce recorded source and selection contracts. Do not launch them with default modes. The bundled `outputs/` is evidence-only, not a complete resumable run directory. `publication.commands` prints explicit commands for the full original project, with isolated new output paths. It never launches jobs.

```bash
python -m publication.commands \
    --archive-root /path/to/original/project \
    --data-root /path/to/original/project/data \
    --work-root /path/to/separate/new_runs
```

Read [Native execution guide](docs/publication/NATIVE_EXECUTION.md) before any optional GPU rerun. Use the existing environment; the provided requirements are dependency lists, not an exact lockfile. Some historical checks depend on archived absolute paths and exact runtimes. No locks are relaxed; relocated full reruns are not certified. Never run training merely to reproduce the recorded tables.

## Repository map

| Path | Purpose |
| --- | --- |
| `publication/` | Safe entry points: source/data audit, synthetic smoke, explicit command generation |
| `src/` | Original architecture, loss, augmentations, data, sampler, retrieval and trainers (unchanged) |
| Root research drivers | Exact original orchestration and revision analyses (unchanged) |
| `outputs/` | Immutable collected experimental evidence, retaining original paths |
| `results/` | Organized regenerated tables and clearly marked provisional analyses |
| `reporting/` | Offline aggregation and numerical anchors |
| `tests/` | Original CPU tests and new publication-interface tests |
| `external/` | Upstream source snapshot and its license; not an executable Git checkout |
| `docs/` | Native execution guide, archived reference manuscript snapshots, original documentation |
| `reproducibility/` | File manifests, source provenance, report mapping, and scope limitations |

## Scope and limitations before public distribution

Read `reproducibility/OPEN_ITEMS.md`. The detector is postponed; the historical single-seed results are deliberately excluded. The main margin and qualitative diagnostic retains its original review-required marker (19 PST rows exceed tolerance; adopted CST rows reproduce exactly). Do not use the provisional diagnostic as an unqualified reproduction. The exact final seven-example qualitative figure and selected-row manifest are not bundled. The original report script and existing result folders keep placeholders for these omitted components so numbering and provenance remain stable.

The archived LaTeX snapshots are pre-final reference documents, not the current Overleaf revision: in particular, they predate correction of the detector's image-level validation split. Do not publish them as the final manuscript. Absolute paths, identity manifests, licensing, redistribution rights and dataset-access documentation must be reviewed by the authors before a public release. The upstream license is retained; no license for the author's code has been invented. The external ResNet runner needs its clean upstream checkout and exact official pretrained weights (see the native execution guide).
