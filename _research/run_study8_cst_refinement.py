#!/usr/bin/env python3
"""Study 8: a focused, validation-only refinement of the completed Study 7.

Place beside the unchanged run_distillation_two_studies.py in the original
Fish_temporal_reidentification_rev2 project. Run with that project's existing
CUDA Python environment. No test command is implemented, no test CSV is read,
and no test inference is permitted by this entry point.

Commands: plan, self-test, audit, train_validate, report, export.
Default train_validate runs three candidates x three seeds x five folds x
three stages = 135 new fits. Both completed controls are reused as data only.
All students are freshly initialized; each KD candidate retains its own
rolling teacher chain (PST S03, then its selected S04, then its selected S05).

This is exploratory refinement following previously inspected test results.
It cannot restore an untouched test set. Existing replay/KD seed labels match,
but teacher construction historically consumed extra RNG draws in KD runs;
the historical trajectories are not claimed to be bitwise paired.
"""
from __future__ import annotations

import argparse
import contextlib
import csv
import hashlib
import importlib.util
import json
import math
import os
from pathlib import Path
import re
import shutil
import statistics
import sys
import tempfile
import traceback
import zipfile

# ====================== EDITABLE PYCHARM SETTINGS ======================
MODE = "plan"  # Change to "train_validate" to run from the PyCharm Run button.
PROJECT_ROOT = Path(__file__).resolve().parent
JOBS = 4
DEVICE = "cuda:0"
DATA_ROOT = None  # Reuse the original image location when it remains available.
# ==================== END EDITABLE PYCHARM SETTINGS ====================

VERSION = "1.0.0-study8-validation-only"
BASE_CODE_HASH = "ca20dfa8ce7c0ea03962f8af1b8f9a541263504379deb3d171e9a23b999988ac"
SEEDS = (42, 123, 2026)
FOLDS = (1, 2, 3, 4, 5)
STAGES = ("S04", "S05", "S06")
SESSIONS = ("S03", "S04", "S05", "S06", "S07")
DAYS = dict(zip(SESSIONS, (0, 29, 59, 101, 122)))
PAIRS = tuple((s, q) for s in STAGES for q in SESSIONS[SESSIONS.index(s) + 1:])
METRICS = ("image_mapr", "image_rank1", "mean_score_rank1")
CONTROLS = ("fresh_replay", "kd_low_strength_decay")
NEW_CANDIDATES = (
    dict(id="kd04_decay50", label="KD 0.04; decay to epoch 50", alpha=.04,
         scope="all", schedule="decay", hold=10, end=50,
         reliability=False, recency=False, cached=False),
    dict(id="kd06_decay30", label="KD 0.06; decay to epoch 30", alpha=.06,
         scope="all", schedule="decay", hold=10, end=30,
         reliability=False, recency=False, cached=False),
    dict(id="kd06_replay_mean_decay50", label="KD 0.06 on replay; active-sample mean", alpha=.06,
         scope="replay_mean", schedule="decay", hold=10, end=50,
         reliability=False, recency=False, cached=False),
)
NEW_IDS = tuple(c["id"] for c in NEW_CANDIDATES)
ALL_IDS = CONTROLS + NEW_IDS
LABELS = {"fresh_replay": "Replay only (archived)",
          "kd_low_strength_decay": "Study 7: KD 0.06; decay to epoch 50 (archived)",
          **{c["id"]: c["label"] for c in NEW_CANDIDATES}}
CAPTION = (
    "Strict validation identities are used as both query and gallery identities. "
    "Each score averages the six forward pairs within seed/fold, then the three seeds "
    "within fold. SD is across five seed-averaged fold means. Differences are percentage "
    "points. Nominal paired 95% t intervals use five fold differences; training folds "
    "overlap and these exploratory intervals are not independent biological replication "
    "or corrected for multiple comparisons. Same-session checkpoint selection and "
    "retrospective temporal validation remain unchanged. No test inference or test performance "
    "rows are used. The full dataset manifest is hashed only to verify archived data integrity."
)


def need(condition, message):
    if not condition:
        raise RuntimeError(message)


def read_json(path):
    return json.loads(Path(path).read_text(encoding="utf-8-sig"))


def write_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + ".tmp")
    temporary.write_text(json.dumps(value, sort_keys=True, indent=2,
                                    allow_nan=False, default=str) + "\n", encoding="utf-8")
    os.replace(temporary, path)


def read_csv(path):
    path = Path(path)
    need(not any(part == "test" or part.startswith("test_") for part in path.parts),
         f"Test CSV access is forbidden: {path}")
    with path.open(newline="", encoding="utf-8-sig") as stream:
        return list(csv.DictReader(stream))


def write_csv(path, rows):
    rows = list(rows)
    need(rows, f"Cannot write an empty table: {path}")
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    fields = list(dict.fromkeys(k for r in rows for k in r))
    temporary = path.with_name(path.name + ".tmp")
    with temporary.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)
    os.replace(temporary, path)


def file_hash(path, normalized=False):
    if normalized:
        return hashlib.sha256(Path(path).read_bytes().replace(b"\r\n", b"\n")).hexdigest()
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def obj_hash(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, separators=(",", ":"),
                                     allow_nan=False, default=str).encode()).hexdigest()


def own_code_hash():
    text = Path(__file__).read_text(encoding="utf-8").replace("\r\n", "\n")
    text = re.sub(r"(?ms)^# =+ EDITABLE PYCHARM SETTINGS =+.*?^# =+ END EDITABLE PYCHARM SETTINGS =+",
                  "# SETTINGS ARE CAPTURED IN THE EXPERIMENT MANIFEST", text)
    return hashlib.sha256(text.encode()).hexdigest()


def load_base(path):
    path = Path(path).resolve()
    need(path.is_file() and path != Path(__file__).resolve(),
         f"Missing original Study 7 runner: {path}. Use --base-runner PATH.")
    spec = importlib.util.spec_from_file_location("study7_verified_engine", path)
    need(spec is not None and spec.loader is not None, "Cannot import Study 7 runner")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    need(module.own_code_hash() == BASE_CODE_HASH,
         "Study 7 runner differs from the audited source. Restore the archived runner; "
         "do not remove this integrity check.")
    return module


def alpha_at(candidate, epoch):
    alpha, hold, end = float(candidate["alpha"]), int(candidate["hold"]), int(candidate["end"])
    need(alpha >= 0 and 0 <= hold < end and epoch >= 1, "Invalid one-based KD schedule")
    return alpha if epoch <= hold else alpha * max(0., (end - epoch) / (end - hold))


def refinement_loss(B, student, teacher, labels, ages, epoch, candidate, stage, owner=None):
    """Change KD scope only; keep native all-image cosine arithmetic intact.

    replay_mean = alpha * mean_{age>0}(1-cosine). The task loss still uses
    every current and replay sample. An empty replay mask gives connected zero.
    Teacher inference continues on the same original full augmented minibatch.
    """
    import torch
    import torch.nn.functional as F
    scope = candidate.get("scope", "all")
    need(scope in ("all", "replay_mean"), "Unsupported KD scope")
    need(not candidate.get("cross_session") and not candidate.get("reliability")
         and not candidate.get("recency"), "Study 8 does not add confidence or age weighting")
    if scope == "all":
        if owner is not None:
            record_scope(owner.state, len(student), len(student))
        return B.legacy_study_loss(student, teacher.detach(), labels, ages, epoch, candidate, stage)
    need(ages.ndim == 1 and ages.numel() == student.shape[0] == teacher.shape[0],
         "Replay provenance and embedding batch do not match")
    need(bool((ages >= 0).all()), "Future-session image detected")
    alpha = alpha_at(candidate, int(epoch))
    z = F.normalize(student, dim=1)
    t = F.normalize(teacher.detach(), dim=1)
    cosine = F.cosine_similarity(z, t, dim=1)
    mask = ages.to(device=student.device, non_blocking=True) > 0
    count = int(mask.sum().item())
    if owner is not None:
        record_scope(owner.state, len(student), count)
    if count:
        loss = float(alpha) * (1.0 - cosine[mask].mean())
        weights = mask.to(torch.float32) * (len(mask) / count)
    else:
        loss = student.sum() * 0.0
        weights = torch.zeros_like(cosine, dtype=torch.float32)
    need(bool(torch.isfinite(loss)), "Nonfinite replay-only KD loss")
    ones = torch.ones_like(weights)
    return loss, dict(cosine=cosine.detach(), reliability=ones, age_weight=ones,
                      total_weight=weights.detach(), margin=None, alpha=alpha,
                      contribution=(alpha * weights * (1.0 - cosine.detach().float())).detach())


def record_scope(state, batch_size, active):
    state.scope_calls += 1
    state.scope_total += int(batch_size)
    state.scope_active += int(active)
    state.scope_empty += int(active == 0)
    state.scope_min = active if state.scope_min is None else min(state.scope_min, active)
    state.scope_max = active if state.scope_max is None else max(state.scope_max, active)


def configure_engine(B):
    """Patch this process only; original source files remain unchanged."""
    B.CONFIGURATIONS = tuple(dict(c) for c in NEW_CANDIDATES)
    B.NEW_IDS = NEW_IDS
    B.CANDIDATE_IDS = NEW_IDS
    B.LABELS = LABELS
    B.__file__ = str(Path(__file__).resolve())  # scheduler launches this guarded entry point
    B.own_code_hash = own_code_hash

    # The reused scheduler's total-stage JSON is dynamic; one cosmetic console
    # line was hard-coded to its original two-candidate (90-fit) study.
    def engine_print(*objects, **kwargs):
        corrected = [re.sub(r"^(  Unique new trainings completed \d+)/90$", r"\1/135", value)
                     if isinstance(value, str) else value for value in objects]
        print(*corrected, **kwargs)

    B.print = engine_print
    native_forward = B.forward_metrics
    native_evaluation = B.evaluation_cache

    def forward(*args, **kwargs):
        phase = kwargs.get("phase", args[8] if len(args) > 8 else None)
        need(phase == "validation", "Study 8 forbids test inference")
        return native_forward(*args, **kwargs)

    def evaluation(*args, **kwargs):
        phase = kwargs.get("phase", args[9] if len(args) > 9 else None)
        need(phase == "validation", "Study 8 forbids test inference")
        return native_evaluation(*args, **kwargs)

    def forbidden(*args, **kwargs):
        raise RuntimeError("This validation-only runner has no test or test-import phase")

    class Study8Hooks(B.LegacyKDStudyHooks):
        def _reset_epoch(self, epoch):
            super()._reset_epoch(epoch)
            self.state.scope_calls = self.state.scope_total = self.state.scope_active = self.state.scope_empty = 0
            self.state.scope_min = self.state.scope_max = None

        def _epoch_finished(self, row):
            state = self.state
            B._kd_append_csv(self.folder / "study8_scope_diagnostics.csv", dict(
                variant=self.candidate["id"], seed=self.seed, fold=self.fold, stage=self.stage,
                epoch=state.epoch, scope=self.candidate.get("scope", "all"), nominal_alpha=state.alpha,
                kd_evaluated_batches=state.scope_calls, kd_evaluated_samples=state.scope_total,
                active_kd_samples=state.scope_active, empty_active_batches=state.scope_empty,
                min_active_samples_per_batch=state.scope_min, max_active_samples_per_batch=state.scope_max,
                active_fraction=(state.scope_active / state.scope_total if state.scope_total else None),
                reduction=("active replay mean per batch" if self.candidate.get("scope") == "replay_mean"
                           else "native whole-minibatch mean"),
                effective_alpha_note="See mean_total_weight/effective_alpha in distillation_diagnostics.csv; not gradient influence",
                current_samples_remain_in_supervised_task=True))
            return super()._epoch_finished(row)

        def __enter__(self):
            result = super().__enter__()
            original = self.R.CST.checkpoint_payload

            def payload(*args, **kwargs):
                value = dict(original(*args, **kwargs))
                value.update(study8_version=VERSION, distillation_scope=self.candidate.get("scope", "all"),
                             weighted_reduction=("mean over replay samples (age>0); empty mask -> zero"
                                                 if self.candidate.get("scope") == "replay_mean"
                                                 else "native whole-minibatch cosine mean"),
                             reliability_definition="not enabled", recency_definition="not enabled",
                             teacher_chain="same-candidate previous selected native checkpoint")
                return value

            self._patch(self.R.CST, "checkpoint_payload", payload)
            return result

    B.LegacyKDStudyHooks = Study8Hooks
    B.extended_study_loss = lambda *args, **kwargs: refinement_loss(B, *args, **kwargs)
    B.forward_metrics = forward
    B.evaluation_cache = evaluation
    B.test_chain = B.import_completed_studies = B.import_archived_controls = forbidden
    B.final_reports = B.verify_complete_test = forbidden
    return B


def canonical_row(row, roles):
    need(row.get("gallery_scope") == "validation", "Non-strict row in comparison")
    variant, seed, fold = row["variant"], int(row["seed"]), int(row["fold"])
    need(variant in ALL_IDS and seed in SEEDS and fold in FOLDS, "Unexpected variant/seed/fold")
    source, query = row["source_session"], row["query_session"]
    need((source, query) in PAIRS, "Unexpected temporal pair")
    need(row.get("checkpoint_policy") == "native", "Checkpoint policy changed")
    n = len(roles[str(fold)]["validation"])
    need(int(row["n_gallery_identities"]) == int(row["n_query_identities"]) == n,
         "Strict validation gallery/query identity count mismatch")
    result = dict(variant=variant, seed=seed, fold=fold, source_session=source,
                  query_session=query, gap_days=DAYS[query] - DAYS[source],
                  gallery_scope="validation", checkpoint_policy="native",
                  selected_epoch=int(row["selected_epoch"]), n_gallery_identities=n, n_query_identities=n)
    need(result["selected_epoch"] >= 30, "Unexpected checkpoint before native minimum epoch")
    for metric in METRICS:
        value = float(row[metric])
        need(math.isfinite(value) and 0 <= value <= 1, f"Invalid fractional metric: {metric}")
        result[metric] = value
    if row.get("image_map5") not in (None, ""):
        need(abs(float(row["image_map5"]) - result["image_mapr"]) < 1e-10, "mAP@5/mAP@R disagreement")
    return result


def index_complete(rows, variants):
    expected = {(v, s, f, a, q) for v in variants for s in SEEDS for f in FOLDS for a, q in PAIRS}
    indexed = {}
    for row in rows:
        key = (row["variant"], int(row["seed"]), int(row["fold"]), row["source_session"], row["query_session"])
        need(key in expected and key not in indexed, f"Unexpected or duplicate validation row: {key}")
        indexed[key] = row
    need(set(indexed) == expected,
         f"Incomplete validation comparison: {len(indexed)}/{len(expected)} rows; no partial ranking is allowed")
    return indexed


def load_controls(settings):
    """Read locked validation artifacts only; old model weights are unnecessary."""
    root = Path(settings["study7_out"])
    design_path, lock_path = root / "experiment_design.json", root / "selection_lock.json"
    design, lock = read_json(design_path), read_json(lock_path)
    need(lock["design_hash"] == obj_hash(design), "Study 7 design/lock mismatch")
    need(design["own_code_hash"] == BASE_CODE_HASH, "Unexpected archived Study 7 source")
    need(design["settings"]["seeds"] == list(SEEDS) and design["settings"]["folds"] == list(FOLDS),
         "Archived seeds/folds differ")
    definition = next(c for c in design["candidates"] if c["id"] == CONTROLS[1])
    need(all(definition[k] == v for k, v in dict(alpha=.06, scope="all", hold=10, end=50,
                                                 schedule="decay", reliability=False, recency=False).items()),
         "Study 7 definition differs from the intended control")
    roles_path = root / "identity_roles.json"
    roles = read_json(roles_path)
    need(obj_hash(roles) == design["roles_hash"], "Identity roles changed")
    hashes = {"experiment_design.json": file_hash(design_path), "selection_lock.json": file_hash(lock_path),
              "identity_roles.json": file_hash(roles_path)}
    # The light export omits individual raw CSVs but includes the strict aggregate.
    # This completion JSON contains hashes, not numerical test results. Read only
    # its strict-validation entry and its binding to the pre-existing lock.
    completion_path = root / "TEST_COMPLETE.json"
    completion = read_json(completion_path)
    need(completion["status"] == "COMPLETE"
         and completion["selection_lock_sha256"] == file_hash(lock_path),
         "Study 7 completion metadata is not bound to its selection lock")
    aggregate_relative = "reports/validation/validation/raw.csv"
    aggregate_path = root / aggregate_relative
    need(completion["test_report_files"].get(aggregate_relative) == file_hash(aggregate_path),
         "Study 7 strict-validation aggregate changed")
    aggregate_rows = [canonical_row(r, roles) for r in read_csv(aggregate_path)
                      if r["variant"] in CONTROLS]
    aggregate_index = index_complete(aggregate_rows, CONTROLS)
    hashes["TEST_COMPLETE.json"] = file_hash(completion_path)
    hashes[aggregate_relative] = file_hash(aggregate_path)

    def locked_file(relative):
        path = root / relative
        digest = file_hash(path)
        need(lock["validation_artifacts"].get(relative) == digest, f"Changed locked validation artifact: {path}")
        hashes[relative] = digest
        return path

    provenance = read_json(locked_file("archived_controls/provenance.json"))
    need(obj_hash(provenance["provenance"]) == design["archived_provenance_hash"],
         "Replay-control provenance changed")
    replay_path = locked_file("archived_controls/validation_raw.csv")
    need(provenance["imported_files_sha256"]["validation_raw.csv"] == file_hash(replay_path),
         "Replay validation import checksum mismatch")
    replay_rows = read_csv(replay_path)
    rows = [canonical_row(r, roles) for r in replay_rows
            if r["variant"] == "fresh_replay" and r["gallery_scope"] == "validation"]
    for row in rows:
        key = (row["variant"], row["seed"], row["fold"], row["source_session"], row["query_session"])
        need(row == aggregate_index[key], "Replay aggregate differs from its locked validation import")
    records = {(int(r["seed"]), int(r["fold"]), r["source_session"]): r
               for r in provenance["provenance"]["checkpoint_records"] if r["variant"] == "fresh_replay"}
    need(len(records) == 45, "Incomplete archived replay checkpoint provenance")
    for row in replay_rows:
        if row["variant"] != "fresh_replay" or row["gallery_scope"] != "validation":
            continue
        source = records[int(row["seed"]), int(row["fold"]), row["source_session"]]
        need(row["source_checkpoint_sha256"] == source["checkpoint_sha256"]
             and int(row["selected_epoch"]) == int(source["selected_epoch"]),
             "Replay validation row differs from recorded checkpoint")
    for seed in SEEDS:
        for fold in FOLDS:
            for stage in STAGES:
                relative = f"runs/seed_{seed:04d}/{CONTROLS[1]}/fold_{fold:02d}/{stage}"
                marker_path = locked_file(relative + "/stage_complete.json")
                marker = read_json(marker_path)
                need(marker["key"]["design_hash"] == lock["design_hash"], "Study 7 stage design changed")
                cp_relative = relative + "/best_checkpoint.pt"
                need(marker["files"]["best_checkpoint.pt"] == lock["checkpoints"].get(cp_relative),
                     "Study 7 checkpoint provenance mismatch")
                evaluation_relative = relative + "/validation/native/complete.json"
                evaluation_path = root / evaluation_relative
                need(file_hash(evaluation_path) == marker["files"]["validation/native/complete.json"],
                     "Study 7 validation completion changed")
                hashes[evaluation_relative] = file_hash(evaluation_path)
                evaluation = read_json(evaluation_path)
                need(evaluation["key"]["phase"] == "validation"
                     and evaluation["key"]["checkpoint_sha256"] == marker["files"]["best_checkpoint.pt"]
                     and evaluation["key"]["design_hash"] == lock["design_hash"],
                     "Study 7 validation provenance mismatch")
                raw_relative = relative + "/validation/native/raw.csv"
                raw_path = root / raw_relative
                need(evaluation["files"]["raw.csv"] == marker["files"]["validation/native/raw.csv"],
                     "Study 7 validation row fingerprints disagree")
                if raw_path.is_file():
                    need(file_hash(raw_path) == evaluation["files"]["raw.csv"], "Study 7 validation metrics changed")
                    hashes[raw_relative] = file_hash(raw_path)
                    selected = [canonical_row(r, roles) for r in read_csv(raw_path) if
                                r["gallery_scope"] == "validation"]
                else:
                    summary_relative = relative + "/training_summary.json"
                    summary_path = root / summary_relative
                    need(file_hash(summary_path) == marker["files"]["training_summary.json"],
                         "Study 7 training summary changed")
                    hashes[summary_relative] = file_hash(summary_path)
                    summary = read_json(summary_path)
                    selected = [r for r in aggregate_rows if r["variant"] == CONTROLS[1]
                                and r["seed"] == seed and r["fold"] == fold and r["source_session"] == stage]
                    need(all(r["selected_epoch"] == int(summary["best_epoch"]) for r in selected),
                         "Study 7 aggregate epoch differs from the locked stage summary")
                need(all(r["variant"] == CONTROLS[1] and r["seed"] == seed and r["fold"] == fold
                         and r["source_session"] == stage for r in selected), "Misfiled Study 7 row")
                for row in selected:
                    key = (row["variant"], seed, fold, stage, row["query_session"])
                    need(row == aggregate_index[key], "Study 7 aggregate and stage metrics differ")
                rows.extend(selected)
    index_complete(rows, CONTROLS)
    return dict(rows=rows, roles=roles, old_design=design,
                provenance=dict(study7_design_hash=obj_hash(design), files=hashes,
                                test_rows_read=False, checkpoint_bytes_required=False))


def settings_from(args):
    root = Path(args.root or PROJECT_ROOT).expanduser().resolve()
    out = Path(args.out or root / "outputs/study8_cst_refinement_v1").expanduser().resolve()
    previous = Path(args.previous_out or root / "outputs/reviewer_three_seeds_parallel").expanduser().resolve()
    study7 = Path(args.study7_out or root / "outputs/distillation_two_studies_v3").expanduser().resolve()
    base = Path(args.base_runner or root / "run_distillation_two_studies.py").expanduser().resolve()
    need(all(out != p and p not in out.parents and out not in p.parents for p in (previous, study7)),
         "OUT must be separate from both archived result trees")
    data = args.data_root or DATA_ROOT
    if data is None and (study7 / "experiment_design.json").is_file():
        data = read_json(study7 / "experiment_design.json")["settings"]["data_root"]
    if data is None or not Path(data).is_dir():
        data = root / "data" if args.data_root is None and DATA_ROOT is None else data
    return dict(root=str(root), out=str(out), previous_out=str(previous), study7_out=str(study7),
                base_runner=str(base), data_root=str(Path(data).expanduser().resolve()),
                seeds=list(SEEDS), folds=list(FOLDS), jobs=args.jobs if args.jobs is not None else JOBS,
                workers=2, threads=1, eval_workers=0, cache_gib=3.0,
                device=args.device or DEVICE, fast_s8=True, pretrained_offline_workers=True,
                progress_interval=15, primary_policy="native")


def print_plan(settings):
    print("Study 8: validation-only refinement; 135 new stage fits (45 separately scheduled chains).")
    print("Reuse: replay-only and Study 7 validation rows, three seeds and five identity folds.")
    print("Keep: fresh students; rolling teacher per candidate; four fixed replay images per old session/identity.")
    print("Checkpoint: original same-session rule. Comparison: six equally weighted forward validation pairs.")
    print(f"Concurrency: {settings['jobs']} chains; workers=2; threads=1. Output: {settings['out']}")
    for candidate in NEW_CANDIDATES:
        dose = sum(alpha_at(candidate, e) for e in range(1, 401))
        print(f"  {candidate['id']}: {candidate['label']}; sum of epoch coefficients={dose:.4f}")
    print("The first two sums (1.18 and 1.17) are nearly equal; loss/gradient influence need not be equal.")
    print("No test inference, no test CSV imports, no automatic test phase.")


def prepare_design(B, R, settings, controls):
    old = controls["old_design"]
    original = read_json(Path(settings["previous_out"]) / "experiment_design.json")
    need(obj_hash(original) == old["original_design_hash"], "Original experiment design changed")
    source = B.source_files(settings["root"])  # includes unchanged original source contract
    for relative, expected in original["source_hashes"].items():
        path = Path(settings["root"]) / relative
        if relative == "run_reviewer_three_seeds.py":
            code = path.read_text(encoding="utf-8").replace("\r\n", "\n")
            observed = hashlib.sha256(re.sub(r"(?m)^MODE\s*=.*$", "MODE = '<phase>'", code).encode()).hexdigest()
        else:
            observed = file_hash(path, normalized=True)
        need(observed == expected, f"Original source changed: {relative}")
    need(R.objhash(R.ROLES) == old["roles_hash"] == obj_hash(controls["roles"]), "Identity folds changed")
    need(settings["seeds"] == original["seeds"] and settings["folds"] == original["folds"], "Seeds/folds changed")
    for current, previous in (("workers", "train_workers"), ("eval_workers", "eval_workers"),
                              ("cache_gib", "cache_eval_gib"), ("fast_s8", "fast_s8")):
        need(settings[current] == original[previous], f"Archived runtime setting differs: {current}")
    execution = read_json(Path(settings["previous_out"]) / "parallel_execution.json")
    need(settings["threads"] == execution["threads"], "CPU threads differ from archived controls")
    need(R.DATA_ROOT.is_dir(), f"Missing image data: {R.DATA_ROOT}; set --data-root")
    data, counts = R.dataset_manifest()
    need(R.objhash(data) == old["dataset_digest"] == original["dataset_digest"], "Dataset bytes/counts changed")
    import timm, torchvision, numpy, PIL, cv2
    versions = dict(torch=R.TORCH.__version__, timm=timm.__version__, torchvision=torchvision.__version__,
                    numpy=numpy.__version__, pillow=PIL.__version__, opencv=cv2.__version__)
    need(versions == old["versions"] == original["versions"],
         f"Use the original CUDA environment. Current={versions}; archived={old['versions']}")
    device_name = R.TORCH.cuda.get_device_name(R.DEVICE_OBJ)
    need(device_name == old["device_name"] == original["device_name"], "Use the original A100 GPU type")
    old_lock = read_json(Path(settings["previous_out"]) / "selection_lock.json")
    need(old_lock["design_hash"] == obj_hash(original), "Original selection lock mismatch")
    teachers = {}
    for seed in SEEDS:
        for fold in FOLDS:
            checkpoint = B.teacher_path(settings, seed, fold)
            need(checkpoint.is_file(), f"Missing initial PST teacher checkpoint: {checkpoint}")
            digest = file_hash(checkpoint)
            relative = checkpoint.relative_to(Path(settings["previous_out"])).as_posix()
            need(digest == old_lock["selected_artifact_hashes"].get(relative)
                 == old["teachers"][f"{seed}/{fold}"]["sha256"], "Initial PST teacher changed")
            marker_path = checkpoint.parent / "reviewer_complete.json"
            marker = read_json(marker_path)
            need(marker["checkpoint_sha256"] == digest
                 and old_lock["selected_artifact_hashes"].get(marker_path.relative_to(
                Path(settings["previous_out"])).as_posix()) == file_hash(marker_path),
                 "Initial PST teacher completion marker changed")
            value = B.trust_load(R, checkpoint)
            B.check_roles(value, R, seed, fold)
            need(value["config"].get("source_session") == "S03", "Initial teacher is not S03")
            teachers[f"{seed}/{fold}"] = dict(path=str(checkpoint), sha256=digest, bytes=checkpoint.stat().st_size)
            del value
    frozen_settings = {k: v for k, v in settings.items() if k not in ("progress_interval", "design_hash")}
    design = dict(version=VERSION, settings=frozen_settings, candidates=list(NEW_CANDIDATES),
                  controls=list(CONTROLS), control_provenance=controls["provenance"],
                  own_code_hash=own_code_hash(), base_code_hash=BASE_CODE_HASH, source_hashes=source,
                  roles_hash=old["roles_hash"], dataset_digest=old["dataset_digest"], versions=versions,
                  device_name=device_name, teachers=teachers, new_fits=135,
                  teacher_chain="same-candidate previous selected native checkpoint; initial PST S03",
                  checkpoint_selection="unchanged native same-session rule",
                  selection_metric="strict temporal validation mAP@5; six pairs then seeds then folds",
                  retrospective_temporal_validation=True, native_rng_protocol_retained=True,
                  replay_kd_random_trajectories_not_bitwise_paired=True,
                  validation_only=True, previously_observed_test_results=True)
    out = Path(settings["out"])
    path = out / "experiment_design.json"
    if path.exists():
        need(read_json(path) == design, "Design/source/data/runtime changed. Restore settings or use a new OUT.")
    else:
        need(not any(out.glob("runs/**/stage_complete.json")), "Completed runs exist without frozen design")
        write_json(path, design)
        write_csv(out / "dataset_manifest.csv", data)
        write_csv(out / "dataset_image_counts.csv", counts)
        write_json(out / "identity_roles.json", R.ROLES)
    settings["design_hash"] = obj_hash(design)
    return design


def tensor_audit(B, device="cpu"):
    import torch
    import torch.nn.functional as F
    device = torch.device(device)
    x = torch.arange(8 * 16, device=device, dtype=torch.float32).reshape(8, 16)
    source = torch.sin(x * .13) + torch.cos(x * .03)
    target = torch.cos(x * .11) + torch.sin(x * .07)
    labels = torch.arange(4, device=device).repeat_interleave(2)
    ages = torch.tensor([0, 29] * 4)
    modes = (False, True) if device.type == "cuda" else (False,)
    records = []
    for amp in modes:
        dtype = torch.float16 if amp else torch.float32
        for candidate in NEW_CANDIDATES[:2]:
            a = source.to(dtype).clone().requires_grad_(True)
            b = source.to(dtype).clone().requires_grad_(True)
            teacher = target.to(dtype).clone().requires_grad_(True)
            with torch.amp.autocast(device_type=device.type, enabled=amp):
                actual, _ = refinement_loss(B, a, teacher, labels, ages, 17, candidate, "S04")
                expected, _ = B.legacy_study_loss(b, teacher.detach(), labels, ages, 17, candidate, "S04")
            ga, gt = torch.autograd.grad(actual, (a, teacher), allow_unused=True)
            gb, = torch.autograd.grad(expected, b)
            need(torch.equal(actual, expected) and torch.equal(ga, gb) and gt is None,
                 "All-sample native loss/gradient equivalence or teacher detachment failed")
        candidate = NEW_CANDIDATES[2]
        student = source.to(dtype).clone().requires_grad_(True)
        teacher = target.to(dtype).clone().requires_grad_(True)
        with torch.amp.autocast(device_type=device.type, enabled=amp):
            actual, info = refinement_loss(B, student, teacher, labels, ages, 17, candidate, "S04")
            cosine = F.cosine_similarity(F.normalize(student, dim=1), F.normalize(teacher.detach(), dim=1), dim=1)
            expected = alpha_at(candidate, 17) * (1 - cosine[ages.to(device) > 0].mean())
        gradient, teacher_gradient = torch.autograd.grad(actual, (student, teacher), allow_unused=True)
        need(torch.equal(actual, expected) and bool((gradient[ages.to(device) == 0] == 0).all()),
             "Replay-only reduction or zero current-sample KD gradient failed")
        need(bool((gradient[ages.to(device) > 0].abs().sum(1) > 0).all()) and teacher_gradient is None,
             "Replay gradient missing or teacher gradient detected")
        need(abs(float(info["total_weight"].mean()) - 1) < 1e-6, "Replay normalization is not active-sample mean")
        empty_student = source.to(dtype).clone().requires_grad_(True)
        with torch.amp.autocast(device_type=device.type, enabled=amp):
            zero, _ = refinement_loss(B, empty_student, teacher, labels, ages * 0, 17, candidate, "S04")
        zero_grad, = torch.autograd.grad(zero, empty_student)
        need(float(zero) == 0 and bool((zero_grad == 0).all()), "Empty-replay gradient must be finite zero")
        records.append(dict(amp=amp, native_all_image_loss_gradient_exact=True,
                            replay_mean_correct=True, no_current_embedding_kd_gradient=True,
                            teacher_detached=True, empty_replay_zero=True))
    return dict(status="PASS", checks=records,
                gradient_scope="KD partial derivative at student embeddings; shared weights/BN still couple samples")


def self_test(B, require_torch=False):
    for candidate in NEW_CANDIDATES:
        peak, end = candidate["alpha"], candidate["end"]
        need(alpha_at(candidate, 1) == alpha_at(candidate, 10) == peak, "Hold boundary failed")
        need(alpha_at(candidate, end) == alpha_at(candidate, 400) == 0, "Stop boundary failed")
        values = [alpha_at(candidate, e) for e in range(1, 401)]
        need(all(a >= b >= 0 for a, b in zip(values, values[1:])), "Decay is not monotone")
    need(math.isclose(sum(alpha_at(NEW_CANDIDATES[0], e) for e in range(1, 401)), 1.18), "Dose check failed")
    need(math.isclose(sum(alpha_at(NEW_CANDIDATES[1], e) for e in range(1, 401)), 1.17), "Dose check failed")
    need(len(PAIRS) == 6 and len(NEW_IDS) * len(SEEDS) * len(FOLDS) * len(STAGES) == 135, "Run count failed")
    result = dict(schedule_boundaries="PASS", nominal_dose_checks="PASS", expected_fits=135)
    try:
        import torch
    except ImportError:
        need(not require_torch, "Tensor audit requires the existing PyTorch training environment")
        result["tensor_audit"] = "NOT RUN: PyTorch unavailable; mandatory on-device before training"
    else:
        result["tensor_audit"] = tensor_audit(B)
    print(json.dumps(result, indent=2))
    return result


def runtime_audit(B, R, settings, design):
    path = Path(settings["out"]) / "runtime_audit.json"
    if path.is_file():
        result = read_json(path)
        need(result["design_hash"] == settings["design_hash"] and result["status"] == "PASS",
             "Runtime audit does not match this design")
        return result
    original_audit = read_json(Path(settings["previous_out"]) / "stride8_equivalence_audit.json")
    original_design = read_json(Path(settings["previous_out"]) / "experiment_design.json")
    need(original_audit["design_hash"] == obj_hash(original_design)
         and original_audit["audit"]["status"] == "PASS", "Original stride-8 audit missing or invalid")
    cfg = B.make_config(R, settings, NEW_CANDIDATES[0], SEEDS[0], FOLDS[0])
    with B.preserved_rng(R):
        native = B.audit_legacy_kd_hooks(R, cfg, SEEDS[0], FOLDS[0], Path(settings["out"]) / "audit")
        scoped = tensor_audit(B, R.DEVICE_OBJ)
    result = dict(status="PASS", design_hash=settings["design_hash"], native_loader_and_loss=native,
                  study8_scoped_loss=scoped, old_stride8_audit_reused=True,
                  no_training_or_test_inference_performed=True)
    write_json(path, result)
    return result


def load_new_rows(B, settings, roles):
    rows, complete, pending = [], [], []
    design_path = Path(settings["out"]) / "experiment_design.json"
    design_hash = obj_hash(read_json(design_path)) if design_path.is_file() else None
    for variant in NEW_IDS:
        candidate_rows, missing = [], []
        for seed in SEEDS:
            for fold in FOLDS:
                for stage in STAGES:
                    folder = B.stage_dir(settings, seed, fold, variant, stage)
                    if not (folder / "stage_complete.json").is_file():
                        missing.append((seed, fold, stage))
                        continue
                    marker = read_json(folder / "stage_complete.json")
                    need(design_hash is not None and marker["key"]["design_hash"] == design_hash,
                         "New stage belongs to a different or missing design")
                    evaluation_path = folder / "validation/native/complete.json"
                    raw_path = folder / "validation/native/raw.csv"
                    need(file_hash(evaluation_path) == marker["files"]["validation/native/complete.json"],
                         "New validation marker changed")
                    evaluation = read_json(evaluation_path)
                    need(evaluation["key"]["phase"] == "validation"
                         and evaluation["key"]["design_hash"] == design_hash
                         and evaluation["key"]["checkpoint_sha256"] == marker["files"]["best_checkpoint.pt"],
                         "New validation provenance mismatch")
                    need(file_hash(raw_path) == marker["files"]["validation/native/raw.csv"]
                         == evaluation["files"]["raw.csv"], "New validation CSV changed")
                    selected = [canonical_row(r, roles) for r in read_csv(raw_path) if
                                r["gallery_scope"] == "validation"]
                    need(all(r["variant"] == variant and r["seed"] == seed and r["fold"] == fold
                             and r["source_session"] == stage for r in selected), "Misfiled new validation row")
                    candidate_rows.extend(selected)
        if missing:
            pending.append(dict(variant=variant, complete_stages=45 - len(missing), required_stages=45))
        else:
            index_complete(candidate_rows, (variant,))
            complete.append(variant)
            rows.extend(candidate_rows)
    return rows, complete, pending


def mean_metric(index, variant, metric, *, seed=None, fold=None, pair=None):
    values = [r[metric] for (v, s, f, a, q), r in index.items() if v == variant
              and (seed is None or s == seed) and (fold is None or f == fold)
              and (pair is None or (a, q) == pair)]
    need(values, "Empty metric slice")
    return 100 * statistics.mean(values)


def report(B, settings, controls, require_all=False):
    design_path = Path(settings["out"]) / "experiment_design.json"
    if design_path.is_file():
        frozen = read_json(design_path)
        need(frozen["control_provenance"] == controls["provenance"],
             "Control provenance differs from the frozen new-study design")
        need(frozen["own_code_hash"] == own_code_hash(), "Reporting code differs from the frozen new-study design")
        need(frozen["base_code_hash"] == BASE_CODE_HASH and frozen["candidates"] == list(NEW_CANDIDATES),
             "Study 8 source or candidate specification differs from the frozen design")
    new, complete, pending = load_new_rows(B, settings, controls["roles"])
    need(not require_all or not pending, "Requested comparison is incomplete; resume train_validate")
    variants, rows = CONTROLS + tuple(complete), controls["rows"] + new
    index = index_complete(rows, variants)
    summary, folds, seeds, pairs, contrasts = [], [], [], [], []
    for variant in variants:
        record = dict(variant=variant, label=LABELS[variant], n_seed_fold_pairs=90)
        for metric in METRICS:
            fold_values = [mean_metric(index, variant, metric, fold=f) for f in FOLDS]
            record[metric + "_mean_percent"] = statistics.mean(fold_values)
            record[metric + "_fold_sd_pp"] = statistics.stdev(fold_values)
        summary.append(record)
        for fold in FOLDS:
            folds.append(
                dict(variant=variant, fold=fold, **{m: mean_metric(index, variant, m, fold=fold) for m in METRICS}))
        for seed in SEEDS:
            seeds.append(
                dict(variant=variant, seed=seed, **{m: mean_metric(index, variant, m, seed=seed) for m in METRICS}))
        for pair in PAIRS:
            pairs.append(dict(variant=variant, source_session=pair[0], query_session=pair[1],
                              gap_days=DAYS[pair[1]] - DAYS[pair[0]],
                              **{m: mean_metric(index, variant, m, pair=pair) for m in METRICS}))
        if variant == "fresh_replay":
            continue
        for reference in CONTROLS:
            if variant == reference:
                continue
            for metric in METRICS:
                deltas = [mean_metric(index, variant, metric, fold=f)
                          - mean_metric(index, reference, metric, fold=f) for f in FOLDS]
                delta = statistics.mean(deltas)
                half = 2.7764451051977987 * statistics.stdev(deltas) / math.sqrt(5)
                contrasts.append(dict(variant=variant, reference=reference, metric=metric,
                                      delta_pp=delta, nominal_ci95_low_pp=delta - half,
                                      nominal_ci95_high_pp=delta + half,
                                      positive_folds=sum(x > 0 for x in deltas), n_folds=5))
    out = Path(settings["out"]) / "reports"
    write_csv(out / "strict_validation_raw.csv", rows)
    for name, value in (("summary.csv", summary), ("by_fold_percent.csv", folds),
                        ("by_seed_percent.csv", seeds), ("by_pair_percent.csv", pairs),
                        ("paired_contrasts.csv", contrasts)):
        write_csv(out / name, value)
    lines = ["# Study 8: strict temporal validation", "", CAPTION, "",
             "| Method | mAP@5 (%) | Image Rank-1 (%) | Mean-score Rank-1 (%) |",
             "|---|---:|---:|---:|"]
    for row in summary:
        cells = [f"{row[m + '_mean_percent']:.3f} � {row[m + '_fold_sd_pp']:.3f}" for m in METRICS]
        lines.append("| " + row["label"] + " | " + " | ".join(cells) + " |")
    if pending:
        lines.extend(["", "## Pending candidates", ""])
        lines.extend(f"- {p['variant']}: {p['complete_stages']}/45 stages complete; not ranked." for p in pending)
    else:
        lines.extend(["",
                      "All three new candidates are complete. Review the paired contrasts and each fold/seed/pair before choosing a method.",
                      "No test comparison has been run or unlocked."])
    lines.extend(["",
                  "Replay-only KD is normalized by replay count. KD gradients are zero for current embedding entries; shared parameters and batch normalization still couple samples.",
                  "The all-image candidates preserve native loss arithmetic. None changes the rolling teacher, replay data, architecture, task loss or checkpoint rule.",
                  ""])
    out.mkdir(parents=True, exist_ok=True)
    (out / "SUMMARY.md").write_text("\n".join(lines), encoding="utf-8")
    review = dict(version=VERSION, controls_complete=True, complete_candidates=complete, pending=pending,
                  all_candidates_complete=not pending, primary="strict temporal validation mAP@5",
                  test_evaluation_allowed=False, control_provenance=controls["provenance"],
                  reports={p.name: file_hash(p) for p in sorted(out.glob("*.csv"))})
    write_json(out / "validation_review.json", review)
    print("\n".join(lines))
    return review


def export_results(settings):
    out = Path(settings["out"])
    need((out / "reports/validation_review.json").is_file(), "Run report or train_validate before export")
    target = out / "study8_validation_results.zip"
    with zipfile.ZipFile(target, "w", compression=zipfile.ZIP_DEFLATED) as archive:
        archive.write(Path(__file__), "code/run_study8_cst_refinement.py")
        archive.write(settings["base_runner"], "code/run_distillation_two_studies.py")
        for path in sorted(out.rglob("*")):
            if not path.is_file() or path == target or path.suffix not in (".json", ".csv", ".md", ".txt", ".log"):
                continue
            relative = path.relative_to(out)
            if any(part.startswith("test") or ".incomplete_" in part for part in relative.parts):
                continue
            archive.write(path, relative.as_posix())
    print(f"[EXPORTED] {target}")
    return target


def worker_main(B, spec_path):
    spec = read_json(spec_path)
    need(spec.get("phase") == "train_validate", "Only validation-training workers are permitted")
    settings = spec["settings"]
    try:
        design = read_json(Path(settings["out"]) / "experiment_design.json")
        need(obj_hash(design) == settings["design_hash"] and design["own_code_hash"] == own_code_hash(),
             "Frozen Study 8 design or wrapper code changed")
        need(B.source_files(settings["root"]) == design["source_hashes"], "Original source changed while jobs queued")
        teacher = design["teachers"][f"{spec['payload']['seed']}/{spec['payload']['fold']}"]
        need(file_hash(teacher["path"]) == teacher["sha256"], "Initial teacher changed")
        R = B.init_runtime(settings)
        result = B.train_chain(R, spec)
        write_json(spec["worker_result"], result)
        write_json(spec["status_path"], result)
    except BaseException as exc:
        write_json(spec["status_path"], dict(job_id=spec.get("job_id"), phase="train_validate",
                                             status="FAILED", error=repr(exc)))
        traceback.print_exc()
        raise


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("command", nargs="?", default=MODE,
                        choices=("plan", "self-test", "audit", "train_validate", "report", "export", "_worker"))
    for name in ("root", "data-root", "previous-out", "study7-out", "base-runner", "out", "device"):
        parser.add_argument("--" + name)
    parser.add_argument("--jobs", type=int)
    parser.add_argument("--require-torch", action="store_true", help="Fail self-test if PyTorch is unavailable")
    parser.add_argument("--spec", help=argparse.SUPPRESS)
    return parser.parse_args()


def main():
    args = parse_args()
    if args.command == "_worker":
        need(args.spec, "Missing worker specification")
        spec = read_json(args.spec)
        B = configure_engine(load_base(spec["settings"]["base_runner"]))
        worker_main(B, args.spec)
        return
    settings = settings_from(args)
    print_plan(settings)
    if args.command == "plan":
        return
    B = configure_engine(load_base(settings["base_runner"]))
    if args.command == "self-test":
        self_test(B, args.require_torch)
        return
    if args.command == "export":
        export_results(settings)
        return
    controls = load_controls(settings)
    out = Path(settings["out"])
    out.mkdir(parents=True, exist_ok=True)
    with B.exclusive_launcher(out):
        if args.command == "report":
            report(B, settings, controls)
            return
        B.validate_parallel_resources(settings)
        R = B.init_runtime(settings)
        design = prepare_design(B, R, settings, controls)
        runtime_audit(B, R, settings, design)
        if args.command == "audit":
            print("[AUDIT PASS] Native loader, all-image KD, replay mask and on-device gradients checked.")
            return
        completed = sum(1 for _ in out.glob("runs/*/*/fold_*/S*/stage_complete.json"))
        required = (max(0, 135 - completed) + 3 * settings["jobs"]) * max(
            t["bytes"] for t in design["teachers"].values()) + 2 * 1024 ** 3
        need(shutil.disk_usage(out).free > required,
             f"Need approximately {required / 1024 ** 3:.1f} GiB free output space")
        B.prime_pretrained_cache(R, settings)
        B.run_parallel(B.job_specs(settings, "train_validate"), settings, "train_validate")
        report(B, settings, controls, require_all=True)
        export_results(settings)
        print("[COMPLETE] Validation comparison saved. No test inference or test CSV import occurred.")


if __name__ == "__main__":
    main()
