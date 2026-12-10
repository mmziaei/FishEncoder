#!/usr/bin/env python3
"""Two new distillation experiments; reuse the five completed studies.
Place beside run_reviewer_three_seeds.py in the existing FishEncoder project.
Default MODE='all': 90 new runs, lock validation selections, then test.
For separate phases run 'train_validate' and then 'test'. 'report', 'plan', 'audit',
'self-test' and 'export' are available. No existing results are modified.
The two new candidates use only training data for weighting.
Previously inspected tests make this an exploratory follow-up, not independent confirmation.
"""
from __future__ import annotations

import argparse
import contextlib
import copy
import csv
import gc
import hashlib
import importlib
import json
import math
import os
import platform
import re
import shutil
import statistics
import sys
import tempfile
import time
import traceback
import zipfile
from collections import Counter, defaultdict
from dataclasses import asdict
from pathlib import Path

# ====================== EDITABLE PYCHARM SETTINGS ======================
MODE = "all"  # report | plan | audit | train_validate | test | all
PROJECT_ROOT = Path(__file__).resolve().parent
DATA_ROOT = None  # reuse original experiment's image location
PREVIOUS_OUT = PROJECT_ROOT / "outputs" / "reviewer_three_seeds_parallel"
FIVE_STUDY_OUT = PROJECT_ROOT / "outputs" / "distillation_five_studies_v2"
OUT = PROJECT_ROOT / "outputs" / "distillation_two_studies_v3"
SEEDS = (42, 123, 2026)
FOLDS = (1, 2, 3, 4, 5)
JOBS = 12
TRAIN_WORKERS = 2
CPU_THREADS = 1
EVAL_WORKERS = 0
CACHE_EVAL_GIB = 3.0
DEVICE = "cuda:0"
FAST_S8 = True
OFFLINE_PRETRAINED_WORKERS = True
PROGRESS_INTERVAL = 15
# ==================== END EDITABLE PYCHARM SETTINGS ====================

VERSION = "3.1.0-two-studies"
ENCODER = "s8_mixstyle_gem_bn"
SESSIONS = ("S03", "S04", "S05", "S06", "S07")
DAYS = dict(zip(SESSIONS, (0, 29, 59, 101, 122)))
STAGES = SESSIONS[1:4]
PAIRS = tuple((s, t) for s in STAGES for t in SESSIONS[SESSIONS.index(s) + 1:])
POLICIES = ("native",)
METRICS = ("image_rank1", "image_mapr", "mean_score_rank1")
CONFIGURATIONS = (
    dict(id="fresh_replay", label="Fresh + replay (reused)", alpha=0., scope="none", schedule="constant", hold=10,
         end=50, reliability=False, recency=False, cached=True),
    dict(id="kd_original", label="Original embedding KD (reused)", alpha=.1, scope="all", schedule="constant", hold=10,
         end=50, reliability=False, recency=False, cached=True),
    dict(id="kd_decay", label="Decaying embedding KD", alpha=.1, scope="all", schedule="decay", hold=10, end=50,
         reliability=False, recency=False, cached=False),
    dict(id="kd_reliable_decay", label="Reliability-weighted decaying KD", alpha=.1, scope="all", schedule="decay",
         hold=10, end=50, reliability=True, recency=False, cached=False),
    dict(id="kd_age_reliable_decay", label="Reliability + replay-age decaying KD", alpha=.1, scope="all",
         schedule="decay", hold=10, end=50, reliability=True, recency=True, cached=False),
)
# Previous completed studies are data-only imports; no rerun or inference.
CONFIGURATIONS = tuple(dict(c, cached=True) for c in CONFIGURATIONS) + (
    dict(id="kd_cross_session_decay", label="Cross-session reliability KD", alpha=.1, scope="all", schedule="decay",
         hold=10, end=50, reliability=True, recency=False, cross_session=True, cached=False),
    dict(id="kd_low_strength_decay", label="Lower-strength decaying KD (0.06)", alpha=.06, scope="all",
         schedule="decay", hold=10, end=50, reliability=False, recency=False, cached=False),
)
CANDIDATE_IDS = tuple(c["id"] for c in CONFIGURATIONS)
OLD_IDS = CANDIDATE_IDS[:5]
NEW_IDS = CANDIDATE_IDS[5:]
LABELS = {c["id"]: c["label"] for c in CONFIGURATIONS}
LABELS.update(selected_kd="Expanded validation-selected KD", selected_any="Expanded validation-selected replay or KD",
              selected_previous_kd="Previous locked KD policy",
              selected_previous_any="Previous locked unrestricted policy")
SOURCE_CONTRACT = {
    "src/main_continual_identity_disjoint_temporal_cv_sixway_ablation_rerun.py": "e6414043ad9c5f507802c501f03c0928b5b43f930fe0bdd39e04ab4c722d933a",
    "src/main_baseline_identity_disjoint_temporal_cv_V6_full_gallery_test_valid_all.py": "fc71cbd45922f569d45314485421fb926de42e81023d2845058f87417fd24245",
    "src/model.py": "7d072c7959b72746376ef5222335401f431222d8395fa18c7673d200de33d285",
    "src/samplers.py": "850430e5dd299a4029a5bd37d426568a54dac1e26e60a5cab3f0f8f365c97ed7",
    "reviewer_s8.py": "f572b3c7e4e140df78f8916f186266eb566fd27452e0be4dd86113e77b52110e",
    "reviewer_eval_cache.py": "1912830e7258f31be6dedf56e2475c0b3f2f275fb08052158b26d6b5b9b5b47a",
}


def need(condition, message):
    if not condition:
        raise RuntimeError(message)


def read_json(path):
    return json.loads(Path(path).read_text(encoding="utf-8-sig"))


def write_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp")
    tmp.write_text(json.dumps(value, indent=2, sort_keys=True, default=str,
                              allow_nan=False), encoding="utf-8")
    os.replace(tmp, path)


def write_csv(path, rows):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    need(bool(rows), f"Refusing an empty report: {path}")
    tmp = path.with_name(path.name + ".tmp")
    keys = list(dict.fromkeys(k for r in rows for k in r))
    with tmp.open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=keys)
        w.writeheader()
        w.writerows(rows)
    os.replace(tmp, path)


def read_csv(path):
    with Path(path).open(newline="", encoding="utf-8-sig") as f:
        return list(csv.DictReader(f))


def append_csv(path, row):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    exists = path.is_file() and path.stat().st_size > 0
    if exists:
        with path.open(newline="", encoding="utf-8") as f:
            keys = next(csv.reader(f))
        need(keys == list(row), f"CSV schema changed: {path}")
    with path.open("a", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(row))
        if not exists:
            w.writeheader()
        w.writerow(row)


def sha256(path, normalized=False):
    h = hashlib.sha256()
    if normalized:
        h.update(Path(path).read_bytes().replace(b"\r\n", b"\n"))
    else:
        with Path(path).open("rb") as f:
            for block in iter(lambda: f.read(1024 * 1024), b""):
                h.update(block)
    return h.hexdigest()


def obj_hash(obj):
    return hashlib.sha256(json.dumps(obj, sort_keys=True, separators=(",", ":"),
                                     default=str, allow_nan=False).encode()).hexdigest()


def own_code_hash():
    source = Path(__file__).read_text(encoding="utf-8").replace("\r\n", "\n")
    source = re.sub(r"(?ms)^# =+ EDITABLE PYCHARM SETTINGS =+.*?^# =+ END EDITABLE PYCHARM SETTINGS =+",
                    "# SETTINGS ARE CAPTURED IN THE EXPERIMENT MANIFEST", source)
    return hashlib.sha256(source.encode()).hexdigest()


def alpha_at(candidate, epoch):
    alpha = float(candidate["alpha"])
    if candidate["schedule"] == "constant":
        return alpha
    need(candidate["schedule"] == "decay", "Unknown KD schedule")
    hold, end = int(candidate["hold"]), int(candidate["end"])
    need(0 <= hold < end, "KD decay requires 0 <= hold < end")
    if epoch <= hold:
        return alpha
    return alpha * max(0., (end - epoch) / (end - hold))


def candidate_for(name):
    return next(c for c in CONFIGURATIONS if c["id"] == name)


def chain_dir(settings, seed, fold, variant):
    return Path(settings["out"]) / "runs" / f"seed_{seed:04d}" / variant / f"fold_{fold:02d}"


def stage_dir(settings, seed, fold, variant, stage):
    return chain_dir(settings, seed, fold, variant) / stage


def source_files(root):
    root = Path(root)
    required = ["run_reviewer_three_seeds.py", "reviewer_reference.json", "reviewer_reports.py", "reviewer_s8.py",
                "reviewer_eval_cache.py"]
    for rel in required:
        need((root / rel).is_file(), f"Missing {root / rel}. Put this one file in the existing FishEncoder project.")
    for rel, expected in SOURCE_CONTRACT.items():
        path = root / rel
        need(path.is_file() and sha256(path, True) == expected,
             f"Training source differs from the uploaded/audited package: {path}. "
             "Restore that archived implementation or adapt this runner to the changed source; do not bypass the check.")
    paths = sorted([*root.joinpath("src").glob("*.py"), *(root / x for x in required)])
    return {p.relative_to(root).as_posix(): sha256(p, True) for p in paths}


def init_runtime(settings):
    # Set these before importing NumPy/Torch/OpenCV in every process.
    for name in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "NUMEXPR_NUM_THREADS",
                 "VECLIB_MAXIMUM_THREADS"):
        os.environ[name] = str(settings["threads"])
    os.environ.setdefault("MPLBACKEND", "Agg")
    root = Path(settings["root"])
    for path in (root, root / "src"):
        if str(path) not in sys.path:
            sys.path.insert(0, str(path))
    try:
        import torch
        import cv2
        R = importlib.import_module("run_reviewer_three_seeds")
    except ImportError as exc:
        raise RuntimeError(
            "Run with the project's existing CUDA Python environment (the one used for the completed experiments). "
            "Do not replace its packages just to run this script.") from exc
    torch.set_num_threads(int(settings["threads"]))
    try:
        torch.set_num_interop_threads(1)
    except RuntimeError:
        pass  # already set before parallel work by the same process
    cv2.setNumThreads(1)
    R.ROOT = root
    R.OUT = Path(settings["out"])
    R.DATA_ROOT = Path(settings["data_root"])
    R.TRAIN_WORKERS = int(settings["workers"])
    R.EVAL_WORKERS = int(settings["eval_workers"])
    R.CACHE_EVAL_GIB = float(settings["cache_gib"])
    R.DEVICE = settings["device"]
    R.FAST_S8 = bool(settings["fast_s8"])
    R.SEEDS = tuple(settings["seeds"])
    R.FOLDS = tuple(settings["folds"])
    R.PST_VARIANTS = (ENCODER,)
    R.CST_VARIANTS = ("fresh_replay", "fresh_replay_distillation")
    R.REF = read_json(root / "reviewer_reference.json")
    R.ROLES, R.IDS = R.identities_from_ref()
    R.init_modules()
    need(R.DEVICE_OBJ.type == "cuda", "Use the CUDA environment and GPU used for the original runs")
    R.CST.REVIEWER_PLATEAU_EPOCHS = ()
    return R


def make_config(R, settings, candidate, seed, fold):
    cfg = R.cfg_from(R.CST.Config, R.REF["cst_configs"]["fresh_replay"],
                     data_root=settings["data_root"],
                     output_root=str(chain_dir(settings, seed, fold, candidate["id"])),
                     baseline_output_root=str(Path(settings["previous_out"])), seed=seed,
                     folds_to_run=(fold,), test_every=0, plot_every=0, save_plot_pdf=False,
                     plots_only=False, overwrite=False, encoder_variant=ENCODER,
                     distill_emb_alpha=float(candidate["alpha"]),
                     num_workers_train=settings["workers"], num_workers_eval=settings["eval_workers"],
                     use_sequential_initialization=False)
    need(cfg.pk_P == 32 and cfg.pk_K == 2 and cfg.emb_dim == 512 and cfg.img_size == 128,
         "Unexpected archived P/K, embedding dimension, or input size")
    need(cfg.replay_selection_mode == "fixed_sorted" and cfg.replay_per_session == 4,
         "This study requires the same fixed four-shot cumulative replay")
    need(cfg.proto_tri_w == 1 and cfg.proto_tri_margin == 1 and cfg.tri_w == cfg.ce_w == cfg.proto_w == 0,
         "Unexpected original task objective")
    return cfg


def teacher_path(settings, seed, fold):
    return (Path(settings["previous_out"]) / f"seed_{seed:04d}" / "pst" /
            "train_S03_val_S03" / ENCODER / f"fold_{fold:02d}" / "best_checkpoint.pt")


def check_roles(ck, R, seed, fold, stage=None):
    need(int(ck["config"]["seed"]) == seed, "Checkpoint training seed mismatch")
    got = {r: sorted(map(str, ck[r + "_identities"])) for r in ("train", "validation", "test")}
    need(got == R.ROLES[str(fold)], "Checkpoint identity roles differ from original folds")
    mapping = {x: i for i, x in enumerate(sorted(R.ROLES[str(fold)]["train"]))}
    need(ck.get("train_identity_to_label") == mapping, "Checkpoint label mapping mismatch")
    if stage is not None:
        need(ck.get("adaptation_session") == stage and int(ck.get("fold", -1)) == fold,
             "Checkpoint adaptation stage/fold mismatch")


def trust_load(R, path):
    # Own experiment checkpoints only. Explicit flag is compatible with torch2.5+.
    return R.TORCH.load(Path(path), map_location="cpu", weights_only=False)


@contextlib.contextmanager
def preserved_rng(R):
    state = R.S8.rng()
    try:
        yield
    finally:
        R.S8.restore(state)


def load_model(R, path, cfg, seed, fold, stage):
    with preserved_rng(R):
        ck = trust_load(R, path)
        check_roles(ck, R, seed, fold, stage)
        need(obj_hash(ck["config"]) == obj_hash(asdict(cfg)), f"Checkpoint config mismatch: {path}")
        model = R.architecture(ENCODER, len(R.ROLES[str(fold)]["train"]), cfg.emb_dim, False, "CST", R.FAST_S8)
        model.load_state_dict(ck["model"], strict=True)
        model = model.to(R.DEVICE_OBJ).eval()
    return model, ck


def atomic_torch_save(R, value, path):
    path = Path(path)
    tmp = path.with_name(path.name + ".tmp")
    R.TORCH.save(value, tmp)
    os.replace(tmp, path)


def subset_embeddings(R, value, ids):
    allowed = set(ids)
    ix = [i for i, x in enumerate(value.identities) if x in allowed]
    return R.BASE.EmbeddingSet(value.embeddings[ix], value.labels[ix],
                               [value.paths[i] for i in ix], [value.identities[i] for i in ix])


def forward_metrics(R, cfg, model, seed, fold, variant, stage, policy, phase,
                    epoch, scopes, details=False):
    need(phase in ("validation", "test"), "Invalid evaluation phase")
    roles = R.ROLES[str(fold)]
    query_ids = roles["validation"] if phase == "validation" else roles["test"]
    galleries = dict(validation=roles["validation"],
                     train_validation=sorted(roles["train"] + roles["validation"]),
                     full_test=R.IDS)
    need(set(scopes) <= ({"validation", "train_validation"} if phase == "validation" else {"full_test"}),
         "Gallery/phase mismatch; test identities cannot be used for validation")
    largest = max(scopes, key=lambda sc: len(galleries[sc]))
    rows, queries, identities = [], [], []
    modes = [(m, m.training) for m in model.modules()]
    with preserved_rng(R), R.TORCH.inference_mode():
        model.eval()
        g_all = R.embedding(R.BASE, cfg, model, stage, cfg.gallery_split, galleries[largest], True)
        gg = {sc: (g_all if sc == largest else subset_embeddings(R, g_all, galleries[sc])) for sc in scopes}
        for target in SESSIONS[SESSIONS.index(stage) + 1:]:
            q = R.embedding(R.BASE, cfg, model, target, cfg.query_split, query_ids)
            for scope, gallery in gg.items():
                m, qr, ir = R.metric(R.BASE, cfg, gallery, q, fold, stage, target, phase)
                meta = dict(variant=variant, seed=seed, fold=fold, source_session=stage,
                            query_session=target, checkpoint_policy=policy,
                            gallery_scope=scope, selected_epoch=int(epoch),
                            n_gallery_identities=len(set(gallery.identities)),
                            n_query_identities=len(set(q.identities)))
                row = {**meta, **m}
                if details:
                    row.update(R.factorial(R.BASE, gallery, q, m, roles))
                    queries.extend({**r, **meta} for r in qr)
                    identities.extend({**r, **meta} for r in ir)
                rows.append(row)
    for module, training in modes:
        module.training = training
    return rows, queries, identities


def evaluation_cache(R, settings, cfg, candidate, seed, fold, stage, folder, policy, phase):
    path = Path(folder) / ("best_checkpoint.pt" if policy == "native" else "best_temporal_checkpoint.pt")
    target = Path(folder) / ("validation" if phase == "validation" else "test") / policy
    scopes = ("validation", "train_validation") if phase == "validation" else ("full_test",)
    key = dict(checkpoint_sha256=sha256(path), policy=policy, phase=phase,
               scopes=list(scopes), design_hash=settings["design_hash"])
    marker = target / "complete.json"
    if marker.is_file():
        saved = read_json(marker)
        need(saved["key"] == key, f"Evaluation settings/checkpoint changed: {target}")
        for rel, digest in saved["files"].items():
            need(sha256(target / rel) == digest, f"Evaluation file changed: {target / rel}")
        return read_csv(target / "raw.csv")
    target.mkdir(parents=True, exist_ok=True)
    model, ck = load_model(R, path, cfg, seed, fold, stage)
    rows, queries, identities = forward_metrics(R, cfg, model, seed, fold, candidate["id"],
                                                stage, policy, phase, ck["epoch"], scopes, details=(phase == "test"))
    write_csv(target / "raw.csv", rows)
    files = ["raw.csv"]
    if phase == "test":
        write_csv(target / "query_results.csv", queries)
        write_csv(target / "identity_results.csv", identities)
        files.extend(["query_results.csv", "identity_results.csv"])
    else:
        # Verify native checkpoint reproduction separately; temporal payloads
        # deliberately have their own selection criterion.
        if policy == "native":
            roles = R.ROLES[str(fold)]
            with preserved_rng(R), R.TORCH.inference_mode():
                gallery = R.embedding(R.BASE, cfg, model, stage, cfg.gallery_split,
                                      sorted(roles["train"] + roles["validation"]), True)
                query = R.embedding(R.BASE, cfg, model, stage, cfg.query_split, roles["validation"])
                m, _, _ = R.metric(R.BASE, cfg, gallery, query, fold, stage, stage, "same_session_check")
            delta = {k: 100 * (m[k] - float(ck["validation_metrics"][k])) for k in METRICS}
            need(all(abs(v) <= .2 for v in delta.values()), f"Native checkpoint reproduction failed: {delta}")
            write_json(target / "same_session_reproduction.json", dict(difference_pp=delta))
            files.append("same_session_reproduction.json")
    write_json(marker, dict(key=key, files={name: sha256(target / name) for name in files}))
    del model, ck
    gc.collect()
    R.TORCH.cuda.empty_cache()
    return rows


def replay_for_stage(R, cfg, stage, train_ids):
    return [item for s in SESSIONS[:SESSIONS.index(stage)]
            for item in R.CST.seed_replay_from_source(cfg, s, train_ids)]


def replay_fingerprint(R, replay):
    return obj_hash([(Path(x.path).relative_to(R.DATA_ROOT).as_posix(), x.identity, x.session) for x in replay])


def stage_key(settings, candidate, seed, fold, stage, cfg, teacher, replay_hash):
    return dict(design_hash=settings["design_hash"], variant=candidate["id"], seed=seed,
                fold=fold, stage=stage, config_hash=obj_hash(asdict(cfg)),
                teacher_sha256=sha256(teacher) if teacher else None, replay_hash=replay_hash)


def grouped_scores(rows, seeds, folds, variants):
    groups = defaultdict(list)
    for row in rows:
        groups[row["variant"], int(row["seed"]), int(row["fold"])].append(row)
    expected = {(v, s, f) for v in variants for s in seeds for f in folds}
    need(set(groups) == expected, "Missing or unexpected variant/seed/fold groups in report")
    per_seed_fold = []
    for variant in variants:
        for seed in seeds:
            for fold in folds:
                rr = groups[variant, seed, fold]
                need(len(rr) == len(PAIRS) and {(r["source_session"], r["query_session"]) for r in rr} == set(PAIRS),
                     f"Missing/duplicate six forward pairs: {variant}/{seed}/{fold}")
                for r in rr:
                    need(all(math.isfinite(float(r[k])) and 0 <= float(r[k]) <= 1 for k in METRICS),
                         "Invalid raw metric")
                per_seed_fold.append(dict(variant=variant, seed=seed, fold=fold, n_pairs=len(rr),
                                          **{k: 100 * statistics.mean(float(r[k]) for r in rr) for k in METRICS}))
    per_fold = [dict(variant=v, fold=f, n_seeds=len(seeds),
                     **{k: statistics.mean(r[k] for r in per_seed_fold if r["variant"] == v and r["fold"] == f)
                        for k in METRICS}) for v in variants for f in folds]
    return per_seed_fold, per_fold


def select_folds(per_fold, folds, candidates):
    selected = {}
    for fold in folds:
        scores = {r["variant"]: float(r["image_mapr"]) for r in per_fold if
                  r["fold"] == fold and r["variant"] in candidates}
        need(set(scores) == set(candidates), "Incomplete validation selection candidates")
        top = max(scores.values())
        winner = next(v for v in candidates if abs(scores[v] - top) <= 1e-10)
        selected[str(fold)] = dict(winner=winner, validation_map5_percent=scores[winner], scores=scores)
    return selected


def paired_ci(values):
    values = list(values)
    need(len(values) == 5, "Five seed-averaged folds required for nominal paired interval")
    mean = statistics.mean(values)
    sd = statistics.stdev(values)
    half = 2.776445105 * sd / math.sqrt(5)
    return dict(n_folds=5, mean_delta_pp=mean, sd_delta_pp=sd,
                nominal_95ci_low_pp=mean - half, nominal_95ci_high_pp=mean + half,
                positive_folds=sum(x > 1e-10 for x in values), negative_folds=sum(x < -1e-10 for x in values))


def aliases(rows, selection):
    extra = []
    for alias, field in (("selected_kd", "kd"), ("selected_any", "any")):
        for row in rows:
            if row["variant"] == selection[field][str(int(row["fold"]))]["winner"]:
                extra.append({**row, "selected_underlying_variant": row["variant"], "variant": alias})
    return rows + extra


def dataset_audit(rows):
    groups = defaultdict(list)
    for row in rows: groups[row["sha256"]].append(row["path"])
    overlap = []
    cross = []
    for digest, paths in groups.items():
        if len(paths) < 2: continue
        identities = {(Path(p).parts[0], Path(p).parts[2]) for p in paths}
        if len(identities) > 1: cross.append(dict(sha256=digest, paths=paths))
        if {Path(p).parts[1] for p in paths} >= {"pool", "support"}:
            overlap.append(dict(sha256=digest, paths=paths))
    return dict(n_images=len(rows), n_unique_hashes=len(groups),
                n_pool_support_duplicate_hashes=len(overlap), pool_support_duplicates=overlap,
                n_cross_identity_or_session_duplicate_hashes=len(cross), cross_identity_or_session_duplicates=cross,
                handling="Data retained unchanged for matched comparison. Same-session overlap is a documented limitation; temporal identity-held-out metrics are primary.")


def prime_pretrained_cache(R, settings):
    """Load exact pretrained backbone once; never fall back to random weights."""
    if not settings.get("pretrained_offline_workers", False):
        return
    with preserved_rng(R):
        try:
            model = R.architecture(ENCODER, len(R.ROLES[str(settings["folds"][0])]["train"]),
                                   512, True, "CST", R.FAST_S8)
        except Exception as exc:
            raise RuntimeError("Could not load/cache the exact ImageNet pretrained encoder. "
                               "Restore access to its existing Hugging Face cache/download before starting workers; "
                               "random initialization is not an acceptable fallback.") from exc
        backbone_hash = _kd_model_digest(model.backbone)
        del model
    record = dict(design_hash=settings["design_hash"], backbone_tensor_sha256=backbone_hash,
                  model_name="convnext_small.fb_in22k_ft_in1k",
                  action="same pretrained model primed in parent; child HF_HUB_OFFLINE=1")
    path = Path(settings["out"]) / "pretrained_cache.json"
    if path.is_file():
        need(read_json(path) == record, "Pretrained backbone bytes changed since this study began")
    else:
        write_json(path, record)
    gc.collect()
    R.TORCH.cuda.empty_cache()
    print("[PRETRAINED CACHE] Verified; workers will use cached weights without Hub metadata requests", flush=True)


# ---------------- Legacy-protocol adaptive embedding KD -----------------
# Lazy imports keep planning/reporting usable without Torch installed.
import contextlib as _kd_contextlib
import copy as _kd_copy
import csv as _kd_csv
import hashlib as _kd_hashlib
import json as _kd_json
import math as _kd_math
from pathlib import Path as _KDPath
from types import SimpleNamespace as _KDSimpleNamespace

_KD_SESSION_DAYS = {'S03': 0, 'S04': 29, 'S05': 59, 'S06': 101, 'S07': 122}


def _kd_need(ok, message):
    if not ok:
        raise RuntimeError(message)


def _kd_alpha(candidate, epoch):
    """One-based, prespecified decay. No fold or future-query information."""
    alpha = float(candidate['alpha'])
    hold, end = int(candidate.get('hold', 10)), int(candidate.get('end', 50))
    _kd_need(alpha >= 0 and 0 <= hold < end, 'Invalid embedding-KD schedule')
    if epoch <= hold:
        return alpha
    if epoch >= end:
        return 0.0
    return alpha * (end - epoch) / (end - hold)


def _kd_recency_factor(stage, source):
    sessions = tuple(_KD_SESSION_DAYS)
    index = sessions.index(stage)
    _kd_need(index > 0 and source in _KD_SESSION_DAYS,
             'Recency KD requires a known adaptation and source session')
    age = _KD_SESSION_DAYS[stage] - _KD_SESSION_DAYS[source]
    _kd_need(age >= 0, 'Future-session images cannot enter training or replay')
    nearest_age = _KD_SESSION_DAYS[stage] - _KD_SESSION_DAYS[sessions[index - 1]]
    return 1.0 if age == 0 else min(1.0, nearest_age / age)


def _kd_jsonable(value):
    if isinstance(value, float) and not _kd_math.isfinite(value):
        return None
    if isinstance(value, dict):
        return {str(k): _kd_jsonable(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [_kd_jsonable(v) for v in value]
    if isinstance(value, _KDPath):
        return str(value)
    return value


def _kd_write_json(path, value):
    path = _KDPath(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + '.tmp')
    temporary.write_text(_kd_json.dumps(_kd_jsonable(value), indent=2, sort_keys=True,
                                        allow_nan=False) + '\n', encoding='utf-8')
    temporary.replace(path)


def _kd_append_csv(path, row):
    path = _KDPath(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    exists = path.exists() and path.stat().st_size > 0
    row = _kd_jsonable(row)
    if exists:
        with path.open(newline='', encoding='utf-8') as handle:
            old_fields = next(_kd_csv.reader(handle))
        _kd_need(old_fields == list(row), 'KD diagnostics columns changed during a run')
    with path.open('a', newline='', encoding='utf-8') as handle:
        writer = _kd_csv.DictWriter(handle, fieldnames=list(row))
        if not exists:
            writer.writeheader()
        writer.writerow(row)


def _kd_tensor_digest(tensor):
    import torch
    value = tensor.detach().cpu().contiguous()
    digest = _kd_hashlib.sha256()
    digest.update(str(value.dtype).encode('ascii'))
    digest.update(str(tuple(value.shape)).encode('ascii'))
    digest.update(value.reshape(-1).view(torch.uint8).numpy().tobytes())
    return digest.hexdigest()


def _kd_model_digest(model):
    digest = _kd_hashlib.sha256()
    for name, value in model.state_dict().items():
        digest.update(name.encode('utf-8'))
        digest.update(_kd_tensor_digest(value).encode('ascii'))
    return digest.hexdigest()


def _kd_same_rng(R, before, after):
    # The supplied audited helper compares Python, NumPy, CPU and CUDA streams.
    return bool(R.S8.same_rng(before, after))


class _KDLegacyMetadataDataset:
    """Append deterministic provenance; call the original image pipeline once."""

    def __init__(self, base, stage):
        self.base = base
        self.records = base.records
        self.targets = base.targets
        self.classes = base.classes
        self.stage = stage
        self.ages = []
        for record in self.records:
            _kd_need(record.session in _KD_SESSION_DAYS, 'Unknown training source session')
            age = _KD_SESSION_DAYS[stage] - _KD_SESSION_DAYS[record.session]
            _kd_need(age >= 0, 'Future-session optimization image detected')
            self.ages.append(int(age))

    def __len__(self):
        return len(self.base)

    def __getitem__(self, index):
        image, label = self.base[index]
        return image, label, self.ages[index]


class _KDLegacyLoaderProxy:
    """Preserve the native (images, labels) trainer API and sampler RNG."""

    def __init__(self, loader, owner):
        self.loader = loader
        self.owner = owner
        self.dataset = loader.dataset
        self.batch_sampler = loader.batch_sampler

    def __len__(self):
        return len(self.loader)

    def __iter__(self):
        state = self.owner.state
        for index, (images, labels, ages) in enumerate(self.loader):
            _kd_need(ages.ndim == 1 and len(ages) == len(labels) == len(images),
                     'Training provenance does not match minibatch')
            state.batch_index = index
            state.ages = ages
            state.batch_labels_cpu = labels
            state.labels = None
            state.samples += int(len(labels))
            state.batches += 1
            for source, age in self.owner.source_ages.items():
                count = int((ages == age).sum().item())
                state.samples_by_source[source] += count
            if index == 0 and state.epoch in self.owner.fingerprint_epochs:
                state.first_batch_sha256 = _kd_tensor_digest(images)
                state.first_labels_sha256 = _kd_tensor_digest(labels)
                state.first_ages_sha256 = _kd_tensor_digest(ages)
            yield images, labels


def _kd_teacher_reliability(teacher_embeddings, labels):
    """Detached, parameter-free leave-one-out identity-margin heuristic.

    Positive prototype excludes the anchor. Other identity prototypes use all
    their batch examples. The gate is NOT a calibrated confidence probability.
    This function sees only optimization minibatch labels, never validation/test.
    """
    import torch
    import torch.nn.functional as functional
    with torch.no_grad(), torch.amp.autocast(device_type=teacher_embeddings.device.type, enabled=False):
        teacher = functional.normalize(teacher_embeddings.detach().float(), dim=1)
        labels = labels.detach().to(device=teacher.device)
        _, inverse, counts = torch.unique(labels, sorted=True, return_inverse=True,
                                          return_counts=True)
        n_classes = int(counts.numel())
        _kd_need(n_classes >= 2 and bool((counts >= 2).all()),
                 'Reliability KD requires at least two identities and two examples per identity')
        sums = teacher.new_zeros((n_classes, teacher.shape[1]))
        sums.index_add_(0, inverse, teacher)
        prototypes = functional.normalize(sums, dim=1)
        positive_prototypes = functional.normalize(sums[inverse] - teacher, dim=1)
        positive = (teacher * positive_prototypes).sum(dim=1).clamp(-1.0, 1.0)
        similarities = teacher @ prototypes.T
        similarities.scatter_(1, inverse[:, None], -float('inf'))
        negative = similarities.max(dim=1).values.clamp(-1.0, 1.0)
        margin = positive - negative
        reliability = (margin / (1.0 - negative + 1e-6)).clamp(0.0, 1.0)
        _kd_need(bool(torch.isfinite(reliability).all()), 'Nonfinite teacher reliability')
        return reliability.detach(), margin.detach()


def _kd_age_weights(ages, stage, device):
    import torch
    sessions = tuple(_KD_SESSION_DAYS)
    index = sessions.index(stage)
    nearest = float(_KD_SESSION_DAYS[stage] - _KD_SESSION_DAYS[sessions[index - 1]])
    ages = ages.to(device=device, dtype=torch.float32, non_blocking=True)
    _kd_need(bool((ages >= 0).all()), 'Negative image age in training')
    return torch.where(ages == 0, torch.ones_like(ages),
                       (nearest / ages.clamp_min(1.0)).clamp(max=1.0)).detach()


def _kd_adaptive_loss(student_embeddings, teacher_embeddings, labels, ages,
                      stage, candidate, alpha):
    """Native cosine arithmetic plus explicitly declared detached weighting.

    The unweighted path is exactly alpha * (1 - cosine.mean()), preserving the
    archived reduction and autocast context. Weight computations use float32;
    their multiplication/reduction is part of the new weighted methods.
    """
    import torch
    import torch.nn.functional as functional
    teacher = functional.normalize(teacher_embeddings, dim=1)
    student = functional.normalize(student_embeddings, dim=1)
    cosine = functional.cosine_similarity(student, teacher, dim=1)
    if candidate.get('reliability', False):
        # Derive only the detached gate in float32 directly from the teacher
        # output. The native autocast cosine path above stays unchanged.
        reliability, margin = _kd_teacher_reliability(teacher_embeddings, labels)
    else:
        reliability, margin = torch.ones_like(cosine, dtype=torch.float32), None
    if candidate.get('recency', False):
        age_weight = _kd_age_weights(ages, stage, cosine.device)
    else:
        age_weight = torch.ones_like(reliability)
    total_weight = reliability * age_weight
    if not candidate.get('reliability', False) and not candidate.get('recency', False):
        result = float(alpha) * (1.0 - cosine.mean())
    else:
        # Dividing by B, rather than sum(weights), intentionally reduces the
        # teacher's total influence when its training-identity margin is weak.
        with torch.amp.autocast(device_type=cosine.device.type, enabled=False):
            result = float(alpha) * (total_weight * (1.0 - cosine.float())).mean()
    _kd_need(bool(torch.isfinite(result)), 'Nonfinite adaptive embedding KD loss')
    return result, dict(cosine=cosine.detach(), reliability=reliability.detach(),
                        age_weight=age_weight.detach(), total_weight=total_weight.detach(),
                        margin=margin)


def legacy_study_loss(student, teacher, labels, ages, epoch, candidate, stage):
    """Public tensor-only loss helper used by training and runtime proofs.

    ``student`` and ``teacher`` are minibatch embeddings, ``ages`` are integer
    days since each training image's source session. Call inside the same
    autocast context as the native trainer. Teacher tensors are always detached.
    Returns (loss, stats), with stable stats keys cosine, reliability, age_weight,
    total_weight, margin and alpha. At alpha zero there is no teacher gradient;
    callers may skip teacher inference entirely and return scalar zero instead.
    """
    alpha = _kd_alpha(candidate, int(epoch))
    result, stats = _kd_adaptive_loss(student, teacher.detach(), labels, ages,
                                      stage, candidate, alpha)
    stats['alpha'] = alpha
    return result, stats


def build_cross_session_bank(owner, teacher):
    """Exact optimization records only, frozen teacher, deterministic eval transform.
    Each reference is a session-specific prototype; anchors never compare to
    their own source session. Additional reference extraction preserves RNG.
    """
    import torch
    import torch.nn.functional as F
    records, mapping = owner.bank_records, owner.bank_mapping
    R, cfg = owner.R, owner.cfg
    sessions = tuple(owner.source_ages)
    prototypes = []
    counts_report = {}
    with owner.preserve_rng(), torch.no_grad():
        for source in sessions:
            subset = [r for r in records if r.session == source]
            _kd_need(set(r.identity for r in subset) == set(mapping),
                     'Prototype bank must have every training identity in each seen session')
            dataset = R.BASE.FishDataset(subset, mapping,
                                         transform=R.BASE.build_eval_transform(cfg.img_size), return_metadata=True)
            loader = torch.utils.data.DataLoader(dataset, batch_size=cfg.batch_size,
                                                 shuffle=False, num_workers=0, pin_memory=True)
            e = R.BASE.collect_embeddings(teacher, loader, R.DEVICE_OBJ, cfg)
            z = F.normalize(e.embeddings.float(), dim=1)
            labels = e.labels.long()
            sums = z.new_zeros((len(mapping), z.shape[1]))
            sums.index_add_(0, labels, z)
            counts = torch.bincount(labels, minlength=len(mapping))
            _kd_need(bool((counts > 0).all()) and bool(torch.isfinite(sums).all()), 'Invalid cross-session bank')
            _kd_need(bool((sums.norm(dim=1) > 1e-8).all()), 'Degenerate teacher prototype')
            prototypes.append(F.normalize(sums, dim=1))
            counts_report[source] = dict(images=len(subset), identities=len(mapping), min_images=int(counts.min()),
                                         max_images=int(counts.max()))
    bank = torch.stack(prototypes).to(R.DEVICE_OBJ).detach()
    _kd_need(len(sessions) >= 2, 'Cross-session reliability requires at least two seen sessions')
    # For each anchor source, average equal-weight normalized prototypes from
    # all other seen sources. No anchor's own source can enter its reference.
    refs = torch.stack([F.normalize(torch.cat((bank[:i], bank[i + 1:]), 0).mean(0), dim=1)
                        for i in range(len(sessions))]).detach()
    _kd_write_json(owner.folder / 'cross_session_bank.json', dict(sessions=list(sessions), counts=counts_report,
                                                                  prototype_sha256=_kd_tensor_digest(bank),
                                                                  reference_sha256=_kd_tensor_digest(refs),
                                                                  rule='equal session weight, exclude anchor source; training records only',
                                                                  preprocessing='native deterministic evaluation transform; no extra images',
                                                                  teacher_frozen=True,
                                                                  validation_or_test_ids_used=False))
    return refs


def cross_session_gate(teacher_embeddings, labels, ages, refs, source_ages):
    import torch
    import torch.nn.functional as F
    with torch.no_grad(), torch.amp.autocast(device_type=teacher_embeddings.device.type, enabled=False):
        z = F.normalize(teacher_embeddings.detach().float(), dim=1)
        labels = labels.to(z.device).long()
        ages = ages.to(z.device)
        group = (ages[:, None] == ages.new_tensor(list(source_ages.values()))[None, :])
        _kd_need(bool((group.sum(1) == 1).all()), 'Invalid source in cross-session gate')
        # [batch, seen source, identity], then gather source-specific reference.
        all_scores = torch.einsum('bd,scd->bsc', z, refs.float())
        scores = all_scores[torch.arange(len(z), device=z.device), group.long().argmax(1)]
        pos = scores.gather(1, labels[:, None]).squeeze(1).clamp(-1, 1)
        scores.scatter_(1, labels[:, None], -float('inf'))
        neg = scores.max(1).values.clamp(-1, 1)
        margin = pos - neg
        gate = (margin / (1 - neg + 1e-6)).clamp(0, 1)
        _kd_need(bool(torch.isfinite(gate).all()), 'Nonfinite cross-session gate')
        return gate.detach(), margin.detach()


def extended_study_loss(student, teacher, labels, ages, epoch, candidate, stage, owner):
    import torch
    import torch.nn.functional as F
    if not candidate.get('cross_session'):
        return legacy_study_loss(student, teacher, labels, ages, epoch, candidate, stage)
    alpha = _kd_alpha(candidate, epoch)
    with torch.amp.autocast(device_type=student.device.type, enabled=False):
        z = F.normalize(student.float(), dim=1)
        t = F.normalize(teacher.detach().float(), dim=1)
        cosine = F.cosine_similarity(z, t, dim=1)
        reliability, margin = cross_session_gate(t, labels, ages, owner.cross_refs, owner.source_ages)
        contribution = alpha * reliability * (1.0 - cosine)
        loss = contribution.mean()
    _kd_need(bool(torch.isfinite(loss)), 'Nonfinite cross-session KD loss')
    return loss, dict(cosine=cosine.detach(), reliability=reliability.detach(),
                      age_weight=torch.ones_like(reliability), total_weight=reliability.detach(),
                      margin=margin.detach(), alpha=alpha, contribution=contribution.detach())


def audit_legacy_kd_equivalence(R, device=None):
    """On-device loss/gradient checks supporting exact S04 computation reuse.

    This does not train a control again. It verifies the native unweighted
    arithmetic and that recency is an identity transform at S04, in FP32 and
    the configured CUDA autocast path. It leaves all RNG streams unchanged.
    """
    import torch
    import torch.nn.functional as functional
    device = device or R.DEVICE_OBJ
    before = R.S8.rng()
    records = []
    try:
        # Analytic inputs avoid introducing random draws in an audit itself.
        base = torch.arange(64 * 32, device=device, dtype=torch.float32).reshape(64, 32)
        student_values = torch.sin(base * .037) + .3 * torch.cos(base * .011)
        labels = torch.arange(32, device=device).repeat_interleave(2)
        teacher_values = functional.one_hot(labels, num_classes=32).float() + .03 * torch.cos(base * .017)
        ages = torch.tensor([0, 29] * 32, device='cpu')
        modes = (False, True) if device.type == 'cuda' else (False,)
        for amp in modes:
            source = student_values.to(torch.float16 if amp else torch.float32)
            target = teacher_values.to(source.dtype)
            reference_student = source.clone().requires_grad_(True)
            modified_student = source.clone().requires_grad_(True)
            candidate = dict(id='audit_decay', alpha=.1, hold=10, end=50,
                             reliability=False, recency=False)
            with torch.amp.autocast(device_type=device.type, enabled=amp):
                reference = .1 * (1.0 - functional.cosine_similarity(
                    functional.normalize(reference_student, dim=1),
                    functional.normalize(target, dim=1), dim=1).mean())
                modified, _ = _kd_adaptive_loss(modified_student, target, labels, ages,
                                                'S04', candidate, .1)
            gradient_ref, = torch.autograd.grad(reference, reference_student)
            gradient_new, = torch.autograd.grad(modified, modified_student)
            _kd_need(torch.equal(reference, modified) and torch.equal(gradient_ref, gradient_new),
                     'Native cosine loss/gradient arithmetic equivalence failed')
            reliable = dict(candidate, id='audit_reliable', reliability=True)
            recent = dict(reliable, id='audit_recent', recency=True)
            a = source.clone().requires_grad_(True)
            b = source.clone().requires_grad_(True)
            with torch.amp.autocast(device_type=device.type, enabled=amp):
                loss_a, info_a = _kd_adaptive_loss(a, target, labels, ages, 'S04', reliable, .1)
                loss_b, info_b = _kd_adaptive_loss(b, target, labels, ages, 'S04', recent, .1)
            grad_a, = torch.autograd.grad(loss_a, a)
            grad_b, = torch.autograd.grad(loss_b, b)
            _kd_need(bool((info_b['age_weight'] == 1).all()), 'S04 recency factors must all be one')
            _kd_need(torch.equal(loss_a, loss_b) and torch.equal(grad_a, grad_b),
                     'S04 reliability/recency loss-gradient equivalence failed')
            _kd_need(bool((info_a['reliability'] >= 0).all()) and
                     bool((info_a['reliability'] <= 1).all()) and
                     bool((info_a['reliability'] > 0).any()),
                     'Reliability audit must have bounded, nontrivial positive gates')
            _kd_need(_kd_alpha(candidate, 1) == _kd_alpha(candidate, 10) == .1 and
                     _kd_alpha(candidate, 50) == _kd_alpha(candidate, 100) == 0.,
                     'KD schedule boundary audit failed')
            records.append(dict(amp=amp, native_cosine_exact=True,
                                s04_recency_identity=True, s04_loss_gradient_exact=True))
        return dict(status='PASS', checks=records,
                    reuse_scope='S04, identical seed/fold/teacher/data/native training protocol')
    finally:
        R.S8.restore(before)


def audit_legacy_kd_hooks(R, cfg, seed, fold, folder):
    """Verify the metadata wrapper and declared KD arithmetic without retraining.

    Uses one native and one wrapped CPU minibatch with identical reset streams,
    shuts down the temporary DataLoader worker pools, then runs tensor-only
    FP32/AMP loss-and-gradient comparisons on the configured device. No optimizer
    step or validation/test query is performed. The entire audit restores RNG.
    """
    import torch
    folder = _KDPath(folder)
    folder.mkdir(parents=True, exist_ok=True)
    before = R.S8.rng()
    original_loader = R.CST.make_train_loader
    stage = 'S04'
    train_ids = R.ROLES[str(int(fold))]['train']
    replay = R.CST.seed_replay_from_source(cfg, 'S03', train_ids)
    candidate = dict(id='audit_legacy_decay', alpha=float(cfg.distill_emb_alpha),
                     hold=10, end=50, reliability=False, recency=False)
    owner = LegacyKDStudyHooks(R, cfg, candidate, seed, fold, stage, folder)
    owner.original_make_train_loader = original_loader

    def first_batch(wrapped):
        R.BASE.set_seed(int(seed) + int(fold))
        loader, mapping = (owner._train_loader(cfg, stage, train_ids, replay)
                           if wrapped else original_loader(cfg, stage, train_ids, replay))
        base_loader = loader.loader if wrapped else loader
        iterator = iter(loader)
        try:
            images, labels = next(iterator)
            result = (images.clone(), labels.clone(), mapping, R.S8.rng())
        finally:
            # Native torch2.5 DataLoader has no public close method. Shut down
            # these audit-only persistent pools before constructing the next.
            native_iterator = getattr(base_loader, '_iterator', None)
            if native_iterator is None:
                native_iterator = iterator if not wrapped else None
            shutdown = getattr(native_iterator, '_shutdown_workers', None)
            if callable(shutdown):
                shutdown()
            close = getattr(iterator, 'close', None)
            if callable(close):
                close()
            del iterator, loader, base_loader
        return result

    try:
        native_images, native_labels, native_mapping, native_after = first_batch(False)
        wrapped_images, wrapped_labels, wrapped_mapping, wrapped_after = first_batch(True)
        _kd_need(torch.equal(native_images, wrapped_images),
                 'Metadata wrapper changed native augmented first minibatch')
        _kd_need(torch.equal(native_labels, wrapped_labels) and native_mapping == wrapped_mapping,
                 'Metadata wrapper changed native labels or identity mapping')
        _kd_need(_kd_same_rng(R, native_after, wrapped_after),
                 'Metadata wrapper changed main-process RNG after first minibatch')
        tensor_checks = audit_legacy_kd_equivalence(R)
        result = dict(status='PASS', native_loader_first_batch_exact=True,
                      native_loader_first_labels_exact=True,
                      native_loader_rng_after_first_batch_exact=True,
                      tensor_checks=tensor_checks,
                      limitation='One real data batch and tensor loss/gradient checks, not a repeated full training run')
        _kd_write_json(folder / 'legacy_kd_hook_audit.json', result)
        return result
    finally:
        R.S8.restore(before)


class LegacyKDStudyHooks:
    """Modify KD only while retaining the archived training random streams.

    No generator, worker initializer, sampler, teacher loader, seed function,
    checkpoint-selection rule, early-stopping rule or task loss is replaced.
    The new Dataset field is deterministic provenance. Cloning the unstarted
    native DataLoader is checked not to advance any global RNG stream.
    """
    fingerprint_epochs = (1, 4, 10, 30, 50, 80, 100)

    def __init__(self, R, cfg, candidate, seed, fold, stage, folder, after_epoch=None):
        self.R, self.cfg = R, cfg
        self.candidate = dict(candidate)
        self.seed, self.fold, self.stage = int(seed), int(fold), str(stage)
        self.folder = _KDPath(folder)
        self.after_epoch = after_epoch
        self.originals = []
        self.cross_refs = None
        sessions = tuple(_KD_SESSION_DAYS)
        self.source_ages = {source: _KD_SESSION_DAYS[stage] - _KD_SESSION_DAYS[source]
                            for source in sessions[:sessions.index(stage) + 1]}
        self.state = _KDSimpleNamespace(model=None, epoch=0, initial_sha256=None,
                                        candidate=dict(candidate), seed=self.seed, fold=self.fold, stage=self.stage,
                                        folder=self.folder, scaler=None)
        self._reset_epoch(0)

    def _reset_epoch(self, epoch):
        state = self.state
        state.epoch = int(epoch)
        state.alpha = _kd_alpha(self.candidate, epoch)
        state.batch_index = -1
        state.batches = state.samples = state.teacher_forward_batches = 0
        state.ages = state.labels = state.batch_labels_cpu = None
        state.samples_by_source = {source: 0 for source in self.source_ages}
        state.teacher_stats = None
        state.optimizer_attempts = state.optimizer_calls = state.amp_skipped_steps = 0
        state.scale_decreases = 0
        state.first_batch_sha256 = state.first_labels_sha256 = state.first_ages_sha256 = None

    def _patch(self, obj, name, replacement):
        self.originals.append((obj, name, getattr(obj, name)))
        setattr(obj, name, replacement)

    @_kd_contextlib.contextmanager
    def preserve_rng(self):
        before = self.R.S8.rng()
        try:
            yield
        finally:
            self.R.S8.restore(before)

    def _train_loader(self, cfg, adaptation_session, train_ids, replay_items):
        import torch
        R = self.R
        _kd_need(adaptation_session == self.stage, 'Training stage changed')
        allowed = set(map(str, R.ROLES[str(self.fold)]['train']))
        _kd_need(set(map(str, train_ids)) == allowed, 'Training identities changed')
        native, mapping = self.original_make_train_loader(cfg, adaptation_session, train_ids, replay_items)
        _kd_need(all(record.identity in allowed for record in native.dataset.records),
                 'Optimization records include validation/test identities')
        _kd_need(all(record.session == self.stage or
                     _KD_SESSION_DAYS[record.session] < _KD_SESSION_DAYS[self.stage]
                     for record in native.dataset.records), 'Future replay image detected')
        self.bank_records = tuple(native.dataset.records)
        self.bank_mapping = dict(mapping)
        before = R.S8.rng()
        dataset = _KDLegacyMetadataDataset(native.dataset, adaptation_session)
        # Copy the actual native loader settings. Do not iterate the unused
        # original loader: that would consume the historical worker seed stream.
        kwargs = dict(batch_sampler=native.batch_sampler, num_workers=native.num_workers,
                      collate_fn=native.collate_fn, pin_memory=native.pin_memory,
                      timeout=native.timeout, worker_init_fn=native.worker_init_fn,
                      multiprocessing_context=native.multiprocessing_context,
                      generator=native.generator, persistent_workers=native.persistent_workers)
        if native.num_workers > 0:
            kwargs['prefetch_factor'] = native.prefetch_factor
        if getattr(native, 'pin_memory_device', ''):
            kwargs['pin_memory_device'] = native.pin_memory_device
        # in_order is absent from torch2.5. Copy it only on newer installed APIs.
        if hasattr(native, 'in_order'):
            kwargs['in_order'] = native.in_order
        loader = torch.utils.data.DataLoader(dataset, **kwargs)
        after = R.S8.rng()
        _kd_need(_kd_same_rng(R, before, after),
                 'Metadata DataLoader construction changed RNG; archived protocol cannot be reused')
        _kd_need(loader.generator is native.generator and
                 loader.batch_sampler is native.batch_sampler and
                 loader.worker_init_fn is native.worker_init_fn,
                 'Native DataLoader stream controls changed')
        manifest = [dict(path=_KDPath(r.path).resolve().relative_to(_KDPath(cfg.data_root).resolve()).as_posix(),
                         identity=r.identity, session=r.session)
                    for r in native.dataset.records]
        _kd_write_json(self.folder / 'training_protocol.json', dict(
            data_records_sha256=_kd_hashlib.sha256(_kd_json.dumps(manifest, sort_keys=True).encode()).hexdigest(),
            n_images=len(manifest), n_replay_images=sum(r['session'] != self.stage for r in manifest),
            effective_batch_size=cfg.pk_P * cfg.pk_K,
            data_loader='native sampler/generator/worker settings; deterministic metadata wrapper',
            loader_construction_rng_unchanged=True, teacher_loader='unchanged native loader',
            teacher_loading_preserves_rng=False,
            note='Retains archived KD-path RNG behavior. This does not retroactively establish paired replay/KD trajectories.'))
        return _KDLegacyLoaderProxy(loader, self), mapping

    def _record_teacher_stats(self, info):
        import torch
        state = self.state
        with torch.no_grad(), torch.amp.autocast(device_type=info['cosine'].device.type, enabled=False):
            cosine = info['cosine'].float()
            n = len(cosine)
            ages = state.ages.to(cosine.device, dtype=torch.float32, non_blocking=True)
            group_ages = cosine.new_tensor(list(self.source_ages.values()))
            masks = (ages[:, None] == group_ages[None, :]).float()
            _kd_need(bool((masks.sum(1) == 1).all()), 'Unrecognized minibatch source age')
            margin = info['margin'] if info['margin'] is not None else torch.zeros_like(cosine)
            features = torch.stack((torch.ones_like(cosine), 1.0 - cosine,
                                    info['reliability'], info['age_weight'], info['total_weight'],
                                    (info['reliability'] == 0).float(), (margin <= 0).float(), margin,
                                    info.get('contribution',
                                             float(state.alpha) * info['total_weight'] * (1.0 - cosine))), dim=1)
            sums = masks.T @ features
            state.teacher_stats = sums if state.teacher_stats is None else state.teacher_stats + sums
            state.teacher_forward_batches += 1

    def _epoch_finished(self, row):
        state = self.state
        _kd_need(int(row['epoch']) == state.epoch, 'Epoch diagnostics out of sync')
        groups = state.teacher_stats.detach().cpu().tolist() if state.teacher_stats is not None else None
        totals = [sum(x[i] for x in groups) for i in range(9)] if groups else None
        active_n = totals[0] if totals else 0
        mean = lambda index: totals[index] / active_n if active_n else None
        task, weighted = float(row['task_loss']), float(row['distillation_loss'])
        age_mean = (sum(state.samples_by_source[s] * (_kd_recency_factor(self.stage, s)
                                                      if self.candidate.get('recency', False) else 1.0) for s in
                        self.source_ages)
                    / state.samples if state.samples else None)
        diagnostic = dict(candidate=self.candidate['id'], seed=self.seed, fold=self.fold,
                          stage=self.stage, epoch=state.epoch, alpha=state.alpha,
                          reliability_enabled=int(bool(self.candidate.get('reliability', False))),
                          recency_enabled=int(bool(self.candidate.get('recency', False))),
                          task_loss=task, weighted_kd_loss=weighted,
                          loss_family='direct_cosine',
                          effective_alpha_interpretation='nominal alpha times mean gate; not gradient influence',
                          weighted_kd_to_task_scalar_ratio=weighted / task if task > 0 else None,
                          raw_kd_loss_on_teacher_evaluated_samples=mean(1),
                          teacher_student_mean_cosine=(1.0 - mean(1)) if active_n else None,
                          mean_reliability=mean(2), mean_age_weight=age_mean,
                          mean_total_weight=mean(4), effective_alpha=(state.alpha * mean(4)) if active_n else 0.0,
                          zero_reliability_fraction=mean(5),
                          nonpositive_teacher_margin_fraction=mean(6) if self.candidate.get('reliability',
                                                                                            False) else None,
                          mean_teacher_identity_margin=mean(7) if self.candidate.get('reliability', False) else None,
                          samples=state.samples, replay_samples=state.samples - state.samples_by_source[self.stage],
                          teacher_evaluated_samples=active_n, teacher_forward_batches=state.teacher_forward_batches,
                          optimizer_step_attempts=state.optimizer_attempts, optimizer_step_calls=state.optimizer_calls,
                          amp_skipped_optimizer_steps=state.amp_skipped_steps,
                          amp_scale_decreases=state.scale_decreases,
                          amp_scale_end=float(state.scaler.get_scale()) if state.scaler is not None else None,
                          first_augmented_batch_sha256=state.first_batch_sha256,
                          first_labels_sha256=state.first_labels_sha256,
                          first_source_age_sha256=state.first_ages_sha256,
                          epoch_time_sec=float(row['epoch_time_sec']),
                          epoch_time_scope='native_training_loop_with_diagnostics_excludes_validation',
                          same_session_map5_percent=100 * float(row['val_image_mapr']),
                          native_selection_reason=row['selection_reason'])
        _kd_append_csv(self.folder / 'distillation_diagnostics.csv', diagnostic)
        for index, (source, age) in enumerate(self.source_ages.items()):
            values = groups[index] if groups else [0.0] * 9
            n = values[0]
            _kd_append_csv(self.folder / 'kd_by_source_session.csv', dict(
                candidate=self.candidate['id'], seed=self.seed, fold=self.fold, stage=self.stage,
                epoch=state.epoch, source_session=source, age_days=age,
                samples=state.samples_by_source[source], teacher_evaluated_samples=n,
                mean_teacher_cosine_error=values[1] / n if n else None,
                mean_reliability=values[2] / n if n else None,
                recency_factor=_kd_recency_factor(self.stage, source) if self.candidate.get('recency', False) else 1.0,
                mean_total_weight=values[4] / n if n else None,
                effective_alpha=state.alpha * values[4] / n if n else 0.0,
                zero_reliability_fraction=values[5] / n if n else None,
                nonpositive_teacher_margin_fraction=values[6] / n if n and self.candidate.get('reliability',
                                                                                              False) else None,
                mean_teacher_margin=values[7] / n if n and self.candidate.get('reliability', False) else None,
                kd_loss_contribution_to_whole_batch=values[8] / active_n if active_n else 0.0))
        _kd_write_json(self.folder / 'kd_progress.json', dict(status='epoch_complete', **diagnostic))
        if self.after_epoch is not None:
            modes = [(module, bool(module.training)) for module in state.model.modules()]
            try:
                with self.preserve_rng():
                    self.after_epoch(state, row)
            finally:
                for module, training in modes:
                    module.training = training
        state.labels = state.ages = state.batch_labels_cpu = None

    def __enter__(self):
        import torch
        owner, R, state = self, self.R, self.state
        candidate = self.candidate
        _kd_need(not self.cfg.use_sequential_initialization, 'Focused study requires fresh students')
        _kd_need(self.cfg.replay_selection_mode == 'fixed_sorted', 'Fixed-sorted replay is required')
        _kd_need(float(candidate['alpha']) > 0 and
                 abs(float(self.cfg.distill_emb_alpha) - float(candidate['alpha'])) <= 1e-12,
                 'Native config must record the positive peak KD coefficient')
        _kd_need(not candidate.get('recency', False) or candidate.get('reliability', False),
                 'The nested recency study must also enable reliability')
        _kd_need(self.cfg.test_every == 0, 'Test queries are forbidden during training')
        self.folder.mkdir(parents=True, exist_ok=True)
        self.original_make_train_loader = R.CST.make_train_loader
        old_warmup = R.BASE.warmup_gem_p
        old_proto = R.BASE.prototypical_triplet_loss
        old_append = R.BASE.append_csv
        old_payload = R.CST.checkpoint_payload
        original_scaler = torch.amp.GradScaler

        class AdaptiveDistiller:
            def __init__(self, teacher, embedding_weight):
                _kd_need(abs(float(embedding_weight) - float(candidate['alpha'])) <= 1e-12,
                         'KD peak coefficient mismatch')
                # Exact native teacher construction: no RNG restoration or new
                # model construction is inserted into the archived teacher path.
                self.teacher = _kd_copy.deepcopy(teacher).eval().requires_grad_(False)
                self.embedding_weight = float(embedding_weight)
                if candidate.get('cross_session'):
                    owner.cross_refs = build_cross_session_bank(owner, self.teacher)

            def loss(self, student_embeddings, images):
                if state.alpha == 0.0:
                    return student_embeddings.new_zeros(())
                _kd_need(state.ages is not None and state.labels is not None and
                         len(state.ages) == len(state.labels) == len(images),
                         'KD labels or provenance are missing/stale')
                _kd_need(not self.teacher.training, 'KD teacher entered training mode')
                with torch.no_grad():
                    teacher_embeddings = self.teacher.forward_embed_bn(images)
                result, info = extended_study_loss(student_embeddings, teacher_embeddings,
                                                   state.labels, state.ages, state.epoch, candidate, owner.stage, owner)
                owner._record_teacher_stats(info)
                return result

        class InstrumentedGradScaler(original_scaler):
            def __init__(self, *args, **kwargs):
                super().__init__(*args, **kwargs)
                state.scaler = self

            def step(self, optimizer, *args, **kwargs):
                _kd_need(not getattr(optimizer, '_step_supports_amp_scaling', False),
                         'Custom AMP-aware optimizer needs a separate skip counter')
                previous_step = optimizer.step
                calls = 0

                def observed_step(*a, **kw):
                    nonlocal calls
                    calls += 1
                    return previous_step(*a, **kw)

                optimizer.step = observed_step
                try:
                    result = super().step(optimizer, *args, **kwargs)
                finally:
                    optimizer.step = previous_step
                state.optimizer_attempts += 1
                state.optimizer_calls += calls
                state.amp_skipped_steps += int(calls == 0)
                return result

            def update(self, new_scale=None):
                before = float(self.get_scale())
                result = super().update(new_scale)
                state.scale_decreases += int(float(self.get_scale()) < before)
                return result

        def warmup(model, epoch_index, *args, **kwargs):
            owner._reset_epoch(int(epoch_index) + 1)
            state.model = model
            if state.initial_sha256 is None:
                state.initial_sha256 = _kd_model_digest(model)
                _kd_write_json(owner.folder / 'initial_student.json', dict(
                    sha256=state.initial_sha256, seed=owner.seed, fold=owner.fold,
                    stage=owner.stage, candidate=candidate['id'],
                    scope='complete state_dict before first GeM warmup'))
            return old_warmup(model, epoch_index, *args, **kwargs)

        def proto_loss(embeddings, labels, *args, **kwargs):
            result = old_proto(embeddings, labels, *args, **kwargs)
            _kd_need(bool(torch.isfinite(result)), 'Nonfinite native task loss')
            state.labels = labels
            return result

        def append(path, row, *args, **kwargs):
            result = old_append(path, row, *args, **kwargs)
            if _KDPath(path).resolve() == (owner.folder / 'training_history.csv').resolve():
                owner._epoch_finished(row)
            return result

        def checkpoint_payload(*args, **kwargs):
            result = dict(old_payload(*args, **kwargs))
            result.update(distillation_spec=dict(candidate), checkpoint_policy='native',
                          distillation_hook_version='3.0',
                          rng_protocol='archived native sampler, worker seeds and teacher loading unchanged',
                          reliability_definition=(
                              'cross-session training-only prototype gate, excluding anchor source' if candidate.get(
                                  'cross_session') else 'detached leave-one-out minibatch teacher identity margin, clipped [0,1]'),
                          recency_definition='current=1; historical=min(1,previous-session-gap/image-age)',
                          weighted_reduction='whole-minibatch mean; not normalized by sum of weights')
            return result

        try:
            self._patch(R.CST, 'make_train_loader', self._train_loader)
            self._patch(R.CST, 'Distiller', AdaptiveDistiller)
            self._patch(R.CST, 'checkpoint_payload', checkpoint_payload)
            self._patch(R.BASE, 'warmup_gem_p', warmup)
            self._patch(R.BASE, 'prototypical_triplet_loss', proto_loss)
            self._patch(R.BASE, 'append_csv', append)
            self._patch(R.BASE, 'plot_fold_training_curves', lambda *a, **kw: None)
            self._patch(torch.amp, 'GradScaler', InstrumentedGradScaler)
        except BaseException:
            self.__exit__(None, None, None)
            raise
        return self

    def __exit__(self, exc_type, exc_value, traceback):
        for obj, name, original in reversed(self.originals):
            setattr(obj, name, original)
        self.originals.clear()
        self.state.model = self.state.scaler = None
        self.state.teacher_stats = self.state.labels = self.state.ages = None
        self.state.batch_labels_cpu = None
        return False


# ---------------- Standard-library process scheduler ----------------
import contextlib as _sp_contextlib
import datetime as _sp_datetime
import json as _sp_json
import math as _sp_math
import os as _sp_os
import signal as _sp_signal
import subprocess as _sp_subprocess
import sys as _sp_sys
import time as _sp_time
from pathlib import Path as _sp_Path


def _sp_write_json(path, value):
    path = _sp_Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_name(path.name + '.scheduler.tmp')
    temp.write_text(_sp_json.dumps(value, indent=2, allow_nan=False, default=str) + '\n', encoding='utf-8')
    _sp_os.replace(temp, path)


def _sp_read_json(path):
    return _sp_json.loads(_sp_Path(path).read_text(encoding='utf-8-sig'))


def _sp_number(value):
    try:
        value = float(value)
        return value if _sp_math.isfinite(value) else None
    except (TypeError, ValueError):
        return None


def _sp_cpu_budget():
    n = len(_sp_os.sched_getaffinity(0)) if hasattr(_sp_os, 'sched_getaffinity') else (_sp_os.cpu_count() or 1)
    try:
        quota, period = _sp_Path('/sys/fs/cgroup/cpu.max').read_text().split()
        if quota != 'max':
            n = min(n, max(1, int(quota) // int(period)))
    except (OSError, ValueError):
        pass
    return n


def _sp_available_ram():
    values = []
    try:
        lines = _sp_Path('/proc/meminfo').read_text().splitlines()
        values.append(next(int(x.split()[1]) * 1024 for x in lines if x.startswith('MemAvailable:')))
    except (OSError, StopIteration, ValueError):
        pass
    try:
        maximum = _sp_Path('/sys/fs/cgroup/memory.max').read_text().strip()
        if maximum != 'max':
            used = int(_sp_Path('/sys/fs/cgroup/memory.current').read_text())
            values.append(max(0, int(maximum) - used))
    except (OSError, ValueError):
        pass
    return min(values) / (1024 ** 3) if values else None


def validate_parallel_resources(settings):
    jobs, workers, threads = (int(settings[k]) for k in ('jobs', 'workers', 'threads'))
    eval_workers = int(settings.get('eval_workers', 0))
    cache = float(settings.get('cache_gib', 0))
    if jobs < 1 or workers < 0 or threads < 1 or eval_workers < 0 or not _sp_math.isfinite(cache) or cache < 0:
        raise ValueError('Invalid jobs/workers/threads/evaluation cache setting')
    if cache and eval_workers:
        raise ValueError('Evaluation RAM cache requires eval_workers=0')
    cpu = _sp_cpu_budget()
    ram = _sp_available_ram()
    demand = jobs * (workers + 2 * eval_workers + threads + 1)
    memory = jobs * (cache + 3.0) + 5.0
    result = dict(cpu_budget=cpu, estimated_cpu_demand=demand, available_ram_gib=ram,
                  conservative_ram_estimate_gib=memory)
    if demand > max(2, cpu - 2):
        raise RuntimeError(f'Parallel CPU budget exceeded: {demand} requested, {cpu} available; lower jobs/workers.')
    if ram is not None and memory > ram:
        raise RuntimeError(
            f'Parallel RAM budget exceeded: estimate {memory:.1f} GiB, available {ram:.1f}; lower jobs/cache.')
    try:
        shm = _sp_os.statvfs('/dev/shm')
        free = shm.f_bavail * shm.f_frsize / (1024 ** 3)
        need = jobs * (workers * 2 * 64 + eval_workers * 4 * 128) * 3 * 128 * 128 * 4 / (1024 ** 3)
        result.update(shm_available_gib=free, estimated_shm_gib=need)
        if need > 0.65 * free:
            raise RuntimeError('Parallel shared-memory budget exceeded; lower jobs or DataLoader workers.')
    except (OSError, AttributeError):
        pass
    return result


@_sp_contextlib.contextmanager
def exclusive_launcher(out):
    out = _sp_Path(out)
    out.mkdir(parents=True, exist_ok=True)
    with (out / 'launcher.lock').open('a+b') as lock:
        if _sp_os.name == 'nt':
            import msvcrt
            lock.seek(0, 2)
            if lock.tell() == 0:
                lock.write(b'0');
                lock.flush()
            lock.seek(0)
            try:
                msvcrt.locking(lock.fileno(), msvcrt.LK_NBLCK, 1)
            except OSError as exc:
                raise RuntimeError('Another launcher owns this output directory.') from exc
            try:
                yield
            finally:
                lock.seek(0)
                msvcrt.locking(lock.fileno(), msvcrt.LK_UNLCK, 1)
        else:
            import fcntl
            try:
                fcntl.flock(lock.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
            except BlockingIOError as exc:
                raise RuntimeError('Another launcher owns this output directory.') from exc
            try:
                yield
            finally:
                fcntl.flock(lock.fileno(), fcntl.LOCK_UN)


def _sp_telemetry(settings):
    result = dict(available_ram_gib=_sp_available_ram())
    index = str(settings.get('gpu_index', str(settings.get('device', 'cuda:0')).split(':')[-1]))
    try:
        cmd = ['nvidia-smi', '-i', index, '--query-gpu=memory.total,memory.used,utilization.gpu,power.draw',
               '--format=csv,noheader,nounits']
        values = \
        _sp_subprocess.check_output(cmd, text=True, stderr=_sp_subprocess.DEVNULL, timeout=3).strip().splitlines()[
            0].split(',')
        result.update(
            zip(('gpu_total_mib', 'gpu_used_mib', 'gpu_util_percent', 'gpu_power_w'), map(_sp_number, values)))
    except (OSError, IndexError, _sp_subprocess.SubprocessError):
        pass
    return result


def _sp_stop_processes(processes):
    # A finished process may leave DataLoader descendants in its process group.
    for proc in processes:
        try:
            if _sp_os.name == 'nt':
                _sp_subprocess.run(['taskkill', '/PID', str(proc.pid), '/T', '/F'],
                                   stdout=_sp_subprocess.DEVNULL, stderr=_sp_subprocess.DEVNULL, timeout=3)
            else:
                _sp_os.killpg(proc.pid, _sp_signal.SIGTERM)
        except (ProcessLookupError, OSError, _sp_subprocess.SubprocessError):
            pass
    deadline = _sp_time.monotonic() + 5
    for proc in processes:
        try:
            proc.wait(timeout=max(0.01, deadline - _sp_time.monotonic()))
        except _sp_subprocess.TimeoutExpired:
            pass
    if _sp_os.name != 'nt':
        for proc in processes:
            try:
                _sp_os.killpg(proc.pid, _sp_signal.SIGKILL)
            except (ProcessLookupError, OSError):
                pass
    for proc in processes:
        try:
            proc.wait(timeout=1)
        except _sp_subprocess.TimeoutExpired:
            proc.kill()


def _sp_status(spec):
    try:
        value = _sp_read_json(spec['status_path'])
        if isinstance(value, dict):
            return value
    except (OSError, ValueError, TypeError):
        pass
    return dict(status='starting', completed_stages=0, total_stages=3)


def _sp_duration(seconds):
    seconds = max(0, int(seconds))
    hours, seconds = divmod(seconds, 3600)
    minutes, seconds = divmod(seconds, 60)
    return f'{hours:02d}:{minutes:02d}:{seconds:02d}'


def run_parallel(specs, settings, phase):
    specs = [dict(s) for s in specs]
    if not specs:
        return []
    identifiers = [str(s['job_id']) for s in specs]
    if len(identifiers) != len(set(identifiers)):
        raise ValueError('Duplicate worker job_id')
    jobs = int(settings.get('jobs', 12))
    interval = float(settings.get('progress_interval', 15))
    if jobs < 1 or not _sp_math.isfinite(interval) or interval < 1:
        raise ValueError('jobs >= 1 and progress_interval >= 1 required')
    out = _sp_Path(settings['out']).resolve()
    stamp = _sp_datetime.datetime.now().strftime('%Y%m%d_%H%M%S_%f')
    logroot = out / 'worker_logs' / str(phase) / stamp
    specroot = out / 'worker_specs' / str(phase) / stamp
    logroot.mkdir(parents=True, exist_ok=False)
    specroot.mkdir(parents=True, exist_ok=False)
    env = _sp_os.environ.copy()
    env.update({k: str(settings.get('threads', 1)) for k in
                ('OMP_NUM_THREADS', 'MKL_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'NUMEXPR_NUM_THREADS')})
    env.update(PYTHONUNBUFFERED='1', PYTHONHASHSEED='0', MPLBACKEND='Agg')
    if phase == 'train_validate' and settings.get('pretrained_offline_workers', False):
        env.update(HF_HUB_OFFLINE='1', HF_HUB_DISABLE_TELEMETRY='1')
    active, results, pending = [], {}, list(enumerate(specs))
    started = _sp_time.monotonic()
    last_print = 0.0
    script = str(_sp_Path(__file__).resolve())
    old_term = None

    def _terminate_launcher(signum, frame):
        raise KeyboardInterrupt('Termination requested; stopping worker process groups')

    try:
        old_term = _sp_signal.signal(_sp_signal.SIGTERM, _terminate_launcher)
    except ValueError:
        pass  # signal handlers can only be installed from the main thread.
    try:
        while pending or active:
            while pending and len(active) < jobs:
                eligible = next((i for i, (_, s) in enumerate(pending)
                                 if all(_sp_Path(p).is_file() for p in s.get('ready_paths', []))), None)
                if eligible is None:
                    break
                index, spec = pending.pop(eligible)
                payload = {**spec, 'phase': phase, 'settings': dict(settings)}
                specfile = specroot / f'job_{index:04d}.json'
                logfile = logroot / f'job_{index:04d}.log'
                _sp_write_json(specfile, payload)
                flags = dict(start_new_session=True) if _sp_os.name != 'nt' else dict(
                    creationflags=_sp_subprocess.CREATE_NEW_PROCESS_GROUP)
                with logfile.open('w', encoding='utf-8') as stream:
                    proc = _sp_subprocess.Popen([_sp_sys.executable, '-u', script, '_worker', '--spec', str(specfile)],
                                                cwd=str(_sp_Path(script).parent), env=env, stdout=stream,
                                                stderr=_sp_subprocess.STDOUT, **flags)
                active.append((proc, spec, logfile))
                print(f'[START {phase}] {spec["job_id"]} pid={proc.pid} | log={logfile}', flush=True)
            for proc, spec, logfile in list(active):
                code = proc.poll()
                if code is None:
                    continue
                if code != 0:
                    raise RuntimeError(f'Worker failed (exit {code}): {spec["job_id"]}. Inspect {logfile}')
                try:
                    result = _sp_read_json(spec['worker_result'])
                except (OSError, ValueError) as exc:
                    raise RuntimeError(
                        f'Worker ended without a valid result: {spec["job_id"]}. Inspect {logfile}') from exc
                if not isinstance(result, dict) or result.get('job_id') != spec['job_id'] or result.get(
                        'phase') != phase or result.get('status') != 'COMPLETE':
                    raise RuntimeError(
                        f'Worker result identity/completion mismatch: {spec["job_id"]}. Inspect {logfile}')
                results[str(spec['job_id'])] = result
                active.remove((proc, spec, logfile))
                print(f'[COMPLETE {phase}] {spec["job_id"]} | chains {len(results)}/{len(specs)}', flush=True)
            if pending and not active and not any(
                    all(_sp_Path(p).is_file() for p in s.get('ready_paths', [])) for _, s in pending):
                missing = {s['job_id']: [p for p in s.get('ready_paths', []) if not _sp_Path(p).is_file()] for _, s in
                           pending}
                raise RuntimeError('Shared-stage dependencies cannot be satisfied: ' + _sp_json.dumps(missing))
            now = _sp_time.monotonic()
            if now - last_print >= interval or not (pending or active):
                states = [(s, _sp_status(s)) for s in specs]
                total = sum(max(0, int(v.get('total_stages', 3))) for _, v in states)
                done = sum(
                    min(max(0, int(v.get('completed_stages', 0))), max(0, int(v.get('total_stages', 3)))) for _, v in
                    states)
                elapsed = now - started
                # Finished chains include their full validation overhead; epoch limits do not predict early stopping.
                eta = elapsed * (len(specs) - len(results)) / len(results) if results else None
                telemetry = _sp_telemetry(settings)
                remaining = _sp_duration(
                    eta) + ' (estimate)' if eta is not None else 'collecting completed-chain timings'
                print(
                    f'\n[PROGRESS {phase}] stages {done}/{total} | chains {len(results)}/{len(specs)} | active {len(active)} | queued {len(pending)} | elapsed {_sp_duration(elapsed)} | remaining {remaining}',
                    flush=True)
                if phase == 'train_validate':
                    unique = sum(int(v.get('unique_new_stages', 0)) for _, v in states)
                    print(f'  Unique new trainings completed {unique}/90', flush=True)
                gpu_util, gpu_used = telemetry.get('gpu_util_percent'), telemetry.get('gpu_used_mib')
                resource = []
                if gpu_util is not None:
                    resource.append(f'GPU {gpu_util:.0f}%')
                if gpu_used is not None:
                    resource.append(f'VRAM {gpu_used / 1024:.1f} GiB')
                if telemetry.get('available_ram_gib') is not None:
                    resource.append(f'RAM available {telemetry["available_ram_gib"]:.1f} GiB')
                if resource:
                    print('  ' + ' | '.join(resource), flush=True)
                active_states = []
                for _, spec, _ in active:
                    state = _sp_status(spec)
                    active_states.append(
                        dict(job_id=spec['job_id'], **{k: v for k, v in state.items() if k != 'job_id'}))
                    detail = f'  {spec["job_id"]} | {state.get("stage", "-")} | {state.get("status", "starting")}'
                    if state.get('epoch') is not None:
                        detail += f' | epoch {state["epoch"]}/{state.get("max_epochs", "?")}'
                    for key, label in (('training_native_val_map5', 'native val'),
                                       ('temporal_best_map5', 'temporal val'), ('seconds_per_epoch', 'sec/epoch')):
                        value = _sp_number(state.get(key))
                        if value is not None:
                            detail += f' | {label} {value:.3f}'
                    if state.get('skipped_updates') is not None:
                        detail += f' | skipped {state["skipped_updates"]}'
                    print(detail, flush=True)
                _sp_write_json(out / f'progress_{phase}.json',
                               dict(phase=phase, status='COMPLETE' if not (pending or active) else 'RUNNING',
                                    completed_stages=done, total_stages=total, completed_chains=len(results),
                                    total_chains=len(specs),
                                    active=active_states, queued_chains=len(pending), elapsed_seconds=elapsed,
                                    estimated_remaining_seconds=eta,
                                    estimate_basis='completed chains; approximate; resume may distort estimate',
                                    telemetry=telemetry, log_directory=str(logroot)))
                last_print = now
            if active:
                _sp_time.sleep(0.5)
        return [results[str(spec['job_id'])] for spec in specs]
    except BaseException as exc:
        _sp_write_json(out / f'progress_{phase}.json',
                       dict(phase=phase, status='INTERRUPTED' if isinstance(exc, KeyboardInterrupt) else 'FAILED',
                            error=str(exc), completed_chains=len(results), total_chains=len(specs),
                            log_directory=str(logroot)))
        raise
    finally:
        _sp_stop_processes([p for p, _, _ in active])
        if old_term is not None:
            _sp_signal.signal(_sp_signal.SIGTERM, old_term)


# ---------------- Reuse completed controls without training/inference ----------------
import csv as _ar_csv
import hashlib as _ar_hashlib
import json as _ar_json
import math as _ar_math
import os as _ar_os
import time as _ar_time
from pathlib import Path as _ar_Path

_AR_SESSIONS = ('S03', 'S04', 'S05', 'S06', 'S07')
_AR_STAGES = _AR_SESSIONS[1:4]
_AR_VARIANTS = (('fresh_replay', 'fresh_replay'),
                ('fresh_replay_distillation', 'kd_original'))
_AR_METRICS = ('image_mapr', 'image_map5', 'image_rank1', 'image_hit5',
               'image_recall5', 'image_mrr5', 'proto_rank1', 'proto_hit5',
               'proto_mrr5', 'vote_rank1', 'mean_score_rank1')
_AR_INTS = ('seed', 'fold', 'best_epoch', 'selected_epoch', 'num_queries',
            'num_identities', 'n_gallery_identities', 'n_query_identities',
            'image_rank1_wrong', 'wrong_to_train', 'wrong_to_validation', 'wrong_to_test')


def _ar_need(ok, message):
    if not ok:
        raise RuntimeError('Archived-control verification: ' + str(message))


def _ar_sha(path):
    digest = _ar_hashlib.sha256()
    with _ar_Path(path).open('rb') as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b''):
            digest.update(block)
    return digest.hexdigest()


def _ar_objhash(obj):
    return _ar_hashlib.sha256(_ar_json.dumps(obj, sort_keys=True, default=str,
                                             separators=(',', ':'), allow_nan=False).encode()).hexdigest()


def _ar_readj(path):
    with _ar_Path(path).open(encoding='utf-8-sig') as handle:
        return _ar_json.load(handle)


def _ar_readc(path):
    with _ar_Path(path).open(newline='', encoding='utf-8-sig') as handle:
        reader = _ar_csv.DictReader(handle)
        _ar_need(reader.fieldnames is not None and len(reader.fieldnames) == len(set(reader.fieldnames)),
                 'missing/duplicate CSV columns: ' + str(path))
        return list(reader)


def _ar_writej(path, obj):
    path = _ar_Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_name(path.name + '.archive.tmp')
    temp.write_text(_ar_json.dumps(obj, indent=2, sort_keys=True, default=str,
                                   allow_nan=False) + '\n', encoding='utf-8')
    _ar_os.replace(temp, path)


def _ar_writec(path, rows):
    _ar_need(bool(rows), 'refusing an empty imported-control CSV')
    path = _ar_Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_name(path.name + '.archive.tmp')
    columns = list(dict.fromkeys(k for row in rows for k in row))
    with temp.open('w', newline='', encoding='utf-8') as handle:
        writer = _ar_csv.DictWriter(handle, fieldnames=columns)
        writer.writeheader()
        writer.writerows(rows)
    _ar_os.replace(temp, path)


def _ar_rowkey(row):
    return (row['variant'], int(row['seed']), int(row['fold']),
            row['source_session'], row['query_session'], row['gallery_scope'])


def _ar_canonical_row(row, old_variant, new_variant, seed, fold, stage, scopes,
                      roles, checkpoint_hash):
    _ar_need(row.get('study') == 'CST', 'source row is not a CST evaluation')
    _ar_need(row.get('variant') == old_variant, 'source variant differs from its folder')
    _ar_need(row.get('encoder') == 's8_mixstyle_gem_bn', 'encoder differs from the fixed study')
    _ar_need(int(row['seed']) == seed and int(row['fold']) == fold,
             'seed/fold mismatch in raw evaluation')
    _ar_need(row.get('source_session') == stage, 'source session mismatch in raw evaluation')
    _ar_need(row.get('query_session') in _AR_SESSIONS[_AR_SESSIONS.index(stage) + 1:],
             'evaluation is not a strict future-session pair')
    scope = row.get('gallery_scope')
    _ar_need(scope in scopes, 'unexpected gallery in archived evaluation')
    copied = dict(row)
    for key in _AR_INTS:
        if key in copied and copied[key] != '':
            copied[key] = int(copied[key])
    for key in _AR_METRICS:
        _ar_need(key in copied, 'missing retrieval metric: ' + key)
        copied[key] = float(copied[key])
        _ar_need(_ar_math.isfinite(copied[key]) and 0.0 <= copied[key] <= 1.0,
                 'nonfinite/out-of-range metric: ' + key)
    for key in tuple(copied):
        if key.startswith('rank1_') or key == 'mean_true_vs_impostor_margin':
            copied[key] = float(copied[key])
            _ar_need(_ar_math.isfinite(copied[key]), 'nonfinite diagnostic: ' + key)
    _ar_need(abs(copied['image_mapr'] - copied['image_map5']) <= 1e-6,
             'mAP@R does not equal mAP@5 in the five-shot protocol')
    epoch = int(copied['best_epoch'])
    _ar_need(epoch >= 30, 'selected epoch predates the archived minimum epoch')
    count_query = len(roles['test'] if scope == 'full_test' else roles['validation'])
    count_gallery = {'validation': len(roles['validation']),
                     'train_validation': len(roles['train']) + len(roles['validation']),
                     'full_test': sum(len(roles[r]) for r in ('train', 'validation', 'test'))}[scope]
    _ar_need(int(copied['n_query_identities']) == int(copied['num_identities']) == count_query,
             'query identity count differs from archived roles')
    _ar_need(int(copied['num_queries']) == count_query * 5,
             'query count is not five images per identity')
    _ar_need(int(copied['n_gallery_identities']) == count_gallery,
             'gallery identity count differs from archived roles')
    copied.update(variant=new_variant, selected_epoch=epoch, checkpoint_policy='native',
                  source_variant=old_variant, result_origin='archived_control',
                  source_checkpoint_sha256=checkpoint_hash)
    return copied


def import_archived_controls(previous_out, out, seeds, folds):
    """Import exactly two completed controls without models, images or inference.

    Returns validation/test canonical row lists, original_design, provenance,
    checkpoint_records and paths. The validation list contains both strict and
    train+validation galleries; the test list contains only full_test galleries.
    Control checkpoint SHA values are verified against saved completion/lock
    records, not by reading checkpoint weights. A NEW study using one as teacher
    must verify those actual weights separately before loading them.

    Every call rechecks source bytes and their existing hash records. A repeated
    import rejects changed sources or changed local imported copies; it never
    silently overwrites an established import.
    """
    previous = _ar_Path(previous_out).expanduser().resolve()
    destination = _ar_Path(out).expanduser().resolve() / 'archived_controls'
    seeds, folds = tuple(map(int, seeds)), tuple(map(int, folds))
    _ar_need(bool(seeds) and len(seeds) == len(set(seeds)), 'empty/duplicate seed selection')
    _ar_need(bool(folds) and len(folds) == len(set(folds)), 'empty/duplicate fold selection')
    source_hashes = {}

    def record(relative):
        path = previous / relative
        _ar_need(path.is_file(), 'required completed source file missing: ' + str(path))
        source_hashes[_ar_Path(relative).as_posix()] = _ar_sha(path)
        return path

    design = _ar_readj(record('experiment_design.json'))
    lock_path = record('selection_lock.json')
    original_lock = _ar_readj(lock_path)
    final = _ar_readj(record('reports/final_test/COMPLETE.json'))
    roles = _ar_readj(record('identity_roles.json'))
    _ar_need(final.get('status') == 'COMPLETE', 'original test phase is not complete')
    _ar_need(final.get('selection_lock_sha256') == source_hashes['selection_lock.json'],
             'test completion is attached to a different selection lock')
    _ar_need(original_lock.get('design_hash') == _ar_objhash(design),
             'original experiment design changed after selection')
    _ar_need(design.get('roles_hash') == _ar_objhash(roles), 'original identity-role file changed')
    _ar_need(set(seeds) <= set(map(int, design['seeds'])) and set(folds) <= set(map(int, design['folds'])),
             'requested seeds/folds do not exist in the original experiment')
    _ar_need(design.get('split_seed') == 42, 'unexpected original identity split seed')
    _ar_need(set(design.get('gallery_scopes', [])) == {'validation', 'train_validation'},
             'unexpected original validation galleries')
    locked_files = original_lock.get('selected_artifact_hashes')
    _ar_need(isinstance(locked_files, dict), 'original lock has no artifact checksums')
    validation, test, checkpoint_records = [], [], []

    for old_variant, new_variant in _AR_VARIANTS:
        _ar_need(old_variant in design.get('cst_candidates', []), 'control was not an original CST candidate')
        for seed in seeds:
            for fold in folds:
                fold_roles = roles[str(fold)]
                memberships = [set(map(str, fold_roles[r])) for r in ('train', 'validation', 'test')]
                _ar_need(
                    all(len(v) == len(fold_roles[r]) for v, r in zip(memberships, ('train', 'validation', 'test'))),
                    'duplicate identity inside an archived role')
                _ar_need(not any(a & b for i, a in enumerate(memberships) for b in memberships[i + 1:]),
                         'archived identity roles overlap within a fold')
                for stage in _AR_STAGES:
                    previous_stage = _AR_SESSIONS[_AR_SESSIONS.index(stage) - 1]
                    stem = (f'seed_{seed:04d}/cst/{old_variant}/'
                            f'{previous_stage}_to_{stage}/fold_{fold:02d}')
                    marker_relative = stem + '/reviewer_complete.json'
                    completion = _ar_readj(record(marker_relative))
                    _ar_need(locked_files.get(marker_relative) == source_hashes[marker_relative],
                             'training completion marker differs from the original lock: ' + stem)
                    key = completion.get('key', {})
                    expected_key = dict(study='CST', variant=old_variant, seed=seed, fold=fold,
                                        source_session=stage, encoder='s8_mixstyle_gem_bn')
                    _ar_need(all(key.get(k) == v for k, v in expected_key.items()),
                             'training marker identity mismatch: ' + stem)
                    checkpoint_hash = completion.get('checkpoint_sha256')
                    checkpoint_relative = stem + '/best_checkpoint.pt'
                    _ar_need(isinstance(checkpoint_hash, str) and len(checkpoint_hash) == 64,
                             'invalid checkpoint fingerprint: ' + stem)
                    _ar_need(locked_files.get(checkpoint_relative) == checkpoint_hash,
                             'checkpoint fingerprint differs from the original lock: ' + stem)
                    epochs = set()
                    checkpoint_records.append(dict(variant=new_variant, source_variant=old_variant,
                                                   seed=seed, fold=fold, source_session=stage,
                                                   checkpoint_path=str(previous / checkpoint_relative),
                                                   checkpoint_relative_path=checkpoint_relative,
                                                   checkpoint_sha256=checkpoint_hash, actual_weight_bytes_read=False,
                                                   training_marker_relative_path=marker_relative))
                    phase_specs = (
                        ('validation', stem + '/reviewer_temporal', ('validation', 'train_validation'), validation),
                        ('test', f'locked_test_details/CST/{old_variant}/seed_{seed:04d}/fold_{fold:02d}/{stage}',
                         ('full_test',), test),
                    )
                    for phase, folder, scopes, target in phase_specs:
                        marker = _ar_readj(record(folder + '/complete.json'))
                        evaluation_key = marker.get('key', {})
                        expected = dict(checkpoint_sha256=checkpoint_hash, phase=phase, seed=seed,
                                        fold=fold, source=stage, variant=old_variant,
                                        encoder='s8_mixstyle_gem_bn', scope=list(scopes))
                        _ar_need(all(evaluation_key.get(k) == v for k, v in expected.items()),
                                 'evaluation marker identity/checkpoint mismatch: ' + folder)
                        raw_path = record(folder + '/raw.csv')
                        _ar_need(marker.get('raw_sha256') == source_hashes[folder + '/raw.csv'],
                                 'raw evaluation hash mismatch: ' + folder)
                        raw = _ar_readc(raw_path)
                        pairs = {(stage, t, scope) for t in _AR_SESSIONS[_AR_SESSIONS.index(stage) + 1:] for scope in
                                 scopes}
                        _ar_need(len(raw) == len(pairs) and
                                 {(r['source_session'], r['query_session'], r['gallery_scope']) for r in raw} == pairs,
                                 'missing/duplicate session pairs or galleries: ' + folder)
                        canonical = [_ar_canonical_row(r, old_variant, new_variant, seed, fold,
                                                       stage, scopes, fold_roles, checkpoint_hash) for r in raw]
                        epochs.update(r['selected_epoch'] for r in canonical)
                        target.extend(canonical)
                    _ar_need(len(epochs) == 1, 'validation and test refer to different selected epochs: ' + stem)
                    checkpoint_records[-1]['selected_epoch'] = next(iter(epochs))

    expected_per_scope = len(_AR_VARIANTS) * len(seeds) * len(folds) * 6
    for name, rows, scopes in (('validation', validation, ('validation', 'train_validation')),
                               ('test', test, ('full_test',))):
        _ar_need(len(rows) == expected_per_scope * len(scopes), 'wrong imported row count: ' + name)
        _ar_need(len({_ar_rowkey(r) for r in rows}) == len(rows), 'duplicate imported evaluation key: ' + name)
        for scope in scopes:
            _ar_need(sum(r['gallery_scope'] == scope for r in rows) == expected_per_scope,
                     'incomplete gallery coverage: ' + scope)

    # Cross-check raw stage results against the aggregate files used in the
    # already completed analysis. Validation aggregates are themselves locked.
    mapped_variants = dict(_AR_VARIANTS)

    def compare_aggregate(relative, scope, canonical_rows, locked):
        path = record(relative)
        if locked:
            _ar_need(locked_files.get(relative) == source_hashes[relative],
                     'validation aggregate differs from the original lock: ' + relative)
        expected = {_ar_rowkey(r): r for r in canonical_rows if r['gallery_scope'] == scope}
        actual = {}
        for raw in _ar_readc(path):
            if raw.get('variant') not in mapped_variants:
                continue
            if int(raw['seed']) not in seeds or int(raw['fold']) not in folds:
                continue
            if raw.get('gallery_scope') != scope:
                continue
            row = dict(raw, variant=mapped_variants[raw['variant']])
            key = _ar_rowkey(row)
            _ar_need(key not in actual, 'duplicate control row in aggregate: ' + relative)
            actual[key] = row
        _ar_need(set(actual) == set(expected), 'aggregate control coverage differs: ' + relative)
        for key, canonical in expected.items():
            raw = actual[key]
            _ar_need(int(raw['best_epoch']) == canonical['selected_epoch'], 'aggregate epoch mismatch')
            _ar_need(all(float(raw[k]) == canonical[k] for k in _AR_METRICS),
                     'aggregate metric differs from original raw evaluation: ' + relative)

    for scope in ('validation', 'train_validation'):
        compare_aggregate(f'reports/CST/validation/{scope}/temporal_validation_raw.csv', scope, validation, True)
    compare_aggregate('reports/final_test/cst_matched_raw.csv', 'full_test', test, False)

    validation.sort(key=_ar_rowkey)
    test.sort(key=_ar_rowkey)
    provenance = dict(schema='archived_controls_v1', previous_out=str(previous),
                      original_design_hash=_ar_objhash(design),
                      original_selection_lock_sha256=source_hashes['selection_lock.json'],
                      dataset_digest=design['dataset_digest'], roles_hash=design['roles_hash'],
                      source_files_sha256=dict(sorted(source_hashes.items())), checkpoint_records=checkpoint_records,
                      seeds=list(seeds), folds=list(folds), variant_mapping=dict(_AR_VARIANTS),
                      rows_per_gallery=expected_per_scope, n_validation_rows=len(validation), n_test_rows=len(test),
                      canonical_validation_rows_sha256=_ar_objhash(validation),
                      canonical_test_rows_sha256=_ar_objhash(test),
                      checkpoint_policy='native', historical_test_previously_examined=True,
                      repeated_training_runs=0, repeated_inference_queries=0,
                      checkpoint_verification='fingerprints cross-checked across original lock and completion markers; weight bytes not read',
                      reuse_definition='Exact completed metrics imported; no new selection, inference or numerical reconstruction of controls')
    provenance_path = destination / 'provenance.json'
    paths = dict(validation=str(destination / 'validation_raw.csv'), test=str(destination / 'test_raw.csv'),
                 provenance=str(provenance_path))
    if provenance_path.exists():
        saved = _ar_readj(provenance_path)
        _ar_need(saved.get('provenance') == provenance,
                 'source controls or import specification changed; use a new output')
        for filename, digest in saved.get('imported_files_sha256', {}).items():
            p = destination / filename
            _ar_need(p.is_file() and _ar_sha(p) == digest, 'local imported control file changed: ' + str(p))
        _ar_need(set(saved.get('imported_files_sha256', {})) == {'validation_raw.csv', 'test_raw.csv'},
                 'incomplete prior import record')
    else:
        destination.mkdir(parents=True, exist_ok=True)
        # An interrupted metadata-only import is cheap to rebuild. Preserve
        # orphan files, then install freshly verified rows; no training repeats.
        for name in ('validation_raw.csv', 'test_raw.csv'):
            partial = destination / name
            if partial.exists():
                _ar_need(partial.is_file(), 'import output is not a file: ' + str(partial))
                partial.rename(partial.with_name(partial.name + '.incomplete_' + str(_ar_time.time_ns())))
        _ar_writec(paths['validation'], validation)
        _ar_writec(paths['test'], test)
        _ar_writej(provenance_path, dict(provenance=provenance,
                                         imported_files_sha256={name: _ar_sha(destination / name) for name in
                                                                ('validation_raw.csv', 'test_raw.csv')}))
    return dict(validation=validation, test=test, original_design=design,
                provenance=provenance, provenance_path=str(provenance_path),
                checkpoint_records=checkpoint_records, paths=paths)


def import_completed_studies(settings):
    """Verify original controls and all five-study aggregates against their locks.
    Only result files are reused; old checkpoint bytes are not required.
    """
    out = Path(settings['out']);
    old = Path(settings['five_study_out'])
    archived = import_archived_controls(settings['previous_out'], out, settings['seeds'], settings['folds'])
    design = read_json(old / 'experiment_design.json');
    lock = read_json(old / 'selection_lock.json')
    done = read_json(old / 'TEST_COMPLETE.json')
    need(done['status'] == 'COMPLETE' and done['selection_lock_sha256'] == sha256(old / 'selection_lock.json'),
         'Five-study test completion mismatch')
    need(lock['design_hash'] == obj_hash(design), 'Five-study design lock mismatch')
    need(design['original_design_hash'] == obj_hash(archived['original_design']),
         'Five-study run used different original experiment')
    prior_provenance = read_json(old / 'archived_controls' / 'provenance.json')['provenance']
    need(design['archived_provenance_hash'] == obj_hash(prior_provenance),
         'Five-study archive provenance differs from its locked design')

    # Absolute source locations may change if the original result folders were moved.
    def normalized_provenance(value):
        value = copy.deepcopy(value);
        value.pop('previous_out', None)
        for record in value['checkpoint_records']: record.pop('checkpoint_path', None)
        return value

    need(normalized_provenance(prior_provenance) == normalized_provenance(archived['provenance']),
         'Five-study original control fingerprints differ')
    need(design['dataset_digest'] == archived['original_design']['dataset_digest'] and design['roles_hash'] ==
         archived['original_design']['roles_hash'], 'Five-study dataset/folds mismatch')
    need([c['id'] for c in design['candidates']] == list(OLD_IDS), 'Unexpected five-study candidates')
    for old_c, new_c in zip(design['candidates'], CONFIGURATIONS[:5]):
        need({k: v for k, v in old_c.items() if k != 'cached'} == {k: v for k, v in new_c.items() if k != 'cached'},
             'Completed study definition differs')
    hashes = {};
    validation = [];
    test = []
    seeds = settings['seeds'];
    folds = settings['folds']
    for phase, scope in [('validation', 'validation'), ('validation', 'train_validation'), ('test', 'full_test')]:
        rel = f'reports/{phase}/{scope}/raw.csv';
        path = old / rel
        digest = sha256(path);
        need(done['test_report_files'].get(rel) == digest, 'Five-study aggregate changed: ' + rel)
        hashes[rel] = digest
        rows = read_csv(path);
        idx = _fr_index(rows, seeds, folds, OLD_IDS)
        need(set(idx) == set(OLD_IDS) and all(r['gallery_scope'] == scope for r in rows),
             'Incomplete five-study archive')
        # Verify both original controls agree exactly on metrics and epoch.
        original = [r for r in archived[phase] if r['gallery_scope'] == scope]
        orig_idx = _fr_index(original, seeds, folds, OLD_IDS[:2])
        for v in OLD_IDS[:2]:
            for key, r in orig_idx[v].items():
                a = idx[v][key]
                need(all(float(a[m]) == float(r[m]) for m in METRICS) and int(a['selected_epoch']) == int(
                    r['selected_epoch']), 'Original control differs from five-study report')
        # Verify each prior KD stage's locked validation marker and raw metrics.
        for v in OLD_IDS[2:]:
            for seed in seeds:
                for fold in folds:
                    for stage in STAGES:
                        folder = old / 'runs' / f'seed_{seed:04d}' / v / f'fold_{fold:02d}' / stage
                        mark = folder / 'stage_complete.json';
                        relmark = mark.relative_to(old).as_posix()
                        need(lock['validation_artifacts'].get(relmark) == sha256(mark),
                             'Old stage marker changed: ' + relmark)
                        stage_marker = read_json(mark)
                        target = folder / phase / 'native';
                        em = read_json(target / 'complete.json')
                        need(em['key']['design_hash'] == lock['design_hash'], 'Old evaluation design differs')
                        if phase == 'validation':
                            need(stage_marker['files'].get('validation/native/complete.json') == sha256(
                                target / 'complete.json'), 'Old validation marker changed')
                        canonical = 'kd_reliable_decay' if v == 'kd_age_reliable_decay' and stage == 'S04' else v
                        cp = (
                                    old / 'runs' / f'seed_{seed:04d}' / canonical / f'fold_{fold:02d}' / stage / 'best_checkpoint.pt').relative_to(
                            old).as_posix()
                        need(em['key']['checkpoint_sha256'] == lock['checkpoints'].get(cp),
                             'Old evaluation checkpoint differs')
                        raw = target / 'raw.csv';
                        need(sha256(raw) == em['files']['raw.csv'], 'Old raw evaluation changed')
                        stage_rows = [r for r in read_csv(raw) if r['gallery_scope'] == scope]
                        need(len(stage_rows) == len(SESSIONS) - SESSIONS.index(stage) - 1,
                             'Old evaluation coverage differs')
                        for r in stage_rows:
                            key = (seed, fold, stage, r['query_session']);
                            a = idx[v][key]
                            need(all(float(a[m]) == float(r[m]) for m in METRICS) and int(a['selected_epoch']) == int(
                                r['selected_epoch']), 'Old aggregate/stage mismatch')
        (validation if phase == 'validation' else test).extend(rows)
    folder = out / 'archived_five_studies';
    folder.mkdir(parents=True, exist_ok=True)
    provenance = dict(previous_out=str(old), design_hash=obj_hash(design),
                      selection_lock_sha256=sha256(old / 'selection_lock.json'),
                      test_complete_sha256=sha256(old / 'TEST_COMPLETE.json'), report_hashes=hashes,
                      selection=lock['selection'], reused_unique_trainings=210)
    existing = folder / 'provenance.json'
    if existing.exists():
        saved = read_json(existing);
        need(saved['provenance'] == provenance, 'Prior study reuse changed')
        for filename, digest in saved['files'].items(): need(sha256(folder / filename) == digest,
                                                             'Imported five-study results changed')
    else:
        write_csv(folder / 'validation_raw.csv', validation);
        write_csv(folder / 'test_raw.csv', test)
        write_json(existing, dict(provenance=provenance,
                                  files={n: sha256(folder / n) for n in ('validation_raw.csv', 'test_raw.csv')}))
    archived.update(validation=validation, test=test, five_provenance=provenance)
    return archived


# ---------------- Seven-study reporting; no ML dependencies ----------------
import csv as _fr_csv
import json as _fr_json
import math as _fr_math
import statistics as _fr_stats
from pathlib import Path as _FRPath

_FR_IDS = CANDIDATE_IDS
_FR_LABELS = LABELS
_FR_METRICS = ("image_mapr", "image_rank1", "mean_score_rank1")
_FR_DAYS = dict(S03=0, S04=29, S05=59, S06=101, S07=122)
_FR_SESSIONS = tuple(_FR_DAYS)
_FR_PAIRS = tuple((s, t) for s in _FR_SESSIONS[1:4] for t in _FR_SESSIONS[_FR_SESSIONS.index(s) + 1:])
_FR_CAPTION = (
    "Values are equally averaged over six forward pairs within each seed/fold, then over three seeds within each fold. "
    "The displayed SD is the sample SD of five seed-averaged fold means. Differences are percentage points (pp). "
    "Nominal 95% intervals use five fold-paired differences; training folds overlap and exploratory comparisons are not multiplicity-adjusted. "
    "A higher observed test mean is descriptive, not a test-based configuration-selection rule. "
    "All checkpoints use the native selection policy. Previously inspected test data remain retrospective follow-up evidence. "
    "Future elapsed-day gaps are evaluation labels; source session and gap are confounded. "
    "Studies may reuse identical checkpoints: old study 5 shares its S04 models with old study 4. Both new studies are exploratory. "
    "PENDING means no complete result exists.")


def _fr_need(value, message):
    if not value:
        raise RuntimeError(message)


def _fr_write_csv(path, rows):
    path = _FRPath(path)
    if not rows:
        path.unlink(missing_ok=True)  # remove stale generated data from an earlier report snapshot
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_name(path.name + ".tmp")
    fields = list(dict.fromkeys(k for r in rows for k in r))
    with temp.open("w", encoding="utf-8", newline="") as stream:
        writer = _fr_csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)
    temp.replace(path)


def _fr_write_text(path, text):
    path = _FRPath(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_name(path.name + ".tmp")
    temp.write_text(text, encoding="utf-8")
    temp.replace(path)


def _fr_ci(values):
    _fr_need(len(values) == 5, "Five fold differences required for the nominal interval")
    mean = _fr_stats.mean(values)
    half = 2.776445105 * _fr_stats.stdev(values) / _fr_math.sqrt(5)
    return dict(mean_delta_pp=mean, nominal_95ci_low_pp=mean - half,
                nominal_95ci_high_pp=mean + half, nominal_ci_positive=(mean - half > 0),
                nominal_ci_negative=(mean + half < 0), n_fold_differences=5)


def _fr_verdict(delta):
    return "higher observed mean" if delta > 1e-10 else "lower observed mean" if delta < -1e-10 else "tie"


def _fr_index(rows, seeds, folds, variants):
    expected = {(s, f, a, b) for s in seeds for f in folds for a, b in _FR_PAIRS}
    indexed = {}
    for variant in variants:
        subset = [r for r in rows if r["variant"] == variant]
        if not subset:
            continue
        group = {}
        for row in subset:
            _fr_need(row.get("checkpoint_policy", "native") == "native",
                     "Archived comparisons require native checkpoint policy for every study")
            key = (int(row["seed"]), int(row["fold"]), row["source_session"], row["query_session"])
            _fr_need(key not in group, f"Duplicate result in {variant}: {key}")
            _fr_need(all(_fr_math.isfinite(float(row[m])) and 0 <= float(row[m]) <= 1 for m in _FR_METRICS),
                     f"Invalid raw metric/units in {variant}; expected fractions in [0,1]")
            if row.get("image_map5") not in (None, ""):
                _fr_need(abs(float(row["image_map5"]) - float(row["image_mapr"])) < 1e-6,
                         "mAP@R is not mAP@5 for this result")
            group[key] = row
        _fr_need(set(group) == expected,
                 f"INCOMPLETE study {variant}: {len(group)}/{len(expected)} rows; partial results are not pooled")
        indexed[variant] = group
    return indexed


def _fr_mean(group, metric, predicate=lambda key: True):
    return 100 * _fr_stats.mean(float(row[metric]) for key, row in group.items() if predicate(key))


def _fr_summary(indexed, seeds, folds, variants):
    summaries, contrasts = [], []
    baseline = indexed.get("fresh_replay")
    for variant in variants:
        if variant not in indexed:
            summaries.append(
                dict(variant=variant, label=_FR_LABELS.get(variant, variant), status="PENDING", verdict="PENDING"))
            continue
        group = indexed[variant]
        row = dict(variant=variant, label=_FR_LABELS.get(variant, variant), status="COMPLETE", n_seeds=3, n_folds=5,
                   n_forward_pairs=6)
        for metric in _FR_METRICS:
            scores = [_fr_mean(group, metric, lambda k, f=f: k[1] == f) for f in folds]
            row[metric + "_mean_percent"] = _fr_stats.mean(scores)
            row[metric + "_sd_pp"] = _fr_stats.stdev(scores)
            if baseline is None:
                continue
            delta = [scores[i] - _fr_mean(baseline, metric, lambda k, f=f: k[1] == f) for i, f in enumerate(folds)]
            seed_delta = [
                _fr_mean(group, metric, lambda k, s=s: k[0] == s) - _fr_mean(baseline, metric, lambda k, s=s: k[0] == s)
                for s in seeds]
            pair_delta = [_fr_mean(group, metric, lambda k, a=a, b=b: k[2:] == (a, b)) - _fr_mean(baseline, metric,
                                                                                                  lambda k, a=a, b=b: k[
                                                                                                                          2:] == (
                                                                                                                          a,
                                                                                                                          b))
                          for a, b in _FR_PAIRS]
            case_delta = [100 * (float(r[metric]) - float(baseline[k][metric])) for k, r in group.items()]
            ci = _fr_ci(delta)
            comparison = dict(variant=variant, reference="fresh_replay", metric=metric, **ci,
                              verdict="reference" if variant == "fresh_replay" else _fr_verdict(ci["mean_delta_pp"]),
                              seed_wins=sum(x > 1e-10 for x in seed_delta), n_seeds=3,
                              fold_wins=sum(x > 1e-10 for x in delta), n_folds=5,
                              pair_mean_wins=sum(x > 1e-10 for x in pair_delta), n_pair_means=6,
                              seed_fold_pair_wins=sum(x > 1e-10 for x in case_delta),
                              seed_fold_pair_ties=sum(abs(x) <= 1e-10 for x in case_delta), n_seed_fold_pairs=90)
            contrasts.append(comparison)
            if metric == "image_mapr":
                row.update({k: comparison[k] for k in
                            ("mean_delta_pp", "nominal_95ci_low_pp", "nominal_95ci_high_pp", "nominal_ci_positive",
                             "verdict", "seed_wins", "fold_wins", "pair_mean_wins")})
        summaries.append(row)
    return summaries, contrasts


def _fr_table(summary):
    lines = [
        "| Study | Status | mAP@5 (%) | Image Rank-1 (%) | Mean-score Rank-1 (%) | mAP difference vs replay (pp) | Observed outcome |",
        "|---|---|---:|---:|---:|---:|---|"]
    for row in summary:
        if row["status"] == "PENDING":
            cells = [row["label"], "PENDING", "", "", "", "", "PENDING"]
        else:
            values = [f"{row[m + '_mean_percent']:.3f} � {row[m + '_sd_pp']:.3f}" for m in _FR_METRICS]
            delta = "" if "mean_delta_pp" not in row else f"{row['mean_delta_pp']:+.3f}"
            cells = [row["label"], "COMPLETE", *values, delta, row.get("verdict", "reference unavailable")]
        lines.append("| " + " | ".join(cells) + " |")
    return "\n".join(lines)


def _fr_detail_reports(indexed, seeds, folds, folder):
    detailed = {name: [] for name in
                ("by_seed_fold_percent", "by_seed_percent", "by_fold_percent", "by_pair_percent", "by_horizon_percent",
                 "paired_by_seed_fold_pair", "adverse_tail", "longest_gap", "incremental_comparisons")}
    base = indexed.get("fresh_replay")
    for variant, group in indexed.items():
        for name, fields, keys, predicate in (
                ("by_seed_fold_percent", ("seed", "fold"), [(s, f) for s in seeds for f in folds],
                 lambda k, g: k[:2] == g),
                ("by_seed_percent", ("seed",), [(s,) for s in seeds], lambda k, g: k[0] == g[0]),
                ("by_fold_percent", ("fold",), [(f,) for f in folds], lambda k, g: k[1] == g[0]),
                ("by_pair_percent", ("source_session", "query_session"), _FR_PAIRS, lambda k, g: k[2:] == g),
                ("by_horizon_percent", ("horizon",), [(h,) for h in (1, 2, 3)],
                 lambda k, g: _FR_SESSIONS.index(k[3]) - _FR_SESSIONS.index(k[2]) == g[0])):
            for key in keys:
                row = dict(variant=variant, **dict(zip(fields, key)),
                           **{m: _fr_mean(group, m, lambda k: predicate(k, key)) for m in _FR_METRICS})
                if name == "by_pair_percent": row.update(elapsed_days=_FR_DAYS[key[1]] - _FR_DAYS[key[0]])
                if base:
                    row.update(
                        {m + "_delta_pp": row[m] - _fr_mean(base, m, lambda k: predicate(k, key)) for m in _FR_METRICS})
                detailed[name].append(row)
        if base is None or variant == "fresh_replay":
            continue
        for metric in _FR_METRICS:
            cases = []
            for key, row in group.items():
                seed, fold, source, target = key
                old, new = 100 * float(base[key][metric]), 100 * float(row[metric])
                cases.append(dict(variant=variant, metric=metric, seed=seed, fold=fold, source_session=source,
                                  query_session=target,
                                  elapsed_days=_FR_DAYS[target] - _FR_DAYS[source],
                                  horizon=_FR_SESSIONS.index(target) - _FR_SESSIONS.index(source),
                                  replay_percent=old, study_percent=new, delta_pp=new - old))
            detailed["paired_by_seed_fold_pair"].extend(cases)
            detailed["adverse_tail"].extend(
                dict(r, rank_worst=i + 1) for i, r in enumerate(sorted(cases, key=lambda r: r["delta_pp"])[:5]))
            longest = max(r["elapsed_days"] for r in cases)
            deltas = [r["delta_pp"] for r in cases if r["elapsed_days"] == longest]
            detailed["longest_gap"].append(dict(variant=variant, metric=metric, elapsed_days=longest,
                                                mean_delta_pp=_fr_stats.mean(deltas),
                                                median_delta_pp=_fr_stats.median(deltas),
                                                wins=sum(x > 1e-10 for x in deltas),
                                                ties=sum(abs(x) <= 1e-10 for x in deltas),
                                                losses=sum(x < -1e-10 for x in deltas), n=len(deltas),
                                                interpretation="Median is diagnostic; the predeclared mean remains primary. No cases removed."))
    for left, right in (("kd_decay", "kd_original"), ("kd_reliable_decay", "kd_decay"),
                        ("kd_age_reliable_decay", "kd_reliable_decay"), ("kd_cross_session_decay", "kd_reliable_decay"),
                        ("kd_low_strength_decay", "kd_reliable_decay"), ("kd_low_strength_decay", "kd_decay")):
        if left not in indexed or right not in indexed: continue
        for metric in _FR_METRICS:
            d = [_fr_mean(indexed[left], metric, lambda k, f=f: k[1] == f) - _fr_mean(indexed[right], metric,
                                                                                      lambda k, f=f: k[1] == f) for f in
                 folds]
            ci = _fr_ci(d)
            detailed["incremental_comparisons"].append(
                dict(left=left, right=right, metric=metric, **ci, verdict=_fr_verdict(ci["mean_delta_pp"]),
                     interpretation="Comparison of complete prespecified procedures; do not infer unisolated component effects."))
    targeted = []
    comparisons = [(v, ref) for v in NEW_IDS for ref in
                   ('fresh_replay', 'kd_decay', 'kd_reliable_decay', 'kd_age_reliable_decay')]
    comparisons += [('selected_kd', 'selected_previous_kd'), ('selected_any', 'selected_previous_any')]
    for left, right in comparisons:
        if left not in indexed or right not in indexed: continue
        for horizon in ('all', 1, 2, 3):
            for metric in _FR_METRICS:
                def include(k, f):
                    return k[1] == f and (
                                horizon == 'all' or _FR_SESSIONS.index(k[3]) - _FR_SESSIONS.index(k[2]) == horizon)

                left_values = [_fr_mean(indexed[left], metric, lambda k, f=f: include(k, f)) for f in folds]
                right_values = [_fr_mean(indexed[right], metric, lambda k, f=f: include(k, f)) for f in folds]
                ci = _fr_ci([a - b for a, b in zip(left_values, right_values)])
                targeted.append(dict(study=left, reference=right, horizon=horizon, metric=metric,
                                     study_mean_percent=_fr_stats.mean(left_values),
                                     reference_mean_percent=_fr_stats.mean(right_values),
                                     **ci, verdict=_fr_verdict(ci['mean_delta_pp'])))
    detailed['targeted_comparisons'] = targeted
    for name, rows in detailed.items(): _fr_write_csv(folder / (name + ".csv"), rows)
    return detailed


def write_five_study_reports(rows_by_phase, settings, out, selection=None):
    """Write seven-row reports, including PENDING rows, and return summaries.

    ``out`` is the report-root directory. ``settings`` supplies seeds/folds.
    Validation rows may contain validation/train_validation scopes; test rows
    use full_test. Raw metrics must be fractions. A present study must contain
    all 90 seed/fold/pair observations within its scope; partial data raise.
    Optional selection={'kd':{'1':{'winner':variant},...}, 'any':{...}} creates
    SEPARATE selected-policy reports; it never changes the seven fixed rows.
    """
    seeds = tuple(map(int, settings["seeds"]));
    folds = tuple(map(int, settings["folds"]))
    _fr_need(len(set(seeds)) == len(seeds) == 3 and folds == (1, 2, 3, 4, 5),
             "Reports require three distinct seeds and all five original folds")
    _fr_need(set(rows_by_phase) <= {"validation", "test"}, "Unexpected report phase")
    out = _FRPath(out);
    result = {};
    overview = ["# Seven-study comparison", "", _FR_CAPTION, ""]
    for phase in ("validation", "test"):
        rows = rows_by_phase.get(phase, [])
        scopes = ("validation", "train_validation") if phase == "validation" else ("full_test",)
        _fr_need(all(r.get("variant") in _FR_IDS for r in rows), "Unknown study in fixed seven-study report")
        _fr_need(all(r.get("gallery_scope") in scopes for r in rows), f"Unexpected gallery scope in {phase}")
        for scope in scopes:
            rr = [r for r in rows if r["gallery_scope"] == scope]
            indexed = _fr_index(rr, seeds, folds, _FR_IDS)
            summaries, contrasts = _fr_summary(indexed, seeds, folds, _FR_IDS)
            folder = out / phase / scope
            _fr_write_csv(folder / "summary.csv", summaries)
            _fr_write_csv(folder / "paired_vs_replay.csv", contrasts)
            _fr_write_csv(folder / "raw.csv", rr)
            _fr_detail_reports(indexed, seeds, folds, folder)
            table = _fr_table(summaries)
            text = f"# {phase}: {scope}\n\n{table}\n\n{_FR_CAPTION}\n"
            _fr_write_text(folder / "SUMMARY.md", text)
            _fr_write_text(folder / "SUMMARY.txt", text)
            key = phase + "/" + scope
            result[key] = dict(summary=summaries, contrasts=contrasts, complete_studies=list(indexed))
            overview.extend([f"## {phase}: {scope}", "", table, ""])
            if selection:
                selected = {"fresh_replay": indexed["fresh_replay"]} if "fresh_replay" in indexed else {}
                for name, mapping in selection.items():
                    _fr_need(
                        name in ("kd", "any", "previous_kd", "previous_any") and set(mapping) == set(map(str, folds)),
                        "Invalid locked selection mapping")
                    assembled = {}
                    for fold in folds:
                        entry = mapping[str(fold)];
                        winner = entry.get("winner") if isinstance(entry, dict) else entry
                        _fr_need(winner in _FR_IDS, "Selection names an unknown study")
                        if winner not in indexed: assembled = {};break
                        assembled.update({k: r for k, r in indexed[winner].items() if k[1] == fold})
                    if assembled: selected["selected_" + name] = assembled
                policy_ids = ("fresh_replay", "selected_kd", "selected_any", "selected_previous_kd",
                              "selected_previous_any")
                ss, cc = _fr_summary(selected, seeds, folds, tuple(v for v in policy_ids if v in selected))
                _fr_detail_reports(selected, seeds, folds, folder / "selected_policies")
                overview.extend(["### Locked selected policies", "", _fr_table(ss), ""])
                _fr_write_csv(folder / "selected_policy_summary.csv", ss)
                _fr_write_csv(folder / "selected_policy_paired_vs_replay.csv", cc)
            else:
                # A report without a locked selector must not retain old selected-policy results.
                _fr_write_csv(folder / "selected_policy_summary.csv", [])
                _fr_write_csv(folder / "selected_policy_paired_vs_replay.csv", [])
    _fr_write_text(out / "SUMMARY.md", "\n".join(overview) + "\n")
    _fr_write_text(out / "SUMMARY.txt", "\n".join(overview) + "\n")
    _fr_write_text(out / "report_definition.json", _fr_json.dumps(
        dict(caption=_FR_CAPTION, studies=list(_FR_IDS), days=_FR_DAYS, primary_metric="image_mapr",
             missing_results="PENDING; never replaced by zero or imputed",
             training_counts=settings.get("training_counts"),
             checkpoint_sharing="kd_age_reliable_decay S04 reuses the identical kd_reliable_decay S04 checkpoint"),
        indent=2) + "\n")
    return result


def resolve_settings(args):
    root = Path(args.root or PROJECT_ROOT).expanduser().resolve()
    prev = Path(args.previous_out or (
        root / "outputs" / "reviewer_three_seeds_parallel" if args.root else PREVIOUS_OUT)).expanduser().resolve()
    out = Path(
        args.out or (root / "outputs" / "distillation_two_studies_v3" if args.root else OUT)).expanduser().resolve()
    five = Path(args.five_study_out or (
        root / "outputs" / "distillation_five_studies_v2" if args.root else FIVE_STUDY_OUT)).expanduser().resolve()
    data = args.data_root or DATA_ROOT
    if data is None:
        old = prev / "experiment_design.json"
        data = read_json(old).get("data_root") if old.is_file() else None
        if not data or not Path(data).is_dir(): data = root / "data"
    settings = dict(root=str(root), previous_out=str(prev), five_study_out=str(five), out=str(out),
                    data_root=str(Path(data).expanduser().resolve()),
                    seeds=list(SEEDS), folds=list(FOLDS), jobs=args.jobs if args.jobs is not None else JOBS,
                    workers=TRAIN_WORKERS, threads=CPU_THREADS, eval_workers=EVAL_WORKERS, cache_gib=CACHE_EVAL_GIB,
                    device=args.device or DEVICE, fast_s8=FAST_S8,
                    pretrained_offline_workers=OFFLINE_PRETRAINED_WORKERS,
                    progress_interval=PROGRESS_INTERVAL, primary_policy="native",
                    training_counts=dict(total_studies=7, archived_training_runs_reused=210, shared_new_S04_runs=0,
                                         unique_new_training_runs=90, logical_new_training_runs=90))
    need(len(set(settings["seeds"])) == len(settings["seeds"]) == 3, "Exactly three distinct seeds required")
    need(settings["folds"] == [1, 2, 3, 4, 5], "Keep the five original identity folds")
    need(out not in (prev, five) and prev not in out.parents and five not in out.parents,
         "Use a separate OUT; archived experiments are read-only")
    return settings


def print_plan(settings):
    print("[PLAN] Seven studies: five completed, two new KD policies")
    print("[REUSE] 210 completed unique trainings and saved validation/test metrics; no old inference")
    print("[PLAN] 90 unique new runs = 2 candidates x 3 seeds x 5 folds x 3 stages")
    print(
        f"[PARALLEL] {settings['jobs']} concurrent chains; workers={settings['workers']}, CPU threads={settings['threads']}, eval workers=0")
    print("[PROTOCOL] Original native checkpoint selection/teacher chain/RNG protocol; no temporal-epoch reselection")
    print("[SELECTION] Strict temporal-validation mAP@5 over six equally weighted pairs and all three seeds, per fold")
    print("[TEST] Cached controls retained; NEW test inference starts only after validation selection lock")
    print("[OUT]", settings["out"])
    for i, c in enumerate(CONFIGURATIONS, 1): print(f"  Study {i}: {c['label']}")


def is_shared_stage(variant, stage):
    return False  # No shared stages among the two new candidates.


def canonical_stage(settings, seed, fold, variant, stage):
    canonical = "kd_reliable_decay" if is_shared_stage(variant, stage) else variant
    return stage_dir(settings, seed, fold, canonical, stage)


def checkpoint_path(settings, seed, fold, variant, stage):
    return canonical_stage(settings, seed, fold, variant, stage) / "best_checkpoint.pt"


def verify_stage(folder, key=None):
    folder = Path(folder)
    need((folder / "stage_complete.json").is_file(), f"Incomplete stage: {folder}")
    marker = read_json(folder / "stage_complete.json")
    if key is not None: need(marker["key"] == key,
                             f"Resume settings/dependencies changed at {folder}; restore or use a new OUT")
    for rel, digest in marker["files"].items():
        p = folder / rel
        need(p.is_file() and sha256(p) == digest, f"Completed stage artifact changed: {p}")
    if "shared_from" in marker:
        source = Path(marker["shared_from"])
        need(source.resolve() != folder.resolve(), "Self-referential stage alias")
        source_marker = source / "stage_complete.json"
        need(source_marker.is_file() and sha256(source_marker) == marker["shared_marker_sha256"],
             "Shared source-stage marker changed")
        source_saved = read_json(source_marker)
        need("shared_from" not in source_saved, "Nested stage aliases are not supported")
        verify_stage(source)
    return marker


def copy_shared_evaluation(source, target, variant, settings, phase):
    source, target = Path(source), Path(target)
    source_eval = source / ("validation" if phase == "validation" else "test") / "native"
    target_eval = target / ("validation" if phase == "validation" else "test") / "native"
    verify_stage(source)
    marker = read_json(source_eval / "complete.json")
    need(marker["key"]["phase"] == phase and marker["key"]["design_hash"] == settings["design_hash"],
         "Shared evaluation source belongs to a different phase/design")
    need(marker["key"]["checkpoint_sha256"] == sha256(source / "best_checkpoint.pt"),
         "Shared evaluation source checkpoint differs from the retained model")
    for rel, digest in marker["files"].items(): need(sha256(source_eval / rel) == digest,
                                                     "Shared evaluation source changed")
    target_eval.mkdir(parents=True, exist_ok=True)
    key = dict(checkpoint_sha256=marker["key"]["checkpoint_sha256"], policy="native", phase=phase,
               scopes=marker["key"]["scopes"], design_hash=settings["design_hash"],
               shared_source=str(source_eval), shared_source_marker_sha256=sha256(source_eval / "complete.json"))
    if (target_eval / "complete.json").is_file():
        done = read_json(target_eval / "complete.json")
        need(done["key"] == key, "Shared evaluation source/protocol changed")
        for rel, digest in done["files"].items(): need(sha256(target_eval / rel) == digest,
                                                       "Shared evaluation copy changed")
        return read_csv(target_eval / "raw.csv")
    copied = []
    for rel in marker["files"]:
        p = source_eval / rel
        if p.suffix == ".csv":
            rows = read_csv(p)
            for row in rows:
                if "variant" in row: row["variant"] = variant
                row["result_origin"] = "shared_equivalent_S04_stage"
                row["shared_from_variant"] = "kd_reliable_decay"
            write_csv(target_eval / rel, rows)
        else:
            shutil.copyfile(p, target_eval / rel)
        copied.append(rel)
    write_json(target_eval / "complete.json", dict(key=key, files={rel: sha256(target_eval / rel) for rel in copied}))
    return read_csv(target_eval / "raw.csv")


def reuse_shared_stage(R, settings, candidate, seed, fold, stage, cfg, key, folder):
    need(is_shared_stage(candidate["id"], stage), "Only the proven S04 equivalence may share a new training stage")
    source = canonical_stage(settings, seed, fold, candidate["id"], stage)
    original = verify_stage(source)
    other = make_config(R, settings, candidate_for("kd_reliable_decay"), seed, fold)
    a, b = asdict(cfg), asdict(other)
    a.pop("output_root");
    b.pop("output_root")
    need(obj_hash(a) == obj_hash(b), "Shared-stage training configurations differ beyond output paths")
    nearest = DAYS[stage] - DAYS[SESSIONS[SESSIONS.index(stage) - 1]]
    need(all(DAYS[stage] - DAYS[s] <= nearest for s in SESSIONS[:SESSIONS.index(stage) + 1]),
         "Recency factors are not all one; cannot reuse this stage")
    folder.mkdir(parents=True, exist_ok=True)
    write_json(folder / "stage_alias.json",
               dict(shared_from=str(source), source_checkpoint_sha256=original["files"]["best_checkpoint.pt"],
                    reason="S04 has only current S04 and previous S03 images; every recency factor is exactly one",
                    target_study=candidate, source_study="kd_reliable_decay", no_new_training=True))
    copy_shared_evaluation(source, folder, candidate["id"], settings, "validation")
    files = [p for p in folder.rglob("*") if
             p.is_file() and p.suffix in (".csv", ".json") and p.name != "stage_complete.json"]
    write_json(folder / "stage_complete.json", dict(key=key, shared_from=str(source),
                                                    shared_marker_sha256=sha256(source / "stage_complete.json"),
                                                    files={p.relative_to(folder).as_posix(): sha256(p) for p in
                                                           sorted(files)}))
    print("[SHARED S04: NO TRAINING/INFERENCE]", candidate["id"], seed, fold, flush=True)


def train_chain(R, spec):
    settings, job = spec["settings"], spec["payload"]
    candidate = candidate_for(job["variant"])
    need(not candidate["cached"], "Completed controls must never be retrained")
    seed, fold = int(job["seed"]), int(job["fold"])
    cfg = make_config(R, settings, candidate, seed, fold)
    roles = R.ROLES[str(fold)]
    R.build_cst(ENCODER)
    last = teacher_path(settings, seed, fold)
    progress = dict(job_id=spec["job_id"], variant=candidate["id"], seed=seed, fold=fold,
                    completed_stages=0, total_stages=3, unique_new_stages=0, status="STARTING")
    for index, stage in enumerate(STAGES):
        folder = stage_dir(settings, seed, fold, candidate["id"], stage)
        replay = replay_for_stage(R, cfg, stage, roles["train"])
        key = stage_key(settings, candidate, seed, fold, stage, cfg, last, replay_fingerprint(R, replay))
        if (folder / "stage_complete.json").is_file():
            verify_stage(folder, key)
            print("[RESUME VERIFIED]", folder, flush=True)
        else:
            if folder.exists():
                retained = folder.with_name(folder.name + f".incomplete_{time.time_ns()}")
                folder.rename(retained);
                print("[PARTIAL RETAINED]", retained, flush=True)
            if is_shared_stage(candidate["id"], stage):
                reuse_shared_stage(R, settings, candidate, seed, fold, stage, cfg, key, folder)
            else:
                folder.mkdir(parents=True)
                records = R.BASE.collect_records(R.DATA_ROOT, [stage], cfg.train_splits, roles["train"])
                write_json(folder / "run_spec.json", dict(key=key, config=asdict(cfg), study=candidate,
                                                          teacher=str(last), initialization="fresh ImageNet each stage",
                                                          checkpoint_policy="archived native same-session rule",
                                                          native_rng_behavior=True))
                write_json(folder / "training_access.json",
                           dict(n_training_identities=len(roles["train"]), n_current=len(records), n_replay=len(replay),
                                replay_hash=replay_fingerprint(R, replay), records_hash=obj_hash(
                                   [(Path(r.path).relative_to(R.DATA_ROOT).as_posix(), r.identity, r.session) for r in
                                    records])))

                def after_epoch(state, row):
                    progress.update(status="TRAINING", stage=stage, epoch=int(row["epoch"]), max_epochs=cfg.epochs,
                                    training_native_val_map5=100 * float(row["val_image_mapr"]),
                                    seconds_per_epoch=float(row["epoch_time_sec"]))
                    if hasattr(state, "amp_skipped_steps"): progress["skipped_updates"] = int(state.amp_skipped_steps)
                    write_json(spec["status_path"], progress)

                with LegacyKDStudyHooks(R, cfg, candidate, seed, fold, stage, folder, after_epoch=after_epoch):
                    R.CST.run_transition_fold(cfg, fold, roles["train"], roles["validation"], roles["test"], R.IDS,
                                              SESSIONS[SESSIONS.index(stage) - 1], stage, stage, (), None, last, replay,
                                              folder, R.DEVICE_OBJ)
                actual = R.CST.load_replay(folder / "replay_memory.json")
                expected = [x for s in SESSIONS[:SESSIONS.index(stage) + 1] for x in
                            R.CST.seed_replay_from_source(cfg, s, roles["train"])]
                need(replay_fingerprint(R, actual) == replay_fingerprint(R, expected),
                     "Fixed replay differs from original plan")
                progress.update(status="VALIDATING", stage=stage);
                write_json(spec["status_path"], progress)
                evaluation_cache(R, settings, cfg, candidate, seed, fold, stage, folder, "native", "validation")
                (folder / "final_checkpoint.pt").unlink(missing_ok=True)
                files = [p for p in folder.rglob("*") if
                         p.is_file() and p.suffix in (".pt", ".csv", ".json") and p.name != "stage_complete.json"]
                write_json(folder / "stage_complete.json",
                           dict(key=key, files={p.relative_to(folder).as_posix(): sha256(p) for p in sorted(files)}))
        last = checkpoint_path(settings, seed, fold, candidate["id"], stage)
        progress.update(completed_stages=index + 1,
                        unique_new_stages=sum(not is_shared_stage(candidate["id"], s) for s in STAGES[:index + 1]),
                        status="STAGE_COMPLETE", stage=stage)
        write_json(spec["status_path"], progress)
        gc.collect();
        R.TORCH.cuda.empty_cache()
    return dict(job_id=spec["job_id"], phase="train_validate", status="COMPLETE", completed_stages=3,
                unique_new_stages=3)


def test_chain(R, spec):
    settings, job = spec["settings"], spec["payload"]
    lock_path = Path(settings["out"]) / "selection_lock.json"
    need(sha256(lock_path) == settings["selection_lock_sha256"], "Selection lock changed before new test inference")
    lock = read_json(lock_path)
    need(lock["design_hash"] == settings["design_hash"], "New test design mismatch")
    candidate = candidate_for(job["variant"]);
    need(not candidate["cached"], "Do not repeat completed control test inference")
    seed, fold = int(job["seed"]), int(job["fold"])
    cfg = make_config(R, settings, candidate, seed, fold)
    progress = dict(job_id=spec["job_id"], status="TESTING", completed_stages=0, total_stages=3)
    for i, stage in enumerate(STAGES):
        folder = stage_dir(settings, seed, fold, candidate["id"], stage)
        verify_stage(folder)
        cp = checkpoint_path(settings, seed, fold, candidate["id"], stage)
        need(sha256(cp) == lock["checkpoints"][cp.relative_to(Path(settings["out"])).as_posix()],
             "Locked checkpoint changed")
        if is_shared_stage(candidate["id"], stage):
            copy_shared_evaluation(canonical_stage(settings, seed, fold, candidate["id"], stage), folder,
                                   candidate["id"], settings, "test")
        else:
            evaluation_cache(R, settings, cfg, candidate, seed, fold, stage, folder, "native", "test")
        progress.update(completed_stages=i + 1, stage=stage);
        write_json(spec["status_path"], progress)
    return dict(job_id=spec["job_id"], phase="test", status="COMPLETE", completed_stages=3)


def worker_main(path):
    spec = read_json(path)
    try:
        settings = spec["settings"]
        design = read_json(Path(settings["out"]) / "experiment_design.json")
        need(obj_hash(design) == settings["design_hash"], "Frozen experiment manifest changed")
        need(own_code_hash() == design["own_code_hash"], "Runner changed while jobs were queued")
        need(source_files(settings["root"]) == design["source_hashes"], "Project source changed while jobs were queued")
        j = spec["payload"];
        teacher = design["teachers"][f"{j['seed']}/{j['fold']}"]
        need(sha256(teacher["path"]) == teacher["sha256"], "Initial PST teacher changed")
        R = init_runtime(settings)
        result = train_chain(R, spec) if spec["phase"] == "train_validate" else test_chain(R, spec)
        write_json(spec["worker_result"], result);
        write_json(spec["status_path"], result)
    except BaseException as exc:
        write_json(spec["status_path"],
                   dict(job_id=spec["job_id"], phase=spec.get("phase"), status="FAILED", error=repr(exc)))
        traceback.print_exc();
        raise


def job_specs(settings, phase):
    specs = []
    for fold in settings["folds"]:
        for seed in settings["seeds"]:
            for variant in NEW_IDS:
                folder = chain_dir(settings, seed, fold, variant)
                dependencies = []
                if variant == "kd_age_reliable_decay":
                    source = stage_dir(settings, seed, fold, "kd_reliable_decay", "S04")
                    dependencies = [str(source / (
                        "stage_complete.json" if phase == "train_validate" else "test/native/complete.json"))]
                specs.append(dict(job_id=f"{variant}_s{seed}_f{fold}", folder=str(folder),
                                  ready_paths=dependencies, status_path=str(folder / f"progress_{phase}.json"),
                                  worker_result=str(folder / f"result_{phase}.json"),
                                  payload=dict(variant=variant, seed=seed, fold=fold)))
    return specs


def new_rows(settings, phase, require_complete=False):
    all_rows = []
    for variant in NEW_IDS:
        candidate_rows = [];
        complete = True
        for seed in settings["seeds"]:
            for fold in settings["folds"]:
                for stage in STAGES:
                    folder = stage_dir(settings, seed, fold, variant, stage)
                    target = folder / ("validation" if phase == "validation" else "test") / "native"
                    if not (target / "complete.json").is_file(): complete = False;continue
                    marker = read_json(target / "complete.json")
                    for rel, digest in marker["files"].items(): need(sha256(target / rel) == digest,
                                                                     "New evaluation file changed: " + str(
                                                                         target / rel))
                    candidate_rows.extend(read_csv(target / "raw.csv"))
        if require_complete: need(complete, f"Study incomplete: {variant}/{phase}")
        if complete: all_rows.extend(candidate_rows)
    return all_rows


def combined_rows(settings, archived, require_validation=False, require_test=False):
    return dict(validation=archived["validation"] + new_rows(settings, "validation", require_validation),
                test=archived["test"] + new_rows(settings, "test", require_test))


def audit_training_outputs(settings):
    rows = []
    for spec in job_specs(settings, "train_validate"):
        j = spec["payload"]
        for stage in STAGES:
            target = stage_dir(settings, j["seed"], j["fold"], j["variant"], stage)
            marker = verify_stage(target)
            source = canonical_stage(settings, j["seed"], j["fold"], j["variant"], stage)
            summary = read_json(source / "training_summary.json")
            rows.append(
                dict(**j, stage=stage, source_folder=str(source), shared_stage=is_shared_stage(j["variant"], stage),
                     epochs_run=summary["epochs_run"], best_epoch=summary["best_epoch"],
                     selection_reason=summary["selection_reason"],
                     native_same_session_map5_percent=100 * summary["best_val_image_mapr"],
                     teacher=summary["teacher_checkpoint"], checkpoint_sha256=sha256(source / "best_checkpoint.pt")))
    write_csv(Path(settings["out"]) / "reports" / "training_checkpoint_audit.csv", rows)
    need(sum(not r["shared_stage"] for r in rows) == 90 and sum(r["shared_stage"] for r in rows) == 0,
         "Unique/shared training count mismatch")


def lock_validation(settings, archived):
    out = Path(settings["out"])
    need(not (out / "selection_lock.json").exists(), "A selection lock already exists")
    rows = combined_rows(settings, archived, require_validation=True)
    strict = [r for r in rows["validation"] if r["gallery_scope"] == "validation"]
    _, agg = grouped_scores(strict, settings["seeds"], settings["folds"], CANDIDATE_IDS)
    selection = dict(kd=select_folds(agg, settings["folds"], CANDIDATE_IDS[1:]),
                     any=select_folds(agg, settings["folds"], CANDIDATE_IDS),
                     previous_kd=archived["five_provenance"]["selection"]["kd"],
                     previous_any=archived["five_provenance"]["selection"]["any"])
    audit_training_outputs(settings)
    files = {};
    checkpoints = {}
    for spec in job_specs(settings, "train_validate"):
        j = spec["payload"]
        for stage in STAGES:
            folder = stage_dir(settings, j["seed"], j["fold"], j["variant"], stage)
            marker = verify_stage(folder)
            files[(folder / "stage_complete.json").relative_to(out).as_posix()] = sha256(folder / "stage_complete.json")
            cp = checkpoint_path(settings, j["seed"], j["fold"], j["variant"], stage)
            checkpoints[cp.relative_to(out).as_posix()] = sha256(cp)
    for dirname in ("archived_controls", "archived_five_studies"):
        for p in (out / dirname).glob("*"):
            if p.is_file(): files[p.relative_to(out).as_posix()] = sha256(p)
    lock = dict(status="LOCKED_BEFORE_NEW_STUDY_TESTS", design_hash=settings["design_hash"], selection=selection,
                selection_metric="strict temporal validation mAP@5", checkpoint_policy="native archived rule",
                checkpoints=checkpoints, validation_artifacts=files, new_test_queries_used_for_selection=False,
                archived_test_results_previously_observed=True, training_counts=settings["training_counts"],
                timestamp_utc=time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()))
    write_json(out / "selection_lock.json", lock)
    write_five_study_reports(rows, settings, out / "reports", selection=selection)
    print("[LOCKED VALIDATION CHOICES]",
          {kind: {f: v["winner"] for f, v in choices.items()} for kind, choices in selection.items()}, flush=True)
    return lock


def verify_lock(settings):
    out = Path(settings["out"]);
    lock = read_json(out / "selection_lock.json")
    need(lock["design_hash"] == settings["design_hash"], "Selection lock design changed")
    for rel, digest in {**lock["validation_artifacts"], **lock["checkpoints"]}.items():
        need((out / rel).is_file() and sha256(out / rel) == digest, "Locked artifact changed: " + rel)
    return lock


def prepare_design(R, settings, archived):
    out = Path(settings["out"]);
    old = archived["original_design"]
    source = source_files(settings["root"])
    # Verify every archived training implementation; runner MODE is intentionally normalized.
    for rel, digest in old["source_hashes"].items():
        p = Path(settings["root"]) / rel
        if rel == "run_reviewer_three_seeds.py":
            txt = p.read_text(encoding="utf-8").replace("\r\n", "\n")
            observed = hashlib.sha256(re.sub(r"(?m)^MODE\s*=.*$", "MODE = '<phase>'", txt).encode()).hexdigest()
        else:
            observed = sha256(p, True)
        need(observed == digest, "Archived training source differs: " + rel)
    need(settings["seeds"] == old["seeds"] and settings["folds"] == old["folds"],
         "Seeds/folds differ from cached controls")
    need(R.objhash(R.ROLES) == old["roles_hash"], "Identity assignments differ from cached controls")
    for current, previous in (("workers", "train_workers"), ("eval_workers", "eval_workers"),
                              ("cache_gib", "cache_eval_gib"), ("fast_s8", "fast_s8")):
        need(settings[current] == old[previous], f"Keep archived {current}={old[previous]} when reusing controls")
    execution = read_json(Path(settings["previous_out"]) / "parallel_execution.json")
    need(settings["threads"] == execution["threads"], "CPU thread count differs from cached controls")
    need(R.DATA_ROOT.is_dir(), f"Set DATA_ROOT or --data-root to your existing images: {R.DATA_ROOT}")
    data, counts = R.dataset_manifest();
    need(R.objhash(data) == old["dataset_digest"], "Image data differ from cached controls")
    import timm, torchvision, numpy, PIL, cv2
    versions = dict(torch=R.TORCH.__version__, timm=timm.__version__, torchvision=torchvision.__version__,
                    numpy=numpy.__version__, pillow=PIL.__version__, opencv=cv2.__version__)
    need(versions == old["versions"],
         f"Use the original CUDA environment for cached-control comparison. Current={versions}; archived={old['versions']}")
    device_name = R.TORCH.cuda.get_device_name(R.DEVICE_OBJ)
    need(device_name == old["device_name"], "Use the original A100 device type for this reuse study")
    teachers = {}
    previous_out = Path(settings["previous_out"])
    old_lock = read_json(previous_out / "selection_lock.json")
    frozen_artifacts = old_lock["selected_artifact_hashes"]
    for seed in settings["seeds"]:
        for fold in settings["folds"]:
            p = teacher_path(settings, seed, fold)
            need(p.is_file(), f"Missing existing PST teacher: {p}; keep the original S03 checkpoint available")
            marker_path = p.parent / "reviewer_complete.json"
            mark = read_json(marker_path);
            digest = sha256(p)
            need(digest == mark["checkpoint_sha256"], "PST teacher changed")
            cp_rel = p.relative_to(previous_out).as_posix()
            marker_rel = marker_path.relative_to(previous_out).as_posix()
            need(digest == frozen_artifacts.get(cp_rel), "PST teacher differs from the original locked checkpoint")
            need(sha256(marker_path) == frozen_artifacts.get(marker_rel),
                 "PST completion record differs from the original selection lock")
            kd_marker = previous_out / f"seed_{seed:04d}" / "cst" / "fresh_replay_distillation" / "S03_to_S04" / f"fold_{fold:02d}" / "reviewer_complete.json"
            need(digest == read_json(kd_marker)["key"]["dependencies"]["teacher"],
                 "PST teacher differs from the teacher used by the archived KD control")
            ck = trust_load(R, p);
            check_roles(ck, R, seed, fold)
            need(ck["config"].get("source_session") == "S03", "Initial teacher must be from S03")
            teachers[f"{seed}/{fold}"] = dict(path=str(p), sha256=digest, bytes=p.stat().st_size);
            del ck
    frozen = {k: v for k, v in settings.items() if k != "progress_interval"}
    design = dict(version=VERSION, settings=frozen, candidates=list(CONFIGURATIONS), own_code_hash=own_code_hash(),
                  source_hashes=source, roles_hash=old["roles_hash"], dataset_digest=old["dataset_digest"],
                  versions=versions, device_name=device_name,
                  teachers=teachers, archived_provenance_hash=obj_hash(archived["provenance"]),
                  original_design_hash=obj_hash(old), five_study_provenance_hash=obj_hash(archived["five_provenance"]),
                  native_rng_protocol_retained=True,
                  checkpoint_selection="original same-session validation with original tie breaks and early stopping",
                  teacher_chain="same-study preceding native checkpoint; no new shared stages",
                  new_kd_hypotheses="cross-session reliability; approximately strength-matched decay",
                  future_test_gap_used_in_training=False, test_fold_specific_hyperparameters=False)
    path = out / "experiment_design.json"
    if path.is_file():
        need(read_json(path) == design,
             "Design/environment/data/source changed. Restore settings or use a new OUT; MODE may change")
    else:
        need(not any(out.glob("runs/**/stage_complete.json")), "New outputs exist without their frozen design")
        write_json(path, design);
        write_csv(out / "dataset_manifest.csv", data);
        write_csv(out / "dataset_image_counts.csv", counts)
        write_json(out / "identity_roles.json", R.ROLES);
        write_json(out / "dataset_audit.json", dataset_audit(data))
    settings["design_hash"] = obj_hash(design)
    return design


def preflight_audit(R, settings, design):
    out = Path(settings["out"]);
    path = out / "runtime_audit.json"
    if path.is_file():
        saved = read_json(path)
        need(saved["design_hash"] == settings["design_hash"] and saved["status"] == "PASS", "Runtime audit mismatch")
        return
    # Reuse the completed stride-8 audit under the verified exact source/environment.
    previous = Path(settings["previous_out"]) / "stride8_equivalence_audit.json"
    old_audit = read_json(previous)
    old_design = read_json(Path(settings["previous_out"]) / "experiment_design.json")
    need(old_audit["design_hash"] == R.objhash(old_design) and old_audit["audit"]["status"] == "PASS",
         "The original stride-8 audit is missing or invalid")
    seed, fold = settings["seeds"][0], settings["folds"][0]
    cfg = make_config(R, settings, candidate_for("kd_cross_session_decay"), seed, fold)
    numerical = audit_legacy_kd_hooks(R, cfg, seed, fold, out / "audit")
    numerical["extension_tensor_checks"] = extension_tensor_audit(R.DEVICE_OBJ)
    with preserved_rng(R):
        owner = LegacyKDStudyHooks(R, cfg, candidate_for('kd_cross_session_decay'), seed, fold, 'S04',
                                   out / 'audit' / 'cross_session')
        owner.folder.mkdir(parents=True, exist_ok=True)
        owner.original_make_train_loader = R.CST.make_train_loader
        ids = R.ROLES[str(fold)]['train']
        loader, mapping = owner._train_loader(cfg, 'S04', ids, replay_for_stage(R, cfg, 'S04', ids))
        ck = trust_load(R, teacher_path(settings, seed, fold));
        check_roles(ck, R, seed, fold)
        model = R.architecture(ENCODER, len(mapping), cfg.emb_dim, False, 'CST', R.FAST_S8)
        model.load_state_dict(ck['model'], strict=True)
        model = model.to(R.DEVICE_OBJ).eval().requires_grad_(False)
        refs = build_cross_session_bank(owner, model)
        need(tuple(refs.shape) == (2, len(mapping), cfg.emb_dim) and bool(R.TORCH.isfinite(refs).all()),
             'Real S04 bank audit failed')
        numerical['real_training_only_bank'] = dict(status='PASS', shape=list(refs.shape),
                                                    report='audit/cross_session/cross_session_bank.json')
        del refs, model, ck, loader, owner
    gc.collect();
    R.TORCH.cuda.empty_cache()
    write_json(path, dict(status="PASS", design_hash=settings["design_hash"],
                          reused_stride8_audit_sha256=sha256(previous), new_kd_audit=numerical,
                          no_control_training_or_inference=True,
                          extension_note="tensor, native loader and training-only prototype-bank audits; no control retraining"))
    print("[AUDIT PASS] Reused original stride-8 check; new loss/loader/equivalence checks passed", flush=True)


def disk_budget(settings, design):
    out = Path(settings["out"])
    complete = sum(1 for p in out.glob("runs/*/*/fold_*/S*/stage_complete.json") if "shared_from" not in read_json(p))
    size = max(v["bytes"] for v in design["teachers"].values())
    needed = (max(0, 90 - complete) + 3 * settings["jobs"]) * size + 2 * 1024 ** 3
    free = shutil.disk_usage(out).free
    print(f"[DISK] Conservative remaining estimate {needed / 1024 ** 3:.1f} GiB; free {free / 1024 ** 3:.1f} GiB",
          flush=True)
    need(free > needed, "Insufficient output disk space for retained new checkpoints")


def verify_complete_test(settings):
    out = Path(settings["out"]);
    marker = read_json(out / "TEST_COMPLETE.json")
    need(marker["selection_lock_sha256"] == sha256(out / "selection_lock.json"), "Completed test lock changed")
    for rel, digest in marker["test_report_files"].items(): need(sha256(out / rel) == digest,
                                                                 "Final report changed: " + rel)
    new_rows(settings, "test", require_complete=True)  # validates detailed per-query/identity checksums too


def final_reports(settings, archived, lock):
    out = Path(settings["out"])
    rows = combined_rows(settings, archived, require_validation=True, require_test=True)
    result = write_five_study_reports(rows, settings, out / "reports", selection=lock["selection"])
    files = {p.relative_to(out).as_posix(): sha256(p) for p in (out / "reports").rglob("*") if p.is_file()}
    write_json(out / "TEST_COMPLETE.json",
               dict(status="COMPLETE", selection_lock_sha256=sha256(out / "selection_lock.json"),
                    test_report_files=files))
    print((out / "reports" / "SUMMARY.md").read_text(encoding="utf-8"), flush=True)
    return result


def export_results(settings):
    out = Path(settings["out"]);
    need(out.is_dir(), "No results to export")
    target = out / "distillation_two_studies_analysis.zip";
    temp = target.with_suffix(".tmp")
    paths = [p for p in out.rglob("*") if p.is_file() and p.suffix in (".json", ".csv", ".md", ".txt", ".tex", ".log")
             and not any(".incomplete_" in part for part in p.parts)]
    with zipfile.ZipFile(temp, "w", compression=zipfile.ZIP_DEFLATED, compresslevel=5) as z:
        for p in sorted(paths): z.write(p, p.relative_to(out))
        z.write(Path(__file__), "code/run_distillation_two_studies.py")
        root = Path(settings["root"])
        for rel in ("run_reviewer_three_seeds.py", "reviewer_reference.json", "reviewer_s8.py", "reviewer_reports.py",
                    "reviewer_eval_cache.py"):
            p = root / rel
            if p.is_file(): z.write(p, "code/" + rel)
        for p in sorted((root / "src").glob("*.py")): z.write(p, "code/src/" + p.name)
    os.replace(temp, target);
    print("[EXPORT]", target, flush=True);
    return target


def report_only(settings, archived):
    out = Path(settings["out"])
    if (out / "TEST_COMPLETE.json").is_file():
        # Reports are already verified against the locked study. Read them; do not rewrite frozen files.
        verify_complete_test(settings)
        print((out / "reports" / "SUMMARY.md").read_text(encoding="utf-8"), flush=True)
        return
    rows = combined_rows(settings, archived)
    # Some studies may still be pending. Never select configurations from an incomplete grid.
    selection = None
    if (out / "selection_lock.json").is_file():
        locked_settings = dict(settings, design_hash=obj_hash(read_json(out / "experiment_design.json")))
        selection = verify_lock(locked_settings)["selection"]
    write_five_study_reports(rows, settings, out / "reports", selection=selection)
    print((out / "reports" / "SUMMARY.md").read_text(encoding="utf-8"), flush=True)


def extension_tensor_audit(device):
    import torch
    import torch.nn.functional as F
    # Analytic examples: source-specific reference exclusion and wrong-identity gate.
    ref = torch.stack([torch.eye(3), torch.eye(3)]).to(device)
    z = torch.eye(3, device=device).repeat(2, 1)
    labels = torch.arange(3, device=device).repeat(2)
    ages = torch.tensor([29] * 3 + [0] * 3, device=device)
    gate, margin = cross_session_gate(z, labels, ages, ref, {'S03': 29, 'S04': 0})
    need(bool((gate > .99).all()) and bool((margin > .99).all()), 'Cross-session positive gate audit failed')
    bad, _ = cross_session_gate(z, (labels + 1) % 3, ages, ref, {'S03': 29, 'S04': 0})
    need(bool((bad == 0).all()), 'Wrong identity must be rejected')
    # Verify the actual cross-session loss backpropagates only through student.
    from types import SimpleNamespace
    s = (z + torch.roll(z, 1, 1) * .15).detach().requires_grad_(True)
    teacher = z.clone().requires_grad_(True)
    owner = SimpleNamespace(cross_refs=ref, source_ages={'S03': 29, 'S04': 0})
    loss, info = extended_study_loss(s, teacher, labels, ages, 1, candidate_for('kd_cross_session_decay'), 'S04', owner)
    loss.backward()
    need(
        s.grad is not None and bool(torch.isfinite(s.grad).all()) and float(s.grad.norm()) > 0 and teacher.grad is None,
        'Student/teacher gradient isolation failed')
    zero, _ = extended_study_loss(s, teacher, (labels + 1) % 3, ages, 1, candidate_for('kd_cross_session_decay'), 'S04',
                                  owner)
    need(float(zero.detach()) == 0., 'Zero-reliability loss must be zero')
    return dict(status='PASS', cross_session_gate=True, wrong_identity_zero=True, finite_student_grad=True,
                teacher_detached=True, all_zero_weights=True)


def self_test():
    need(len(CONFIGURATIONS) == 7 and sum(not c["cached"] for c in CONFIGURATIONS) == 2, "Study-count mismatch")
    settings = dict(out="/unused", seeds=[42, 123, 2026], folds=[1, 2, 3, 4, 5])
    jobs = job_specs(settings, "train_validate")
    need(len(jobs) == 30 and len({j["job_id"] for j in jobs}) == 30, "Chain-count mismatch")
    count = sum(not is_shared_stage(j["payload"]["variant"], s) for j in jobs for s in STAGES)
    need(count == 90, "Unique training count must be 90")
    for c in CONFIGURATIONS[5:]:
        need(alpha_at(c, 1) == alpha_at(c, 10) == c["alpha"] and abs(
            alpha_at(c, 30) - c["alpha"] / 2) < 1e-12 and alpha_at(c, 50) == 0, "Schedule mismatch")
    nearest = DAYS["S04"] - DAYS["S03"]
    need(all(
        1. if DAYS["S04"] - DAYS[s] == 0 else min(1., nearest / (DAYS["S04"] - DAYS[s])) == 1. for s in ("S03", "S04")),
         "S04 equivalence failed")
    need(abs((DAYS["S05"] - DAYS["S04"]) / (DAYS["S05"] - DAYS["S03"]) - 30 / 59) < 1e-12,
         "Historical age mapping failed")
    rows = []
    for c in CONFIGURATIONS:
        for seed in settings["seeds"]:
            for fold in settings["folds"]:
                for source, target in PAIRS:
                    value = .75 + (.02 if c["id"] == "kd_decay" else 0)
                    rows.append(dict(variant=c["id"], seed=seed, fold=fold, source_session=source, query_session=target,
                                     checkpoint_policy="native", gallery_scope="full_test", image_map5=value,
                                     **{k: value for k in METRICS}))
    _, agg = grouped_scores(rows, settings["seeds"], settings["folds"], CANDIDATE_IDS)
    need(all(v["winner"] == "kd_decay" for v in select_folds(agg, settings["folds"], CANDIDATE_IDS).values()),
         "Selection failed")
    with tempfile.TemporaryDirectory() as td:
        choices = select_folds(agg, settings["folds"], CANDIDATE_IDS)
        write_five_study_reports(dict(test=rows), settings, Path(td), selection={"kd": choices, "any": choices})
        need((Path(td) / "SUMMARY.md").is_file(), "Report generation failed")
        write_five_study_reports(dict(test=[r for r in rows if r["variant"] in CANDIDATE_IDS[:2]]), settings,
                                 Path(td) / "pending")
        need("PENDING" in (Path(td) / "pending" / "SUMMARY.md").read_text(), "Pending study was not disclosed")
    print("[SELF-TEST PASS] Seven studies, 90 unique new runs, schedules, selectors and pending/winner reporting")


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("command", nargs="?", default=MODE,
                        choices=("report", "plan", "self-test", "audit", "train_validate", "test", "all", "export",
                                 "_worker"))
    for arg in ("root", "data-root", "previous-out", "five-study-out", "out", "device"): parser.add_argument("--" + arg)
    parser.add_argument("--jobs", type=int)
    parser.add_argument("--spec", help=argparse.SUPPRESS)
    return parser.parse_args()


def main():
    args = parse_args()
    if args.command == "_worker": need(args.spec, "Missing worker specification");worker_main(args.spec);return
    if args.command == "self-test": self_test();return
    settings = resolve_settings(args);
    print_plan(settings)
    if args.command == "plan": return
    if args.command == "export": export_results(settings);return
    out = Path(settings["out"]);
    out.mkdir(parents=True, exist_ok=True)
    with exclusive_launcher(out):
        archived = import_completed_studies(settings)
        if args.command == "report": report_only(settings, archived);return
        source_files(settings["root"]);
        validate_parallel_resources(settings)
        R = init_runtime(settings);
        design = prepare_design(R, settings, archived)
        lock_path = out / "selection_lock.json"
        if not lock_path.is_file():
            need(not any(out.glob("runs/**/test/native/complete.json")),
                 "New-study test results exist without their selection lock. Restore the original lock before resuming.")
        if args.command == "test":
            need(lock_path.is_file(), "Run all or train_validate to lock validation before NEW testing")
        elif not lock_path.exists():
            report_only(settings, archived)  # known controls and honest pending rows
            if args.command != "audit": disk_budget(settings, design)
            preflight_audit(R, settings, design)
            if args.command == "audit": return
            prime_pretrained_cache(R, settings)
            run_parallel(job_specs(settings, "train_validate"), settings, "train_validate")
            lock_validation(settings, archived)
        elif args.command == "audit":
            preflight_audit(R, settings, design);return
        lock = verify_lock(settings)
        if args.command == "train_validate":
            print("[VALIDATION COMPLETE] No NEW test queries evaluated; archived control tests were reused", flush=True)
            export_results(settings);
            return
        settings["selection_lock_sha256"] = sha256(lock_path)
        if (out / "TEST_COMPLETE.json").is_file():
            verify_complete_test(settings);
            print("[ALREADY COMPLETE] Reused verified final reports", flush=True)
        else:
            run_parallel(job_specs(settings, "test"), settings, "test")
            final_reports(settings, archived, lock)
        export_results(settings)
        print("[COMPLETE]", out, flush=True)


if __name__ == "__main__":
    main()
