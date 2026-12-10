#!/usr/bin/env python3
"""Six-way five-fold ablation for temporal fish Re-ID.

This runner evaluates six protocol-matched variants:

1. Full CST: sequential initialization + replay + distillation.
2. Sequential + replay: sequential initialization + replay, no distillation.
3. Sequential + distillation: sequential initialization + distillation, no replay.
4. Sequential only: sequential initialization, no replay, no distillation.
5. Fresh + replay: fresh pretrained student per transition + replay, no distillation.
6. Fresh + replay + distillation: fresh pretrained student per transition + replay
   while the previous selected model is used only as teacher.

For the final controlled paper ablation, replay-enabled variants use the same
deterministic replay samples (``fixed_sorted``) so differences are not confounded
by model-dependent exemplar selection. Distillation is applied only to the
L2-normalized retrieval embeddings; no classifier-logit KL term is used. All
variants share folds, data, optimizer, same-session train+validation-gallery
checkpoint selection, blind full-gallery forward testing, and the
S8+MixStyle+GeM+BN encoder.

The report directory includes overall and horizon summaries, all forward rows,
paired effects versus Full CST, targeted scientific contrasts, training
efficiency, replay-manifest audits, and paper-ready tables/plots.

Default load: 6 variants x 3 adaptations x 5 folds = 90 trainings.
Use ``--folds_to_run 1`` for a smoke test.
"""

from __future__ import annotations

import argparse
import csv
import importlib.util
import json
import math
import os
import sys
from collections import defaultdict
from dataclasses import asdict, dataclass, fields, replace
from pathlib import Path
from typing import Any, Dict, Iterable, List, Mapping, Optional, Sequence, Tuple

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
import numpy as np

THIS_FILE = Path(__file__).resolve()
PROJECT_ROOT = THIS_FILE.parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

DEFAULT_CTS_SCRIPT = THIS_FILE.with_name(
    "main_continual_identity_disjoint_temporal_cv_sixway_ablation_rerun.py"
)
DEFAULT_DATA_ROOT = PROJECT_ROOT / "data"
DEFAULT_OUTPUT_ROOT = (
    PROJECT_ROOT
    / "outputs"
    / "cst_sixway_ablation_embedding_distill_trainval_blind_v2_rerun"
)
DEFAULT_BASELINE_OUTPUT_ROOT = (
    PROJECT_ROOT
    / "outputs"
    / "encoder_ablation_causal_saturation_aware_v2"
    / "train_S03_val_S03"
    / "s8_mixstyle_gem_bn"
)

SESSION_DEFAULTS = ("S03", "S04", "S05", "S06", "S07")
GRID_COLOR = "#D7D7D7"
VARIANT_COLORS = {
    "full_cst": "#0072B2",
    "sequential_replay": "#D55E00",
    "sequential_distillation": "#009E73",
    "sequential_only": "#CC79A7",
    "fresh_replay": "#666666",
    "fresh_replay_distillation": "#56B4E9",
}


@dataclass(frozen=True)
class AblationVariant:
    name: str
    table_name: str
    use_initialization: bool
    use_replay: bool
    use_distillation: bool


DEFAULT_VARIANTS: Tuple[AblationVariant, ...] = (
    # AblationVariant("full_cst", "Full CST", True, True, True),
    # AblationVariant(
    #     "sequential_replay", "Sequential + replay", True, True, False
    # ),
    # AblationVariant(
    #     "sequential_distillation", "Sequential + distillation", True, False, True
    # ),
    # AblationVariant(
    #     "sequential_only", "Sequential only", True, False, False
    # ),
    # AblationVariant(
    #     "fresh_replay", "Fresh + replay", False, True, False
    # ),
    AblationVariant(
        "fresh_replay_distillation",
        "Fresh + replay + distillation",
        False, True, True,
    ),
)

METRICS = (
    "image_rank1",
    "image_recall5",
    "image_map5",
    "image_mapr",
    "proto_rank1",
    "vote_rank1",
    "mean_score_rank1",
)


def finite_float(value: Any, default: float = float("nan")) -> float:
    try:
        result = float(value)
    except (TypeError, ValueError):
        return default
    return result if math.isfinite(result) else default


def mean_std(values: Iterable[Any]) -> Tuple[float, float, int]:
    clean = [finite_float(value) for value in values]
    clean = [value for value in clean if math.isfinite(value)]
    if not clean:
        return float("nan"), float("nan"), 0
    return (
        float(np.mean(clean)),
        float(np.std(clean, ddof=1)) if len(clean) > 1 else 0.0,
        len(clean),
    )


def t95_multiplier(n: int) -> float:
    """Two-sided 95% Student-t multiplier for the small fold sample."""
    values = {
        2: 12.706, 3: 4.303, 4: 3.182, 5: 2.776,
        6: 2.571, 7: 2.447, 8: 2.365, 9: 2.306,
        10: 2.262, 11: 2.228, 12: 2.201, 13: 2.179,
        14: 2.160, 15: 2.145, 16: 2.131, 17: 2.120,
        18: 2.110, 19: 2.101, 20: 2.093, 21: 2.086,
        22: 2.080, 23: 2.074, 24: 2.069, 25: 2.064,
        26: 2.060, 27: 2.056, 28: 2.052, 29: 2.048,
        30: 2.045,
    }
    return values.get(n, 1.96) if n >= 2 else float("nan")


def read_csv_rows(path: Path) -> List[Dict[str, str]]:
    if not path.is_file():
        return []
    with path.open("r", newline="", encoding="utf-8-sig") as handle:
        return list(csv.DictReader(handle))


def write_csv_rows(path: Path, rows: Sequence[Mapping[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    if not rows:
        return
    fieldnames: List[str] = []
    for row in rows:
        for key in row:
            if key not in fieldnames:
                fieldnames.append(key)
    temporary = path.with_name(path.name + ".tmp")
    with temporary.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)
    os.replace(temporary, path)


def write_json(path: Path, value: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + ".tmp")
    with temporary.open("w", encoding="utf-8") as handle:
        json.dump(value, handle, indent=2, sort_keys=True)
    os.replace(temporary, path)


def write_text(path: Path, value: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + ".tmp")
    temporary.write_text(value, encoding="utf-8")
    os.replace(temporary, path)


def save_figure(
        figure: plt.Figure,
        path_without_suffix: Path,
        save_pdf: bool,
) -> None:
    png = path_without_suffix.with_suffix(".png")
    temporary_png = png.with_name(png.stem + ".tmp.png")
    figure.savefig(temporary_png, dpi=300, bbox_inches="tight")
    os.replace(temporary_png, png)
    if save_pdf:
        pdf = path_without_suffix.with_suffix(".pdf")
        temporary_pdf = pdf.with_name(pdf.stem + ".tmp.pdf")
        figure.savefig(temporary_pdf, bbox_inches="tight")
        os.replace(temporary_pdf, pdf)
    plt.close(figure)


def load_cts_module(script_path: Path):
    script_path = script_path.expanduser().resolve()
    if not script_path.is_file():
        raise FileNotFoundError(
            f"CTS runner not found: {script_path}. Use --cts_script to select it."
        )
    project_root = script_path.parent
    if str(project_root) not in sys.path:
        sys.path.insert(0, str(project_root))
    module_name = "_cst_identity_disjoint_temporal_cv_for_ablation"
    specification = importlib.util.spec_from_file_location(module_name, script_path)
    if specification is None or specification.loader is None:
        raise ImportError(f"Could not load CTS runner from {script_path}")
    module = importlib.util.module_from_spec(specification)
    sys.modules[module_name] = module
    specification.loader.exec_module(module)
    expected_api = "cst_sixway_embedding_distill_v2"
    actual_api = getattr(module, "API_VERSION", None)
    if actual_api != expected_api:
        raise RuntimeError(
            f"CTS companion API mismatch: expected {expected_api!r}, got {actual_api!r}. "
            f"Loaded file: {script_path}"
        )
    required = (
        "Config", "run", "plot_average_transfer_curves", "transfer_specs"
    )
    missing = [name for name in required if not hasattr(module, name)]
    if missing:
        raise AttributeError(
            f"CTS runner is missing the required API: {', '.join(missing)}"
        )
    return module


def selected_variants(names: Optional[Sequence[str]]) -> List[AblationVariant]:
    by_name = {variant.name: variant for variant in DEFAULT_VARIANTS}
    if not names:
        return list(DEFAULT_VARIANTS)
    unknown = sorted(set(names) - set(by_name))
    if unknown:
        raise ValueError(
            f"Unknown variants: {unknown}. Available: {sorted(by_name)}"
        )
    return [variant for variant in DEFAULT_VARIANTS if variant.name in set(names)]


def temporal_horizon(
        sessions: Sequence[str], source_session: str, query_session: str
) -> int:
    positions = {session: index for index, session in enumerate(sessions)}
    if source_session not in positions or query_session not in positions:
        return -1
    return positions[query_session] - positions[source_session]


def build_cts_config(cts, args, variant: AblationVariant):
    defaults = cts.Config()
    available = {item.name for item in fields(defaults)}
    requested: Dict[str, Any] = {
        "data_root": str(args.data_root),
        "output_root": str(args.out_root / variant.name),
        "baseline_output_root": str(args.baseline_output_root),
        "sessions": tuple(args.sessions),
        "train_splits": tuple(args.train_splits),
        "gallery_split": args.gallery_split,
        "query_split": args.query_split,
        "gallery_images_per_identity": args.gallery_images_per_identity,
        "validation_gallery_scope": args.validation_gallery_scope,
        "test_gallery_scope": args.test_gallery_scope,
        "num_folds": args.num_folds,
        "seed": args.seed,
        "expected_images_per_split": args.expected_images_per_split,
        "expected_num_identities": args.expected_num_identities,
        "strict_dataset": not args.non_strict_dataset,
        "strict_image_count": args.strict_image_count,
        "epochs": args.epochs,
        "batch_size": args.batch_size,
        "pk_P": args.pk_P,
        "pk_K": args.pk_K,
        "emb_dim": args.emb_dim,
        "img_size": args.img_size,
        "encoder_variant": "s8_mixstyle_gem_bn",
        "feature_level": "s8",
        "use_highres_fusion": False,
        "use_mixstyle_high": False,
        "use_mixstyle_s8": True,
        "use_gem": True,
        "use_bnneck": True,
        "use_global_context": False,
        "use_sequential_initialization": variant.use_initialization,
        "replay_selection_mode": args.replay_selection_mode,
        "lr": args.lr,
        "lr_min": args.lr_min,
        "weight_decay": args.weight_decay,
        "warmup_epochs": args.warmup_epochs,
        "accum_steps": args.accum_steps,
        "grad_clip": args.grad_clip,
        "proto_tri_w": args.proto_tri_w,
        "proto_tri_margin": args.proto_tri_margin,
        "tri_w": args.tri_w,
        "tri_margin": args.tri_margin,
        "ce_w": args.ce_w,
        "proto_w": args.proto_w,
        "label_smoothing": args.label_smoothing,
        "soft_triplet_epochs": args.soft_triplet_epochs,
        "distill_emb_alpha": (
            args.distill_emb_alpha if variant.use_distillation else 0.0
        ),
        "replay_per_session": (
            args.replay_per_session if variant.use_replay else 0
        ),
        "early_stop_patience": args.early_stop_patience,
        "early_stop_min_delta": args.early_stop_min_delta,
        "min_epochs": args.min_epochs,
        "selection_metric": "image_mapr",
        "selection_map_tolerance": args.selection_map_tolerance,
        "geometry_min_delta": args.geometry_min_delta,
        "rankme_min_delta": args.rankme_min_delta,
        "alignment_weight": args.alignment_weight,
        "uniformity_weight": args.uniformity_weight,
        "test_every": max(0, args.test_every),
        "plot_every": max(0, args.plot_every),
        "save_plot_pdf": not args.no_plot_pdf,
        "plots_only": args.plots_only,
        "num_workers_train": args.num_workers_train,
        "num_workers_eval": args.num_workers_eval,
        "amp": not args.no_amp,
        "style_dir": args.style_dir,
        "top_k": args.top_k,
        "folds_to_run": tuple(args.folds_to_run),
        "overwrite": args.overwrite,
    }
    missing = sorted(set(requested) - available)
    if missing:
        raise AttributeError(
            "The selected CTS Config is older than this ablation runner and lacks: "
            + ", ".join(missing)
        )
    return replace(defaults, **requested)


def collect_forward_rows(
        out_root: Path,
        variants: Sequence[AblationVariant],
        sessions: Sequence[str],
) -> List[Dict[str, Any]]:
    rows: List[Dict[str, Any]] = []
    for variant in variants:
        variant_root = out_root / variant.name
        for path in sorted(
                variant_root.glob("*_to_*/fold_*/all_test_session_metrics.csv")
        ):
            for source in read_csv_rows(path):
                row: Dict[str, Any] = dict(source)
                row.update({
                    "variant": variant.name,
                    "table_name": variant.table_name,
                    "initialization": int(variant.use_initialization),
                    "replay": int(variant.use_replay),
                    "distillation": int(variant.use_distillation),
                    "temporal_horizon": temporal_horizon(
                        sessions,
                        str(source.get("source_session", "")),
                        str(source.get("query_session", "")),
                    ),
                    "result_path": str(path),
                })
                rows.append(row)
    return rows


def group_rows(
        rows: Sequence[Mapping[str, Any]], keys: Sequence[str]
) -> Dict[Tuple[Any, ...], List[Mapping[str, Any]]]:
    result: Dict[Tuple[Any, ...], List[Mapping[str, Any]]] = defaultdict(list)
    for row in rows:
        result[tuple(row.get(key) for key in keys)].append(row)
    return result


def make_per_fold_performance(
        forward_rows: Sequence[Mapping[str, Any]],
) -> List[Dict[str, Any]]:
    output: List[Dict[str, Any]] = []
    groups = group_rows(forward_rows, ("variant", "fold"))
    for (variant, fold), rows in sorted(groups.items()):
        record: Dict[str, Any] = {
            "variant": variant,
            "fold": int(float(fold)),
            "n_forward_evals": len(rows),
        }
        for metric in METRICS:
            mean, _, _ = mean_std(row.get(metric) for row in rows)
            record[f"mean_{metric}"] = mean
        output.append(record)
    return output


def make_summary_by_variant(
        forward_rows: Sequence[Mapping[str, Any]],
        per_fold_rows: Sequence[Mapping[str, Any]],
        variants: Sequence[AblationVariant],
) -> List[Dict[str, Any]]:
    variant_lookup = {variant.name: variant for variant in variants}
    raw_groups = group_rows(forward_rows, ("variant",))
    fold_groups = group_rows(per_fold_rows, ("variant",))
    output: List[Dict[str, Any]] = []
    for variant in variants:
        rows = raw_groups.get((variant.name,), [])
        folds = fold_groups.get((variant.name,), [])
        if not rows:
            continue
        record: Dict[str, Any] = {
            "variant": variant.name,
            "table_name": variant.table_name,
            "initialization": int(variant.use_initialization),
            "replay": int(variant.use_replay),
            "distillation": int(variant.use_distillation),
            "n_forward_evals": len(rows),
            "n_folds": len(folds),
        }
        for metric in METRICS:
            mean, _, _ = mean_std(row.get(metric) for row in rows)
            fold_mean, fold_std, n = mean_std(
                row.get(f"mean_{metric}") for row in folds
            )
            ci = (
                t95_multiplier(n) * fold_std / math.sqrt(n)
                if n >= 2 else float("nan")
            )
            record[f"mean_{metric}"] = mean
            record[f"mean_{metric}_percent"] = 100.0 * mean
            record[f"fold_mean_{metric}"] = fold_mean
            record[f"fold_std_{metric}"] = fold_std
            record[f"fold_95ci_halfwidth_{metric}"] = ci
        output.append(record)
    return output


def make_summary_by_horizon(
        forward_rows: Sequence[Mapping[str, Any]],
        variants: Sequence[AblationVariant],
) -> List[Dict[str, Any]]:
    groups = group_rows(forward_rows, ("variant", "temporal_horizon"))
    output: List[Dict[str, Any]] = []
    for variant in variants:
        horizons = sorted(
            int(key[1]) for key in groups if key[0] == variant.name
        )
        for horizon in horizons:
            rows = groups[(variant.name, horizon)]
            record: Dict[str, Any] = {
                "variant": variant.name,
                "table_name": variant.table_name,
                "temporal_horizon": horizon,
                "n_forward_evals": len(rows),
                "n_folds": len({int(float(row["fold"])) for row in rows}),
            }
            for metric in METRICS:
                mean, std, _ = mean_std(row.get(metric) for row in rows)
                record[f"mean_{metric}"] = mean
                record[f"std_{metric}"] = std
            output.append(record)
    return output


def make_paired_component_effects(
        forward_rows: Sequence[Mapping[str, Any]],
        variants: Sequence[AblationVariant],
) -> Tuple[List[Dict[str, Any]], List[Dict[str, Any]]]:
    key_fields = ("fold", "transition", "query_session")
    indexed = {
        (str(row["variant"]),) + tuple(str(row[key]) for key in key_fields): row
        for row in forward_rows
    }
    full_keys = {
        key[1:]: row for key, row in indexed.items() if key[0] == "full_cst"
    }
    fold_effects: List[Dict[str, Any]] = []
    for variant in variants:
        paired: Dict[int, List[Tuple[Mapping[str, Any], Mapping[str, Any]]]] = defaultdict(list)
        for key, full_row in full_keys.items():
            candidate = indexed.get((variant.name,) + key)
            if candidate is not None:
                paired[int(float(key[0]))].append((candidate, full_row))
        for fold, pairs in sorted(paired.items()):
            record: Dict[str, Any] = {
                "variant": variant.name,
                "fold": fold,
                "n_paired_forward_evals": len(pairs),
            }
            for metric in METRICS:
                differences = [
                    100.0 * (
                            finite_float(candidate.get(metric))
                            - finite_float(full.get(metric))
                    )
                    for candidate, full in pairs
                ]
                mean, _, _ = mean_std(differences)
                record[f"delta_{metric}_vs_full_pp"] = mean
            fold_effects.append(record)

    effects: List[Dict[str, Any]] = []
    groups = group_rows(fold_effects, ("variant",))
    variant_lookup = {variant.name: variant for variant in variants}
    for variant in variants:
        rows = groups.get((variant.name,), [])
        if not rows:
            continue
        record: Dict[str, Any] = {
            "variant": variant.name,
            "table_name": variant_lookup[variant.name].table_name,
            "n_folds": len(rows),
            "n_paired_forward_evals": sum(
                int(row["n_paired_forward_evals"]) for row in rows
            ),
        }
        for metric in METRICS:
            column = f"delta_{metric}_vs_full_pp"
            mean, std, n = mean_std(row.get(column) for row in rows)
            ci = (
                t95_multiplier(n) * std / math.sqrt(n)
                if n >= 2 else float("nan")
            )
            record[column] = mean
            record[f"std_{column}"] = std
            record[f"ci95_low_{column}"] = mean - ci
            record[f"ci95_high_{column}"] = mean + ci
            record[f"loss_from_full_{metric}_pp"] = -mean
        effects.append(record)
    return fold_effects, effects


def collect_convergence_rows(
        out_root: Path,
        variants: Sequence[AblationVariant],
) -> List[Dict[str, Any]]:
    output: List[Dict[str, Any]] = []
    for variant in variants:
        variant_root = out_root / variant.name
        for summary_path in sorted(
                variant_root.glob("*_to_*/fold_*/training_summary.json")
        ):
            with summary_path.open("r", encoding="utf-8") as handle:
                summary = json.load(handle)
            fold_dir = summary_path.parent
            history = read_csv_rows(fold_dir / "training_history.csv")
            first = history[0] if history else {}
            last = history[-1] if history else {}
            best_score = finite_float(summary.get("best_selection_score"))
            first_score = finite_float(first.get("val_image_mapr"))
            epoch_times = [finite_float(row.get("epoch_time_sec")) for row in history]
            peak_memory = [finite_float(row.get("peak_memory_mb")) for row in history]
            output.append({
                "variant": variant.name,
                "table_name": variant.table_name,
                "transition": summary.get("transition", fold_dir.parent.name),
                "fold": int(summary.get("fold", fold_dir.name.split("_")[-1])),
                "epochs_run": int(summary.get("epochs_run", len(history))),
                "best_epoch": int(summary.get("best_epoch", 0)),
                "first_epoch_val_image_mapr": first_score,
                "best_val_image_mapr": best_score,
                "adaptation_gain_first_to_best": best_score - first_score,
                "last_epoch_val_image_mapr": finite_float(last.get("val_image_mapr")),
                "first_epoch_loss": finite_float(first.get("loss")),
                "last_epoch_loss": finite_float(last.get("loss")),
                "mean_epoch_time_sec": mean_std(epoch_times)[0],
                "total_training_time_sec": sum(
                    value for value in epoch_times if math.isfinite(value)
                ),
                "mean_images_per_sec": mean_std(
                    row.get("images_per_sec") for row in history
                )[0],
                "peak_memory_mb": max(
                    (value for value in peak_memory if math.isfinite(value)),
                    default=float("nan"),
                ),
                "replay_items_before": summary.get("replay_items_before", ""),
                "replay_items_after": summary.get("replay_items_after", ""),
                "distillation_type": summary.get("distillation_type", ""),
                "distill_emb_alpha": summary.get("distill_emb_alpha", ""),
                "initial_checkpoint": summary.get("initial_checkpoint", ""),
                "best_checkpoint": summary.get("best_checkpoint", ""),
            })
    return output


def make_convergence_summary(
        rows: Sequence[Mapping[str, Any]],
        variants: Sequence[AblationVariant],
) -> List[Dict[str, Any]]:
    groups = group_rows(rows, ("variant",))
    output: List[Dict[str, Any]] = []
    columns = (
        "epochs_run", "best_epoch", "first_epoch_val_image_mapr",
        "best_val_image_mapr", "adaptation_gain_first_to_best",
        "first_epoch_loss", "last_epoch_loss", "mean_epoch_time_sec",
        "total_training_time_sec", "mean_images_per_sec", "peak_memory_mb",
    )
    for variant in variants:
        group = groups.get((variant.name,), [])
        if not group:
            continue
        record: Dict[str, Any] = {
            "variant": variant.name,
            "table_name": variant.table_name,
            "n_transition_folds": len(group),
            "total_training_time_hours": sum(
                finite_float(row.get("total_training_time_sec"), 0.0)
                for row in group
            ) / 3600.0,
        }
        for column in columns:
            mean, std, _ = mean_std(row.get(column) for row in group)
            record[f"mean_{column}"] = mean
            record[f"std_{column}"] = std
        output.append(record)
    return output


def collect_average_curve_rows(
        out_root: Path,
        variants: Sequence[AblationVariant],
) -> List[Dict[str, Any]]:
    output: List[Dict[str, Any]] = []
    for variant in variants:
        by_transition_epoch: Dict[
            Tuple[str, int], Dict[str, List[float]]
        ] = defaultdict(lambda: {"loss": [], "mapr": []})
        for path in sorted(
                (out_root / variant.name).glob("*_to_*/fold_*/training_history.csv")
        ):
            transition = path.parent.parent.name
            for row in read_csv_rows(path):
                key = (transition, int(float(row["epoch"])))
                by_transition_epoch[key]["loss"].append(finite_float(row["loss"]))
                by_transition_epoch[key]["mapr"].append(
                    finite_float(row["val_image_mapr"])
                )
        for (transition, epoch), values in sorted(by_transition_epoch.items()):
            loss_mean, loss_std, n_loss = mean_std(values["loss"])
            map_mean, map_std, n_map = mean_std(values["mapr"])
            output.append({
                "variant": variant.name,
                "table_name": variant.table_name,
                "transition": transition,
                "epoch": epoch,
                "n_folds": min(n_loss, n_map),
                "loss_mean": loss_mean,
                "loss_std": loss_std,
                "val_image_mapr_mean": map_mean,
                "val_image_mapr_std": map_std,
            })
    return output


def validation_limits(series: Sequence[Mapping[str, np.ndarray]]) -> Tuple[float, float]:
    if not series:
        return 0.0, 1.0
    means = [item["mean"] for item in series if len(item["mean"])]
    lowers = [
        np.clip(item["mean"] - item["std"], 0.0, 1.0)
        for item in series if len(item["mean"])
    ]
    uppers = [
        np.clip(item["mean"] + item["std"], 0.0, 1.0)
        for item in series if len(item["mean"])
    ]
    if not means:
        return 0.0, 1.0
    first = [float(values[0]) for values in means]
    low = min(first + [float(values.min()) for values in lowers])
    high = max(float(values.max()) for values in uppers)
    span = max(0.0, high - low)
    padding = max(0.005, 0.12 * span)
    lower, upper = max(0.0, low - padding), min(1.0, high + padding)
    if upper - lower < 0.04:
        lower = max(0.0, upper - 0.04)
    return lower, upper


def curve_series(
        rows: Sequence[Mapping[str, Any]], variant: str, transition: str
) -> Optional[Dict[str, np.ndarray]]:
    selected = [
        row for row in rows
        if row["variant"] == variant and row["transition"] == transition
    ]
    if not selected:
        return None
    selected.sort(key=lambda row: int(row["epoch"]))
    return {
        "epoch": np.asarray([int(row["epoch"]) for row in selected]),
        "loss_mean": np.asarray([finite_float(row["loss_mean"]) for row in selected]),
        "loss_std": np.asarray([finite_float(row["loss_std"]) for row in selected]),
        "map_mean": np.asarray([
            finite_float(row["val_image_mapr_mean"]) for row in selected
        ]),
        "map_std": np.asarray([
            finite_float(row["val_image_mapr_std"]) for row in selected
        ]),
    }


def plot_transition_curves(
        report_dir: Path,
        curve_rows: Sequence[Mapping[str, Any]],
        variants: Sequence[AblationVariant],
        save_pdf: bool,
) -> None:
    transitions = sorted({str(row["transition"]) for row in curve_rows})
    variant_lookup = {variant.name: variant for variant in variants}
    for transition in transitions:
        figure, loss_axis = plt.subplots(
            figsize=(11.4, 6.8), constrained_layout=True
        )
        map_axis = loss_axis.twinx()
        map_bands: List[Mapping[str, np.ndarray]] = []
        plotted = []
        for variant in variants:
            values = curve_series(curve_rows, variant.name, transition)
            if values is None:
                continue
            color = VARIANT_COLORS[variant.name]
            epoch = values["epoch"]
            loss_axis.plot(
                epoch, values["loss_mean"], color=color, linewidth=2.3,
                linestyle="-", alpha=0.9,
            )
            loss_axis.fill_between(
                epoch,
                np.maximum(0.0, values["loss_mean"] - values["loss_std"]),
                values["loss_mean"] + values["loss_std"],
                color=color, alpha=0.08, linewidth=0,
            )
            map_axis.plot(
                epoch, values["map_mean"], color=color, linewidth=2.4,
                linestyle="--",
            )
            map_axis.fill_between(
                epoch,
                np.clip(values["map_mean"] - values["map_std"], 0.0, 1.0),
                np.clip(values["map_mean"] + values["map_std"], 0.0, 1.0),
                color=color, alpha=0.16, linewidth=0,
            )
            map_bands.append({"mean": values["map_mean"], "std": values["map_std"]})
            plotted.append(variant)
        if not plotted:
            plt.close(figure)
            continue
        loss_axis.set_xlabel("Epoch")
        loss_axis.set_ylabel("Five-fold mean training loss")
        loss_axis.set_ylim(bottom=0.0)
        map_axis.set_ylabel("Five-fold mean validation mAP@R")
        map_axis.set_ylim(*validation_limits(map_bands))
        loss_axis.grid(axis="y", color=GRID_COLOR, linewidth=0.8)
        loss_axis.set_axisbelow(True)
        loss_axis.set_title(
            f"{transition.replace('_to_', ' � ')}: CST component ablation "
            "(mean � 1 SD)"
        )
        variant_handles = [
            Line2D([0], [0], color=VARIANT_COLORS[item.name], lw=3,
                   label=item.table_name)
            for item in plotted
        ]
        metric_handles = [
            Line2D([0], [0], color="#333333", lw=2.4, linestyle="-",
                   label="Training loss"),
            Line2D([0], [0], color="#333333", lw=2.4, linestyle="--",
                   label="Validation mAP@R"),
        ]
        first = loss_axis.legend(
            handles=variant_handles, title="Variant", loc="upper center",
            ncol=min(4, len(variant_handles)), frameon=True,
        )
        loss_axis.add_artist(first)
        loss_axis.legend(handles=metric_handles, loc="upper right", frameon=True)
        save_figure(
            figure,
            report_dir / f"training_curves_{transition}_variants",
            save_pdf,
        )


def plot_all_transition_small_multiples(
        report_dir: Path,
        curve_rows: Sequence[Mapping[str, Any]],
        variants: Sequence[AblationVariant],
        save_pdf: bool,
) -> None:
    transitions = sorted({str(row["transition"]) for row in curve_rows})
    if not transitions:
        return
    figure, axes = plt.subplots(
        len(transitions), 2,
        figsize=(13.2, 3.8 * len(transitions)),
        squeeze=False,
        constrained_layout=True,
    )
    for row_index, transition in enumerate(transitions):
        loss_axis, map_axis = axes[row_index]
        map_bands: List[Mapping[str, np.ndarray]] = []
        for variant in variants:
            values = curve_series(curve_rows, variant.name, transition)
            if values is None:
                continue
            color = VARIANT_COLORS[variant.name]
            epoch = values["epoch"]
            loss_axis.plot(epoch, values["loss_mean"], color=color, lw=2.1)
            loss_axis.fill_between(
                epoch,
                np.maximum(0.0, values["loss_mean"] - values["loss_std"]),
                values["loss_mean"] + values["loss_std"],
                color=color, alpha=0.09, linewidth=0,
            )
            map_axis.plot(epoch, values["map_mean"], color=color, lw=2.1)
            map_axis.fill_between(
                epoch,
                np.clip(values["map_mean"] - values["map_std"], 0.0, 1.0),
                np.clip(values["map_mean"] + values["map_std"], 0.0, 1.0),
                color=color, alpha=0.14, linewidth=0,
            )
            map_bands.append({"mean": values["map_mean"], "std": values["map_std"]})
        title = transition.replace("_to_", " � ")
        loss_axis.set_title(f"{title}  training loss")
        map_axis.set_title(f"{title}  validation mAP@R")
        loss_axis.set_ylim(bottom=0.0)
        map_axis.set_ylim(*validation_limits(map_bands))
        for axis in (loss_axis, map_axis):
            axis.set_xlabel("Epoch")
            axis.grid(axis="y", color=GRID_COLOR, linewidth=0.75)
            axis.set_axisbelow(True)
        loss_axis.set_ylabel("Mean � 1 SD")
        map_axis.set_ylabel("Mean � 1 SD")
    handles = [
        Line2D([0], [0], color=VARIANT_COLORS[item.name], lw=3,
               label=item.table_name)
        for item in variants
    ]
    figure.legend(
        handles=handles, loc="outside upper center", ncol=min(4, len(handles)),
        title="CST variant",
    )
    save_figure(
        figure,
        report_dir / "cst_ablation_training_curves_all_transitions",
        save_pdf,
    )


def plot_paper_metrics(
        report_dir: Path,
        summary_rows: Sequence[Mapping[str, Any]],
        save_pdf: bool,
) -> None:
    if not summary_rows:
        return
    labels = [str(row["table_name"]) for row in summary_rows]
    x = np.arange(len(labels))
    width = 0.35
    rank1 = np.asarray([100.0 * finite_float(row["mean_image_rank1"]) for row in summary_rows])
    mapr = np.asarray([100.0 * finite_float(row["mean_image_mapr"]) for row in summary_rows])
    rank1_err = np.asarray([100.0 * finite_float(row["fold_std_image_rank1"], 0.0) for row in summary_rows])
    mapr_err = np.asarray([100.0 * finite_float(row["fold_std_image_mapr"], 0.0) for row in summary_rows])
    figure, axis = plt.subplots(figsize=(10.5, 6.2), constrained_layout=True)
    axis.bar(x - width / 2, rank1, width, yerr=rank1_err, capsize=4,
             color="#56B4E9", label="Rank-1")
    axis.bar(x + width / 2, mapr, width, yerr=mapr_err, capsize=4,
             color="#E69F00", label="mAP@R")
    low = min(float(rank1.min()), float(mapr.min()))
    axis.set_ylim(max(0.0, low - 5.0), 100.5)
    axis.set_ylabel("Forward-evaluation performance (%)")
    axis.set_xticks(x, labels, rotation=12, ha="right")
    axis.grid(axis="y", color=GRID_COLOR, linewidth=0.8)
    axis.set_axisbelow(True)
    axis.legend()
    axis.set_title("CST component ablation: mean over valid forward evaluations")
    save_figure(figure, report_dir / "cst_ablation_mean_metrics", save_pdf)


def plot_horizon_summary(
        report_dir: Path,
        horizon_rows: Sequence[Mapping[str, Any]],
        variants: Sequence[AblationVariant],
        save_pdf: bool,
) -> None:
    if not horizon_rows:
        return
    figure, axis = plt.subplots(figsize=(9.8, 6.2), constrained_layout=True)
    for variant in variants:
        rows = [row for row in horizon_rows if row["variant"] == variant.name]
        rows.sort(key=lambda row: int(row["temporal_horizon"]))
        if not rows:
            continue
        x = np.asarray([int(row["temporal_horizon"]) for row in rows])
        y = np.asarray([100.0 * finite_float(row["mean_image_mapr"]) for row in rows])
        error = np.asarray([100.0 * finite_float(row["std_image_mapr"], 0.0) for row in rows])
        axis.errorbar(
            x, y, yerr=error, marker="o", linewidth=2.3, capsize=4,
            color=VARIANT_COLORS[variant.name], label=variant.table_name,
        )
    axis.set_xlabel("Forward temporal horizon (sessions)")
    axis.set_ylabel("Image mAP@R (%)")
    axis.set_xticks(sorted({int(row["temporal_horizon"]) for row in horizon_rows}))
    axis.grid(color=GRID_COLOR, linewidth=0.8)
    axis.set_axisbelow(True)
    axis.legend(title="Variant")
    axis.set_title("CST robustness as temporal distance increases")
    save_figure(figure, report_dir / "cst_ablation_by_horizon", save_pdf)


def plot_component_effects(
        report_dir: Path,
        effects: Sequence[Mapping[str, Any]],
        save_pdf: bool,
) -> None:
    rows = [row for row in effects if row["variant"] != "full_cst"]
    if not rows:
        return
    labels = [str(row["table_name"]) for row in rows]
    values = np.asarray([
        finite_float(row["delta_image_mapr_vs_full_pp"]) for row in rows
    ])
    low = np.asarray([
        finite_float(row["ci95_low_delta_image_mapr_vs_full_pp"]) for row in rows
    ])
    high = np.asarray([
        finite_float(row["ci95_high_delta_image_mapr_vs_full_pp"]) for row in rows
    ])
    errors = np.vstack((values - low, high - values))
    y = np.arange(len(rows))
    figure, axis = plt.subplots(figsize=(9.4, 5.4), constrained_layout=True)
    colors = [VARIANT_COLORS[str(row["variant"])] for row in rows]
    axis.barh(y, values, xerr=errors, capsize=4, color=colors, alpha=0.88)
    axis.axvline(0.0, color="#222222", linewidth=1.2)
    axis.set_yticks(y, labels)
    axis.invert_yaxis()
    axis.set_xlabel("Change in image mAP@R relative to Full CST (percentage points)")
    axis.grid(axis="x", color=GRID_COLOR, linewidth=0.8)
    axis.set_axisbelow(True)
    axis.set_title("Paired five-fold CST component effects (mean and 95% CI)")
    save_figure(figure, report_dir / "cst_ablation_effects_vs_full", save_pdf)


def plot_transition_heatmap(
        report_dir: Path,
        forward_rows: Sequence[Mapping[str, Any]],
        variants: Sequence[AblationVariant],
        save_pdf: bool,
) -> None:
    columns = sorted({
        (str(row["transition"]), str(row["query_session"]))
        for row in forward_rows
    })
    if not columns:
        return
    matrix = np.full((len(variants), len(columns)), np.nan)
    for row_index, variant in enumerate(variants):
        for column_index, (transition, query) in enumerate(columns):
            selected = [
                row for row in forward_rows
                if row["variant"] == variant.name
                   and row["transition"] == transition
                   and row["query_session"] == query
            ]
            matrix[row_index, column_index] = mean_std(
                row.get("image_mapr") for row in selected
            )[0]
    figure_width = max(10.0, 1.55 * len(columns))
    figure, axis = plt.subplots(
        figsize=(figure_width, 4.8), constrained_layout=True
    )
    valid = matrix[np.isfinite(matrix)]
    lower = max(0.0, float(valid.min()) - 0.03) if valid.size else 0.0
    image = axis.imshow(matrix, aspect="auto", cmap="viridis", vmin=lower, vmax=1.0)
    for row_index in range(matrix.shape[0]):
        for column_index in range(matrix.shape[1]):
            value = matrix[row_index, column_index]
            if math.isfinite(value):
                color = "white" if value < (lower + 1.0) / 2 else "black"
                axis.text(column_index, row_index, f"{100.0 * value:.2f}",
                          ha="center", va="center", color=color, fontsize=9)
    axis.set_yticks(
        np.arange(len(variants)), [variant.table_name for variant in variants]
    )
    axis.set_xticks(
        np.arange(len(columns)),
        [f"{transition.replace('_to_', '�')}\nquery {query}"
         for transition, query in columns],
        rotation=25, ha="right",
    )
    axis.set_title("Five-fold mean image mAP@R by forward evaluation")
    colorbar = figure.colorbar(image, ax=axis)
    colorbar.set_label("Image mAP@R")
    save_figure(figure, report_dir / "cst_ablation_transition_heatmap", save_pdf)


def write_paper_table(
        report_dir: Path,
        summary_rows: Sequence[Mapping[str, Any]],
        effects: Sequence[Mapping[str, Any]],
) -> None:
    effect_lookup = {str(row["variant"]): row for row in effects}
    rows: List[Dict[str, Any]] = []
    for summary in summary_rows:
        variant = str(summary["variant"])
        effect = effect_lookup.get(variant, {})
        delta = finite_float(effect.get("delta_image_mapr_vs_full_pp"))
        rows.append({
            "variant": summary["table_name"],
            "initialization": "yes" if int(summary["initialization"]) else "no",
            "replay": "yes" if int(summary["replay"]) else "no",
            "distillation": "yes" if int(summary["distillation"]) else "no",
            "rank1_percent": 100.0 * finite_float(summary["mean_image_rank1"]),
            "map_at5_percent": 100.0 * finite_float(summary["mean_image_map5"]),
            "map_at_r_percent": 100.0 * finite_float(summary["mean_image_mapr"]),
            "delta_map_at_r_vs_full_pp": (
                "" if variant == "full_cst" or not math.isfinite(delta) else delta
            ),
        })
    write_csv_rows(report_dir / "cst_ablation_paper_table.csv", rows)

    markdown = [
        "| Variant | Init. | Replay | Distill. | Rank-1 (%) | mAP@5 (%) | mAP@R (%) | �mAP@R vs full (pp) |",
        "|---|:---:|:---:|:---:|---:|---:|---:|---:|",
    ]
    for row in rows:
        delta = row["delta_map_at_r_vs_full_pp"]
        delta_text = "" if delta == "" else f"{float(delta):+.2f}"
        markdown.append(
            f"| {row['variant']} | {row['initialization']} | {row['replay']} | "
            f"{row['distillation']} | {float(row['rank1_percent']):.2f} | "
            f"{float(row['map_at5_percent']):.2f} | "
            f"{float(row['map_at_r_percent']):.2f} | {delta_text} |"
        )
    write_text(
        report_dir / "cst_ablation_paper_table.md",
        "\n".join(markdown) + "\n",
    )

    latex = [
        r"\begin{tabular}{lcccrrrr}",
        r"\toprule",
        r"Variant & Init. & Replay & Distill. & Rank-1 (\%) & $mAP@5$ (\%) & $mAP@R$ (\%) & $\Delta mAP@R$ vs full (pp) \\",
        r"\midrule",
    ]
    for row in rows:
        mark = lambda value: r"$\checkmark$" if value == "yes" else r"--"
        delta = row["delta_map_at_r_vs_full_pp"]
        delta_text = r"--" if delta == "" else f"{float(delta):+.2f}"
        latex.append(
            f"{row['variant']} & {mark(row['initialization'])} & "
            f"{mark(row['replay'])} & {mark(row['distillation'])} & "
            f"{float(row['rank1_percent']):.2f} & "
            f"{float(row['map_at5_percent']):.2f} & "
            f"{float(row['map_at_r_percent']):.2f} & {delta_text} " + r"\\"
        )
    latex.extend((r"\bottomrule", r"\end{tabular}"))
    write_text(
        report_dir / "cst_ablation_paper_table.tex",
        "\n".join(latex) + "\n",
    )


TARGETED_CONTRASTS: Tuple[Tuple[str, str, str], ...] = (
    (
        "fresh_vs_sequential_with_replay_no_distill",
        "fresh_replay",
        "sequential_replay",
    ),
    (
        "fresh_vs_sequential_with_replay_and_distill",
        "fresh_replay_distillation",
        "full_cst",
    ),
    (
        "distillation_effect_fresh",
        "fresh_replay_distillation",
        "fresh_replay",
    ),
    (
        "distillation_effect_sequential",
        "full_cst",
        "sequential_replay",
    ),
    (
        "replay_effect_sequential_no_distill",
        "sequential_replay",
        "sequential_only",
    ),
    (
        "replay_effect_sequential_with_distill",
        "full_cst",
        "sequential_distillation",
    ),
    (
        "combined_replay_distill_vs_sequential_only",
        "full_cst",
        "sequential_only",
    ),
)


def make_targeted_contrasts(
        forward_rows: Sequence[Mapping[str, Any]],
        variants: Sequence[AblationVariant],
) -> Tuple[List[Dict[str, Any]], List[Dict[str, Any]], List[Dict[str, Any]]]:
    """Create matched fold-level, overall, and horizon-specific contrasts.

    Delta is always left variant minus right variant in percentage points.
    Pairing key is fold + transition + query session, so every contrast compares
    exactly the same forward evaluation.
    """
    active = {variant.name for variant in variants}
    lookup = {
        (str(row["variant"]), int(float(row["fold"])), str(row["transition"]),
         str(row["query_session"])): row
        for row in forward_rows
    }
    names = {variant.name: variant.table_name for variant in variants}
    fold_rows: List[Dict[str, Any]] = []
    horizon_fold_rows: List[Dict[str, Any]] = []

    for contrast, left, right in TARGETED_CONTRASTS:
        if left not in active or right not in active:
            continue
        pair_keys = sorted({
            (fold, transition, query)
            for variant, fold, transition, query in lookup
            if variant == left and (right, fold, transition, query) in lookup
        })
        by_fold: Dict[int, List[Tuple[Mapping[str, Any], Mapping[str, Any]]]] = defaultdict(list)
        by_horizon_fold: Dict[Tuple[int, int], List[Tuple[Mapping[str, Any], Mapping[str, Any]]]] = defaultdict(list)
        for fold, transition, query in pair_keys:
            a = lookup[(left, fold, transition, query)]
            b = lookup[(right, fold, transition, query)]
            by_fold[fold].append((a, b))
            horizon = int(a.get("temporal_horizon", -1))
            by_horizon_fold[(horizon, fold)].append((a, b))

        for fold, pairs in sorted(by_fold.items()):
            row: Dict[str, Any] = {
                "contrast": contrast,
                "left_variant": left,
                "left_name": names[left],
                "right_variant": right,
                "right_name": names[right],
                "fold": fold,
                "n_paired_forward_evals": len(pairs),
            }
            for metric in METRICS:
                values = [
                    100.0 * (finite_float(a.get(metric)) - finite_float(b.get(metric)))
                    for a, b in pairs
                ]
                row[f"delta_{metric}_pp"] = mean_std(values)[0]
            fold_rows.append(row)

        for (horizon, fold), pairs in sorted(by_horizon_fold.items()):
            row = {
                "contrast": contrast,
                "left_variant": left,
                "left_name": names[left],
                "right_variant": right,
                "right_name": names[right],
                "temporal_horizon": horizon,
                "fold": fold,
                "n_paired_forward_evals": len(pairs),
            }
            for metric in METRICS:
                values = [
                    100.0 * (finite_float(a.get(metric)) - finite_float(b.get(metric)))
                    for a, b in pairs
                ]
                row[f"delta_{metric}_pp"] = mean_std(values)[0]
            horizon_fold_rows.append(row)

    overall: List[Dict[str, Any]] = []
    groups = group_rows(fold_rows, ("contrast", "left_variant", "right_variant"))
    for (contrast, left, right), rows in sorted(groups.items()):
        record: Dict[str, Any] = {
            "contrast": contrast,
            "left_variant": left,
            "left_name": names[left],
            "right_variant": right,
            "right_name": names[right],
            "n_folds": len(rows),
            "n_paired_forward_evals": sum(int(r["n_paired_forward_evals"]) for r in rows),
        }
        for metric in METRICS:
            column = f"delta_{metric}_pp"
            mean, std, n = mean_std(r.get(column) for r in rows)
            ci = t95_multiplier(n) * std / math.sqrt(n) if n >= 2 else float("nan")
            record[column] = mean
            record[f"std_{column}"] = std
            record[f"ci95_low_{column}"] = mean - ci
            record[f"ci95_high_{column}"] = mean + ci
        overall.append(record)

    horizon_summary: List[Dict[str, Any]] = []
    groups = group_rows(
        horizon_fold_rows,
        ("contrast", "left_variant", "right_variant", "temporal_horizon"),
    )
    for (contrast, left, right, horizon), rows in sorted(groups.items()):
        record = {
            "contrast": contrast,
            "left_variant": left,
            "left_name": names[left],
            "right_variant": right,
            "right_name": names[right],
            "temporal_horizon": int(horizon),
            "n_folds": len(rows),
            "n_paired_forward_evals": sum(int(r["n_paired_forward_evals"]) for r in rows),
        }
        for metric in METRICS:
            column = f"delta_{metric}_pp"
            mean, std, n = mean_std(r.get(column) for r in rows)
            ci = t95_multiplier(n) * std / math.sqrt(n) if n >= 2 else float("nan")
            record[column] = mean
            record[f"std_{column}"] = std
            record[f"ci95_low_{column}"] = mean - ci
            record[f"ci95_high_{column}"] = mean + ci
        horizon_summary.append(record)
    return fold_rows, overall, horizon_summary


def replay_manifest_paths(out_root: Path, variant: str) -> Dict[Tuple[str, int], Path]:
    result: Dict[Tuple[str, int], Path] = {}
    for path in sorted((out_root / variant).glob("*_to_*/fold_*/replay_memory.json")):
        transition = path.parent.parent.name
        fold = int(path.parent.name.split("_")[-1])
        result[(transition, fold)] = path
    return result


def _replay_path_set(path: Path) -> set[str]:
    if not path.is_file():
        return set()
    with path.open("r", encoding="utf-8") as handle:
        value = json.load(handle)
    return {str(item.get("path", "")) for item in value.get("items", []) if item.get("path")}


def make_replay_manifest_audit(
        out_root: Path,
        variants: Sequence[AblationVariant],
) -> List[Dict[str, Any]]:
    """Verify identical replay data across all replay-enabled variants."""
    replay_variants = [variant for variant in variants if variant.use_replay]
    if len(replay_variants) < 2:
        return []
    manifests = {
        variant.name: replay_manifest_paths(out_root, variant.name)
        for variant in replay_variants
    }
    keys = sorted(set.intersection(*[
        set(values) for values in manifests.values()
    ])) if manifests else []
    rows: List[Dict[str, Any]] = []
    reference = replay_variants[0].name
    for key in keys:
        ref_set = _replay_path_set(manifests[reference][key])
        for variant in replay_variants[1:]:
            candidate = _replay_path_set(manifests[variant.name][key])
            union = ref_set | candidate
            intersection = ref_set & candidate
            rows.append({
                "transition": key[0],
                "fold": key[1],
                "reference_variant": reference,
                "candidate_variant": variant.name,
                "reference_items": len(ref_set),
                "candidate_items": len(candidate),
                "intersection_items": len(intersection),
                "union_items": len(union),
                "jaccard": len(intersection) / len(union) if union else 1.0,
                "exact_match": int(ref_set == candidate),
            })
    return rows


def write_targeted_contrast_table(report_dir: Path, rows: Sequence[Mapping[str, Any]]) -> None:
    lines = [
        r"\begin{tabular}{lrrr}",
        r"\toprule",
        r"Contrast (left $-$ right) & $\Delta mAP@5$ (pp) & 95\% CI low & 95\% CI high \\",
        r"\midrule",
    ]
    for row in rows:
        label = str(row["contrast"]).replace("_", r"\_")
        mean = finite_float(row.get("delta_image_map5_pp"))
        low = finite_float(row.get("ci95_low_delta_image_map5_pp"))
        high = finite_float(row.get("ci95_high_delta_image_map5_pp"))
        lines.append(f"{label} & {mean:+.2f} & {low:+.2f} & {high:+.2f} " + r"\\")
    lines.extend((r"\bottomrule", r"\end{tabular}"))
    write_text(report_dir / "cst_sixway_targeted_contrasts.tex", "\n".join(lines) + "\n")


def build_reports(
        out_root: Path,
        variants: Sequence[AblationVariant],
        sessions: Sequence[str],
        save_pdf: bool,
) -> None:
    report_dir = out_root / "ablation_reports"
    report_dir.mkdir(parents=True, exist_ok=True)

    forward_rows = collect_forward_rows(out_root, variants, sessions)
    if not forward_rows:
        print("[REPORT] No completed forward evaluations were found.")
        return
    per_fold = make_per_fold_performance(forward_rows)
    summary = make_summary_by_variant(forward_rows, per_fold, variants)
    by_horizon = make_summary_by_horizon(forward_rows, variants)
    fold_effects, effects = make_paired_component_effects(forward_rows, variants)
    convergence = collect_convergence_rows(out_root, variants)
    convergence_summary = make_convergence_summary(convergence, variants)
    curves = collect_average_curve_rows(out_root, variants)
    targeted_by_fold, targeted, targeted_by_horizon = make_targeted_contrasts(
        forward_rows, variants
    )
    replay_audit = make_replay_manifest_audit(out_root, variants)

    write_csv_rows(report_dir / "cst_ablation_forward_evaluations.csv", forward_rows)
    write_csv_rows(report_dir / "cst_ablation_performance_by_fold.csv", per_fold)
    write_csv_rows(report_dir / "cst_ablation_summary_by_variant.csv", summary)
    write_csv_rows(
        report_dir / "cst_ablation_summary_by_variant_and_horizon.csv",
        by_horizon,
    )
    write_csv_rows(
        report_dir / "cst_ablation_component_effects_by_fold_vs_full.csv",
        fold_effects,
    )
    write_csv_rows(
        report_dir / "cst_ablation_component_effects_vs_full.csv", effects
    )
    write_csv_rows(
        report_dir / "cst_ablation_training_convergence_by_transition_fold.csv",
        convergence,
    )
    write_csv_rows(
        report_dir / "cst_ablation_training_efficiency_by_variant.csv",
        convergence_summary,
    )
    write_csv_rows(
        report_dir / "cst_ablation_average_training_curves.csv", curves
    )
    write_csv_rows(
        report_dir / "cst_sixway_targeted_contrasts_by_fold.csv", targeted_by_fold
    )
    write_csv_rows(
        report_dir / "cst_sixway_targeted_contrasts.csv", targeted
    )
    write_csv_rows(
        report_dir / "cst_sixway_targeted_contrasts_by_horizon.csv", targeted_by_horizon
    )
    write_csv_rows(
        report_dir / "cst_sixway_replay_manifest_audit.csv", replay_audit
    )
    write_targeted_contrast_table(report_dir, targeted)
    write_paper_table(report_dir, summary, effects)

    plot_paper_metrics(report_dir, summary, save_pdf)
    plot_horizon_summary(report_dir, by_horizon, variants, save_pdf)
    plot_component_effects(report_dir, effects, save_pdf)
    plot_transition_heatmap(report_dir, forward_rows, variants, save_pdf)
    plot_transition_curves(report_dir, curves, variants, save_pdf)
    plot_all_transition_small_multiples(report_dir, curves, variants, save_pdf)

    print("\nSummary by variant:")
    for row in summary:
        print(
            f"  {row['table_name']:<22} "
            f"Rank-1={100.0 * finite_float(row['mean_image_rank1']):6.2f}% | "
            f"mAP@5={100.0 * finite_float(row['mean_image_map5']):6.2f}% | "
            f"mAP@R={100.0 * finite_float(row['mean_image_mapr']):6.2f}%"
        )
    if targeted:
        print("\nTargeted paired contrasts (left - right, mAP@5 pp):")
        for row in targeted:
            mean = finite_float(row.get("delta_image_map5_pp"))
            low = finite_float(row.get("ci95_low_delta_image_map5_pp"))
            high = finite_float(row.get("ci95_high_delta_image_map5_pp"))
            print(
                f"  {row['contrast']:<48} {mean:+6.2f} "
                f"[95% CI {low:+.2f}, {high:+.2f}]"
            )
    if replay_audit:
        exact = sum(int(row["exact_match"]) for row in replay_audit)
        print(
            f"\nReplay audit: {exact}/{len(replay_audit)} pair checks are exact matches."
        )
    print(f"[REPORT] Results: {report_dir}")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Six-way five-fold identity-disjoint CST/fresh-initialization ablation "
            "with embedding-only distillation, same-session RankMe-aware validation, "
            "and blind full-gallery forward testing"
        )
    )
    parser.add_argument("--cts_script", type=Path, default=DEFAULT_CTS_SCRIPT)
    parser.add_argument("--data_root", type=Path, default=DEFAULT_DATA_ROOT)
    parser.add_argument("--out_root", type=Path, default=DEFAULT_OUTPUT_ROOT)
    parser.add_argument(
        "--baseline_output_root", type=Path,
        default=DEFAULT_BASELINE_OUTPUT_ROOT,
    )
    parser.add_argument(
        "--sessions", nargs="+", default=list(SESSION_DEFAULTS)
    )
    parser.add_argument(
        "--variants", nargs="*", default=None,
        choices=[variant.name for variant in DEFAULT_VARIANTS],
        help="Optional subset of the variants currently enabled in DEFAULT_VARIANTS.",
    )

    # Data and evaluation protocol: identical to the new CTS runner.
    parser.add_argument(
        "--train_splits", nargs="+", choices=["pool", "support"],
        default=["pool"],
    )
    parser.add_argument("--gallery_split", default="pool")
    parser.add_argument("--query_split", default="support")
    parser.add_argument("--gallery_images_per_identity", type=int, default=5)
    parser.add_argument(
        "--validation_gallery_scope",
        choices=["train_validation"],
        default="train_validation",
        help=(
            "Publication protocol: current-session pool images from training and "
            "validation identities form the validation gallery; support images "
            "from validation identities form the queries."
        ),
    )
    parser.add_argument(
        "--test_gallery_scope", choices=["fold", "full"], default="full"
    )
    parser.add_argument("--num_folds", type=int, default=5)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--expected_images_per_split", type=int, default=5)
    parser.add_argument("--expected_num_identities", type=int, default=311)
    parser.add_argument("--non_strict_dataset", action="store_true")
    parser.add_argument("--strict_image_count", action="store_true")

    # Exact current CTS optimization defaults.
    parser.add_argument("--epochs", type=int, default=400)
    parser.add_argument("--batch_size", type=int, default=128)
    parser.add_argument("--pk_P", type=int, default=32)
    parser.add_argument("--pk_K", type=int, default=2)
    parser.add_argument("--emb_dim", type=int, default=512)
    parser.add_argument("--img_size", type=int, default=128)
    parser.add_argument("--lr", type=float, default=3e-4)
    parser.add_argument("--lr_min", type=float, default=5e-6)
    parser.add_argument("--weight_decay", type=float, default=1e-4)
    parser.add_argument("--warmup_epochs", type=int, default=5)
    parser.add_argument("--accum_steps", type=int, default=1)
    parser.add_argument("--grad_clip", type=float, default=5.0)

    parser.add_argument("--proto_tri_w", type=float, default=1.0)
    parser.add_argument("--proto_tri_margin", type=float, default=1.0)
    parser.add_argument("--tri_w", type=float, default=0.0)
    parser.add_argument("--tri_margin", type=float, default=0.0)
    parser.add_argument("--ce_w", type=float, default=0.0)
    parser.add_argument("--proto_w", type=float, default=0.0)
    parser.add_argument("--label_smoothing", type=float, default=0.01)
    parser.add_argument("--soft_triplet_epochs", type=int, default=10)

    parser.add_argument("--replay_per_session", type=int, default=4)
    parser.add_argument(
        "--replay_selection_mode", choices=["fixed_sorted", "herding"],
        default="fixed_sorted",
        help=(
            "Use fixed_sorted for the final controlled ablation so every "
            "replay-enabled variant sees identical historical images."
        ),
    )
    parser.add_argument(
        "--distill_emb_alpha", type=float, default=0.1,
        help=(
            "Weight of cosine embedding distillation. No classifier-logit KL "
            "distillation is used in this publication run."
        ),
    )

    parser.add_argument("--early_stop_patience", type=int, default=50)
    parser.add_argument("--early_stop_min_delta", type=float, default=1e-4)
    parser.add_argument("--min_epochs", type=int, default=30)
    parser.add_argument("--selection_map_tolerance", type=float, default=1e-4)
    parser.add_argument("--geometry_min_delta", type=float, default=1e-5)
    parser.add_argument("--rankme_min_delta", type=float, default=1e-3)
    parser.add_argument("--alignment_weight", type=float, default=1.0)
    parser.add_argument("--uniformity_weight", type=float, default=1.0)
    parser.add_argument(
        "--test_every", type=int, default=0,
        help=(
            "Must remain 0 for the publication run so future test sessions are "
            "not evaluated before checkpoint selection."
        ),
    )
    parser.add_argument("--plot_every", type=int, default=5)
    parser.add_argument("--no_plot_pdf", action="store_true")
    parser.add_argument("--num_workers_train", type=int, default=32)
    parser.add_argument("--num_workers_eval", type=int, default=32)
    parser.add_argument("--style_dir", default=None)
    parser.add_argument("--top_k", type=int, default=5)
    parser.add_argument("--folds_to_run", nargs="*", type=int, default=[])
    parser.add_argument("--no_amp", action="store_true")
    parser.add_argument("--overwrite", action="store_true")
    parser.add_argument(
        "--plots_only", action="store_true",
        help="Rebuild all per-variant and ablation-level reports without training.",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    args.out_root = args.out_root.expanduser().resolve()
    args.data_root = args.data_root.expanduser().resolve()
    args.baseline_output_root = args.baseline_output_root.expanduser().resolve()
    variants = selected_variants(args.variants)
    if len(args.sessions) < 3:
        raise ValueError("At least three ordered sessions are required")
    if args.num_folds != 5:
        print(
            f"[WARNING] num_folds={args.num_folds}; the paper protocol uses five folds."
        )
    if args.validation_gallery_scope != "train_validation":
        raise ValueError(
            "Publication protocol requires validation_gallery_scope='train_validation'."
        )
    if args.test_every != 0:
        raise ValueError(
            "Publication protocol requires test_every=0 for blind future-session testing."
        )
    if any(abs(float(value)) > 0.0 for value in (args.ce_w, args.tri_w, args.proto_w)):
        raise ValueError(
            "Publication protocol uses prototypical triplet task loss only: "
            "ce_w=tri_w=proto_w=0."
        )
    selected_folds = args.folds_to_run or list(range(1, args.num_folds + 1))
    invalid = sorted(set(selected_folds) - set(range(1, args.num_folds + 1)))
    if invalid:
        raise ValueError(f"Invalid folds_to_run: {invalid}")

    cts = load_cts_module(args.cts_script)

    # Never silently resume the old logit-KL / validation-only experiment.
    existing_manifest_path = args.out_root / "cst_ablation_config.json"
    if existing_manifest_path.is_file() and not args.overwrite:
        with existing_manifest_path.open("r", encoding="utf-8") as handle:
            existing_manifest = json.load(handle)
        compatible = (
                existing_manifest.get("distillation_type") == "cosine_embedding_only"
                and existing_manifest.get("validation_gallery_scope") == "train_validation"
                and existing_manifest.get("future_test_during_training") is False
        )
        if not compatible:
            raise RuntimeError(
                "Refusing to reuse an output directory from an incompatible CST "
                "protocol. Use the new v2 output directory or pass --overwrite "
                "only if you intentionally want to replace its contents."
            )

    args.out_root.mkdir(parents=True, exist_ok=True)
    manifest = {
        "study": "CST component ablation",
        "cts_script": str(args.cts_script.expanduser().resolve()),
        "sessions": list(args.sessions),
        "num_folds": args.num_folds,
        "folds_to_run": list(selected_folds),
        "selection_metric": "image_mapr",
        "checkpoint_selection": (
            "image_mapr primary; lower alignment+uniformity within tolerance; "
            "higher RankMe when geometry is tied"
        ),
        "selection_map_tolerance": args.selection_map_tolerance,
        "geometry_min_delta": args.geometry_min_delta,
        "rankme_min_delta": args.rankme_min_delta,
        "encoder_variant": "s8_mixstyle_gem_bn",
        "validation_protocol": "same_session_identity_disjoint",
        "validation_gallery_scope": args.validation_gallery_scope,
        "test_gallery_scope": args.test_gallery_scope,
        "future_test_during_training": False,
        "distillation_type": "cosine_embedding_only",
        "distillation_embedding_weight": args.distill_emb_alpha,
        "sequential_initialization_for_all_variants": all(
            variant.use_initialization for variant in variants
        ),
        "replay_selection_mode": args.replay_selection_mode,
        "variants": [asdict(variant) for variant in variants],
        "total_fold_trainings": (
                len(variants) * (len(args.sessions) - 2) * len(selected_folds)
        ),
        "arguments": {
            key: str(value) if isinstance(value, Path) else value
            for key, value in vars(args).items()
        },
    }
    write_json(args.out_root / "cst_ablation_config.json", manifest)
    write_csv_rows(
        args.out_root / "ablation_reports" / "cst_ablation_variants.csv",
        [asdict(variant) for variant in variants],
    )

    print("\nSix-way CST / fresh-initialization ablation")
    print(f"Variants:       {[variant.name for variant in variants]}")
    print(f"Folds:          {selected_folds}")
    print(f"Transitions:    {len(args.sessions) - 2}")
    print(f"Fold trainings: {manifest['total_fold_trainings']}")
    print(
        "Selection:      same-session image mAP@R + "
        "alignment/uniformity + RankMe"
    )
    print("Val gallery:    train + validation identities (current-session pool)")
    print("Distillation:   cosine embedding only")
    print("Future testing: blind after checkpoint selection (test_every=0)")
    print(f"Output:         {args.out_root}")

    for index, variant in enumerate(variants, start=1):
        config = build_cts_config(cts, args, variant)
        print(
            f"\n[VARIANT {index}/{len(variants)}] {variant.table_name} | "
            f"init={'sequential' if variant.use_initialization else 'fresh'} "
            f"replay={'yes' if variant.use_replay else 'no'} "
            f"distillation={'yes' if variant.use_distillation else 'no'}"
        )
        if args.plots_only:
            cts.plot_average_transfer_curves(config, Path(config.output_root))
        else:
            cts.run(config)

    build_reports(
        args.out_root,
        variants,
        args.sessions,
        save_pdf=not args.no_plot_pdf,
    )
    print(f"[DONE] CST ablation: {args.out_root}")


if __name__ == "__main__":
    main()
