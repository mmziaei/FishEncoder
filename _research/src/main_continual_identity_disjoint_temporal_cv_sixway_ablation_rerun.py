#!/usr/bin/env python3
"""Five-fold identity-disjoint continual temporal fish re-identification.

This runner is the continual counterpart of
``main_identity_disjoint_temporal_cv.py``.  Keep both files in the project root.

For sessions S03 S04 S05 S06 S07, each outer fold uses exactly the same fixed
identity roles as the PST baseline (test=f, validation=f+1, train=the other
three). The fold-specific S03 checkpoint initializes a continual sequence:

    S03 -> adapt S04 -> validate S04/pool against S04/support -> test S05..S07
    S04 -> adapt S05 -> validate S05/pool against S05/support -> test S06..S07
    S05 -> adapt S06 -> validate S06/pool against S06/support -> test S07

Thus validation is causal and same-session, exactly as in PST. There is no
S06->S07 adaptation in the forward-transfer study because no later session
remains for testing after adapting on S07.

Training identities alone are used for gradients and replay. When enabled,
representation distillation uses a frozen previous model and the L2-normalized
retrieval embeddings; no classifier-logit KL term is used. Validation identities
select the checkpoint with the PST rule: image-level
mAP@R is primary; alignment plus uniformity breaks primary ties; RankMe breaks
remaining geometry ties. Test identities never affect checkpoint selection.
The current-session validation gallery contains training and validation
identities, matching the PST checkpoint-selection difficulty while keeping test
identities completely excluded. Final test queries are ranked against the full
current-session gallery, matching the 311-way PST test strategy. Future test
sessions are evaluated only after checkpoint selection.

By default, checkpoint inheritance is unchanged. Set
``use_sequential_initialization=False`` (or ``--no_sequential_initialization``)
to build a fresh encoder independently for every adaptation transition while
keeping replay memory cumulative. This supports a replay-matched independent
control without changing the standard CST path.

Outputs include configuration and identity manifests, checkpoints, replay
state, per-epoch histories, optional diagnostic test histories, detailed
validation/test rankings, fold and pooled summaries, coverage audits, and
fold-mean +/- one-standard-deviation loss/mAP@R curves for every transfer.
"""

from __future__ import annotations

EMBEDDING_DISTILL_API_VERSION = "2026-08-24-v2"

import argparse
import copy
import json
import math
import os
import sys
import time
from collections import Counter, defaultdict
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Dict, List, Mapping, Optional, Sequence, Tuple

THIS_FILE = Path(__file__).resolve()
PROJECT_ROOT = THIS_FILE.parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
import numpy as np
import torch
import torch.nn.functional as F
import torch.nn.utils as nn_utils
import torch.optim as optim
from timm.scheduler import CosineLRScheduler
from torch.utils.data import DataLoader
from tqdm import tqdm

import main_baseline_identity_disjoint_temporal_cv_V6_full_gallery_test_valid_all as baseline
from src.model import FishEncoder

# Okabe-Ito-derived, colour-blind-safe transfer palette.  Loss and validation
# mAP@R use the same hue for a transfer; line style identifies the metric.
TRANSFER_COLORS = (
    "#0072B2",  # blue
    "#D55E00",  # vermillion
    "#009E73",  # bluish green
    "#CC79A7",  # reddish purple
    "#E69F00",  # orange
    "#56B4E9",  # sky blue
    "#F0E442",  # yellow
)
GRID_COLOR = "#D7D7D7"
API_VERSION = "cst_sixway_embedding_distill_v2"
REVIEWER_PLATEAU_EPOCHS = ()  # enabled by reviewer runner for predeclared diagnostic runs only


@dataclass
class Config:
    # Project defaults allow direct execution with no CLI arguments. Override
    # any of these from the command line when running on another machine.
    data_root: str = str(PROJECT_ROOT / "data")
    output_root: str = str(
        PROJECT_ROOT / "outputs" / "continual_identity_disjoint_temporal_cv"
    )
    baseline_output_root: str = str(
        PROJECT_ROOT
        / "outputs"
        / "encoder_ablation_causal_saturation_aware_v2"
        / "train_S03_val_S03"
        / "s8_mixstyle_gem_bn"
    )
    sessions: Tuple[str, ...] = ("S03", "S04", "S05", "S06", "S07")

    # Preserve the original continual method: adapt on the new session's pool.
    train_splits: Tuple[str, ...] = ("pool",)
    gallery_split: str = "pool"
    query_split: str = "support"
    gallery_images_per_identity: int = 5
    validation_gallery_scope: str = "train_validation"  # fixed publication protocol
    test_gallery_scope: str = "full"  # fold | full

    num_folds: int = 5
    seed: int = 42
    expected_images_per_split: int = 5
    expected_num_identities: int = 311
    strict_dataset: bool = True
    strict_image_count: bool = False

    epochs: int = 400
    batch_size: int = 128
    pk_P: int = 32
    pk_K: int = 2
    emb_dim: int = 512
    img_size: int = 128

    # Fixed paper encoder: ConvNeXt-S8 + MixStyle + GeM + BNNeck.
    encoder_variant: str = "s8_mixstyle_gem_bn"
    feature_level: str = "s8"
    use_highres_fusion: bool = False
    use_mixstyle_high: bool = False
    use_mixstyle_s8: bool = True
    use_gem: bool = True
    use_bnneck: bool = True
    use_global_context: bool = False
    lr: float = 3e-4
    lr_min: float = 5e-6
    weight_decay: float = 1e-4
    warmup_epochs: int = 5
    accum_steps: int = 1
    grad_clip: float = 5.0

    proto_tri_w: float = 1.0
    proto_tri_margin: float = 1.0
    tri_w: float = 0.0
    tri_margin: float = 0.0
    ce_w: float = 0.0
    proto_w: float = 0.0
    label_smoothing: float = 0.01
    soft_triplet_epochs: int = 10

    # Continual-only controls. Distillation is applied directly to the
    # L2-normalized retrieval embeddings; there is no classifier-logit KL term.
    distill_emb_alpha: float = 0.1
    replay_per_session: int = 4

    # Replay selection for controlled ablations. ``fixed_sorted`` uses the same
    # deterministic pool images for every replay-enabled variant, eliminating
    # replay-sample differences as a confound. ``herding`` preserves the older
    # model-dependent exemplar selection rule.
    replay_selection_mode: str = "fixed_sorted"  # fixed_sorted | herding

    # When True (default), preserve CST checkpoint inheritance. When False,
    # each adaptation transition starts from a newly constructed encoder while
    # replay memory remains cumulative across sessions. Distillation, when
    # enabled, still uses the previous selected checkpoint as a teacher; thus
    # student initialization and teacher knowledge transfer are controlled
    # independently.
    use_sequential_initialization: bool = True

    early_stop_patience: int = 50
    early_stop_min_delta: float = 1e-4
    min_epochs: int = 30
    selection_metric: str = "image_mapr"
    selection_map_tolerance: float = 1e-4
    geometry_min_delta: float = 1e-5
    rankme_min_delta: float = 1e-3
    alignment_weight: float = 1.0
    uniformity_weight: float = 1.0
    # Strict publication protocol: future sessions are evaluated only after the
    # best checkpoint has been fixed using same-session validation.
    test_every: int = 0
    plot_every: int = 5
    save_plot_pdf: bool = True
    plots_only: bool = False

    num_workers_train: int = 32
    num_workers_eval: int = 32
    amp: bool = True
    style_dir: Optional[str] = None
    top_k: int = 5
    folds_to_run: Tuple[int, ...] = ()
    overwrite: bool = False


@dataclass(frozen=True)
class ReplayItem:
    path: str
    identity: str
    session: str


def transfer_specs(sessions: Sequence[str]) -> List[Tuple[str, str, str, Tuple[str, ...]]]:
    """Return (previous, adaptation, validation, test_sessions) tuples."""
    if len(sessions) < 3:
        raise ValueError("At least three ordered sessions are required")
    return [
        (sessions[i], sessions[i + 1], sessions[i + 1], tuple(sessions[i + 2:]))
        for i in range(len(sessions) - 2)
    ]


def transfer_name(previous: str, adaptation: str) -> str:
    return f"{previous}_to_{adaptation}"


def baseline_checkpoint(config: Config, fold_number: int) -> Path:
    return Path(config.baseline_output_root) / f"fold_{fold_number:02d}" / "best_checkpoint.pt"


def build_selected_encoder(
        config: Config,
        num_classes: int,
        device: torch.device,
) -> torch.nn.Module:
    """Build ConvNeXt-S8 + MixStyle + GeM + BNNeck."""
    model = FishEncoder(
        num_classes=num_classes,
        out_dim=config.emb_dim,
        feature_level="s8",
        use_highres_fusion=False,
        use_mixstyle_high=False,
        use_mixstyle_s8=True,
        use_gem=True,
        use_bnneck=True,
        use_slow_stem=False,
    ).to(device)
    # The classifier module is retained only so existing PST checkpoints load
    # strictly. It is not part of the publication training or retrieval path.
    classifier = getattr(model, "classifier", None)
    if classifier is not None:
        classifier.requires_grad_(False)
    return model


def validation_representation_metrics(
        embeddings: torch.Tensor,
        identities: Sequence[str],
        config: Config,
) -> Dict[str, float]:
    """Compute the PST alignment, uniformity and RankMe tie-break metrics."""
    features = F.normalize(torch.as_tensor(embeddings).detach().float().cpu(), dim=1)
    if features.ndim != 2 or features.shape[0] == 0:
        return {
            "alignment": float("nan"),
            "uniformity": float("nan"),
            "alignment_uniformity_score": float("nan"),
            "rankme": float("nan"),
            "rankme_ratio": float("nan"),
        }

    by_identity: Dict[str, List[int]] = defaultdict(list)
    for index, identity in enumerate(identities):
        by_identity[str(identity)].append(index)
    positive_squared_distances: List[torch.Tensor] = []
    for indices in by_identity.values():
        if len(indices) >= 2:
            positive_squared_distances.append(
                torch.pdist(features[indices], p=2).pow(2)
            )
    alignment = (
        float(torch.cat(positive_squared_distances).mean().item())
        if positive_squared_distances else float("nan")
    )
    pairwise_squared = torch.pdist(features, p=2).pow(2)
    uniformity = (
        float(torch.log(torch.exp(-2.0 * pairwise_squared).mean()).item())
        if pairwise_squared.numel() else float("nan")
    )
    geometry = (
            config.alignment_weight * alignment
            + config.uniformity_weight * uniformity
    )

    singular_values = torch.linalg.svdvals(features)
    probabilities = singular_values.clamp_min(1e-12)
    probabilities = probabilities / probabilities.sum().clamp_min(1e-12)
    rankme = float(torch.exp(-(probabilities * probabilities.log()).sum()).item())
    maximum_rank = max(1, min(features.shape))
    return {
        "alignment": alignment,
        "uniformity": uniformity,
        "alignment_uniformity_score": float(geometry),
        "rankme": rankme,
        "rankme_ratio": rankme / maximum_rank,
    }


def checkpoint_selection_reason(
        primary: float,
        geometry: float,
        rankme: float,
        best_primary_observed: float,
        best_geometry: float,
        best_rankme: float,
        has_checkpoint: bool,
        config: Config,
) -> str:
    """Apply the same saturation-aware PST checkpoint ordering."""
    if not math.isfinite(primary):
        return "non_finite_primary"
    if not has_checkpoint:
        return "first_eligible_checkpoint"
    if primary > best_primary_observed + config.selection_map_tolerance:
        return "higher_primary_metric"
    if primary < best_primary_observed - config.selection_map_tolerance:
        return "below_primary_tolerance"
    if math.isfinite(geometry) and (
            not math.isfinite(best_geometry)
            or geometry < best_geometry - config.geometry_min_delta
    ):
        return "primary_tie_lower_alignment_uniformity"
    if (
            math.isfinite(geometry)
            and math.isfinite(best_geometry)
            and abs(geometry - best_geometry) <= config.geometry_min_delta
            and math.isfinite(rankme)
            and (not math.isfinite(best_rankme)
                 or rankme > best_rankme + config.rankme_min_delta)
    ):
        return "primary_geometry_tie_higher_rankme"
    return "not_selected"


def save_config(path: Path, value) -> None:
    baseline.write_json(path, value)


def validate_dataset(config: Config) -> Tuple[List[str], List[Dict]]:
    """Audit every session/split used by the continual protocol."""
    root = Path(config.data_root)
    required = set()
    for session in config.sessions[1:-1]:
        for split in config.train_splits:
            required.add((session, split))
        required.add((session, config.gallery_split))
    for split in config.train_splits:
        required.add((config.sessions[0], split))
    required.add((config.sessions[0], config.gallery_split))
    # S04--S06 support is used for same-session validation; S05--S07 support
    # is also used for forward testing. The union is sessions[1:].
    for session in config.sessions[1:]:
        required.add((session, config.query_split))

    reference: Optional[set] = None
    reference_name = ""
    rows: List[Dict] = []
    structural: List[str] = []
    count_warnings: List[str] = []
    for session, split in sorted(required):
        ids = baseline.identities_in_split(root, session, split)
        current = set(ids)
        if reference is None:
            reference, reference_name = current, f"{session}/{split}"
        elif current != reference:
            structural.append(
                f"Identity mismatch in {session}/{split} relative to {reference_name}: "
                f"missing={sorted(reference - current)[:20]}, extra={sorted(current - reference)[:20]}"
            )
        for identity in ids:
            n = len(baseline.image_files(root / session / split / identity))
            rows.append({
                "session": session, "split": split, "identity": identity,
                "num_images": n, "expected_images": config.expected_images_per_split,
                "count_matches_expected": int(
                    config.expected_images_per_split <= 0 or n == config.expected_images_per_split
                ),
            })
            if n == 0:
                structural.append(f"No images in {session}/{split}/{identity}")
            elif config.expected_images_per_split > 0 and n != config.expected_images_per_split:
                count_warnings.append(
                    f"Expected {config.expected_images_per_split}, found {n} in "
                    f"{session}/{split}/{identity}"
                )
    if reference is None:
        raise RuntimeError("No identities found")
    if len(reference) != config.expected_num_identities:
        structural.append(
            f"Expected {config.expected_num_identities} common identities, found {len(reference)}"
        )
    if structural:
        message = "\n".join(structural[:100])
        if config.strict_dataset:
            raise ValueError("Dataset validation failed:\n" + message)
        print("[DATA WARNING]\n" + message)
    if count_warnings:
        message = "\n".join(count_warnings[:100])
        if config.strict_image_count:
            raise ValueError("Image-count validation failed:\n" + message)
        print("[IMAGE COUNT WARNING]\n" + message)
    return sorted(reference), rows


def replay_to_records(items: Sequence[ReplayItem]) -> List[baseline.ImageRecord]:
    return [
        baseline.ImageRecord(x.path, x.identity, x.session, "replay") for x in items
    ]


def make_train_loader(
        config: Config,
        adaptation_session: str,
        train_ids: Sequence[str],
        replay_items: Sequence[ReplayItem],
) -> Tuple[DataLoader, Dict[str, int]]:
    mapping = {identity: i for i, identity in enumerate(sorted(train_ids))}
    current = baseline.collect_records(
        Path(config.data_root), [adaptation_session], config.train_splits, train_ids
    )
    allowed = set(train_ids)
    replay = [x for x in replay_items if x.identity in allowed and Path(x.path).is_file()]
    records = current + replay_to_records(replay)
    # A path can appear in current data and a resumed memory manifest; never train twice on it.
    records = list({record.path: record for record in records}.values())
    dataset = baseline.FishDataset(
        records, mapping,
        baseline.build_train_transform(config.img_size, style_dir=config.style_dir),
        return_metadata=False,
    )
    smallest = min(Counter(dataset.targets).values())
    if config.pk_K > smallest:
        raise ValueError(f"pk_K={config.pk_K} exceeds the smallest class count {smallest}")
    sampler = baseline.PKBatchSampler(dataset.targets, P=config.pk_P, K=config.pk_K)
    return DataLoader(
        dataset,
        batch_sampler=sampler,
        num_workers=config.num_workers_train,
        pin_memory=torch.cuda.is_available(),
        persistent_workers=config.num_workers_train > 0,
    ), mapping


def build_continual_optimizer(model: torch.nn.Module, config: Config):
    """Optimizer grouping copied from the supplied continual implementation."""

    def is_norm(name: str) -> bool:
        lower = name.lower()
        return any(token in lower for token in ("norm", "bn", "ln", "gn"))

    dcn_head_parameters: List[torch.nn.Parameter] = []

    def add_dcn_heads(module) -> None:
        if module is None:
            return
        for attribute in ("offset", "mask"):
            head = getattr(module, attribute, None)
            if head is not None:
                dcn_head_parameters.extend(list(head.parameters()))

    add_dcn_heads(getattr(model, "deform_refine_s8", None))
    fuse_block = getattr(model, "fuse_block", None)
    if fuse_block is not None:
        add_dcn_heads(getattr(fuse_block, "deform_refine_high", None))

    dcn_ids = {id(parameter) for parameter in dcn_head_parameters}
    decay, no_decay = [], []
    for name, parameter in model.named_parameters():
        if not parameter.requires_grad or id(parameter) in dcn_ids:
            continue
        if (
                parameter.ndim == 1
                or name.endswith(".bias")
                or name.endswith("classifier.weight")
                or is_norm(name)
        ):
            no_decay.append(parameter)
        else:
            decay.append(parameter)

    groups = [
        {"params": decay, "weight_decay": config.weight_decay, "lr": config.lr},
        {"params": no_decay, "weight_decay": 0.0, "lr": config.lr},
    ]
    if dcn_head_parameters:
        groups.append({
            "params": dcn_head_parameters,
            "weight_decay": config.weight_decay,
            "lr": 0.5 * config.lr,
        })
    return optim.AdamW(groups, betas=(0.9, 0.999), eps=1e-8)


class Distiller:
    """Frozen-teacher cosine distillation on the retrieval embedding only."""

    def __init__(self, teacher: torch.nn.Module, embedding_weight: float):
        self.teacher = copy.deepcopy(teacher).eval().requires_grad_(False)
        self.embedding_weight = float(embedding_weight)

    def loss(
            self,
            student_embeddings: torch.Tensor,
            images: torch.Tensor,
    ) -> torch.Tensor:
        with torch.no_grad():
            teacher_embeddings = self.teacher.forward_embed_bn(images)
            teacher_embeddings = F.normalize(teacher_embeddings, dim=1)
        student_embeddings = F.normalize(student_embeddings, dim=1)
        embedding_loss = 1.0 - F.cosine_similarity(
            student_embeddings, teacher_embeddings, dim=1
        ).mean()
        return self.embedding_weight * embedding_loss


@torch.no_grad()
def select_exemplars(
        config: Config,
        model: torch.nn.Module,
        session: str,
        train_ids: Sequence[str],
        device: torch.device,
) -> List[ReplayItem]:
    """Select replay exemplars using the configured controlled rule."""
    if config.replay_per_session <= 0:
        return []
    if config.replay_selection_mode == "fixed_sorted":
        records = baseline.collect_records(
            Path(config.data_root), [session], [config.gallery_split], train_ids
        )
        by_identity: Dict[str, List[baseline.ImageRecord]] = defaultdict(list)
        for record in records:
            by_identity[record.identity].append(record)
        return [
            ReplayItem(record.path, identity, session)
            for identity in sorted(by_identity)
            for record in sorted(by_identity[identity], key=lambda value: value.path)[
                : config.replay_per_session
            ]
        ]
    if config.replay_selection_mode != "herding":
        raise ValueError(
            "replay_selection_mode must be 'fixed_sorted' or 'herding', got "
            f"{config.replay_selection_mode!r}"
        )

    # Legacy/model-dependent rule: herd closest-to-class-mean exemplars.
    loader = baseline.make_eval_loader(
        config, session, config.gallery_split, train_ids,
        max_images_per_identity=None,
    )
    embeddings = baseline.collect_embeddings(model, loader, device, config)
    by_identity: Dict[str, List[int]] = defaultdict(list)
    for index, identity in enumerate(embeddings.identities):
        by_identity[identity].append(index)
    selected: List[ReplayItem] = []
    for identity in sorted(by_identity):
        indices = by_identity[identity]
        features = F.normalize(embeddings.embeddings[indices], dim=1)
        mean = F.normalize(features.mean(dim=0), dim=0)
        order = (features @ mean).argsort(descending=True).tolist()
        for local_index in order[: config.replay_per_session]:
            selected.append(ReplayItem(
                embeddings.paths[indices[local_index]], identity, session
            ))
    return selected


def merge_replay(old: Sequence[ReplayItem], new: Sequence[ReplayItem]) -> List[ReplayItem]:
    return list({item.path: item for item in [*old, *new]}.values())


def seed_replay_from_source(
        config: Config,
        session: str,
        train_ids: Sequence[str],
) -> List[ReplayItem]:
    """Seed source replay deterministically from sorted pool paths."""
    records = baseline.collect_records(
        Path(config.data_root), [session], [config.gallery_split], train_ids
    )
    by_identity: Dict[str, List[baseline.ImageRecord]] = defaultdict(list)
    for record in records:
        by_identity[record.identity].append(record)
    return [
        ReplayItem(record.path, identity, session)
        for identity in sorted(by_identity)
        for record in sorted(by_identity[identity], key=lambda value: value.path)[
            : config.replay_per_session
        ]
    ]


def save_replay(path: Path, items: Sequence[ReplayItem]) -> None:
    counts = Counter(item.session for item in items)
    save_config(path, {
        "type": "cumulative_by_session_train_identities_only",
        "selection_mode": "fixed_sorted_or_configured",
        "session_counts": dict(sorted(counts.items())),
        "num_items": len(items),
        "items": [asdict(item) for item in items],
    })


def load_replay(path: Path) -> List[ReplayItem]:
    if not path.exists():
        return []
    with path.open("r", encoding="utf-8") as handle:
        value = json.load(handle)
    return [ReplayItem(**item) for item in value.get("items", [])]


def load_model_checkpoint(
        path: Path,
        config: Config,
        train_mapping: Dict[str, int],
        device: torch.device,
) -> Tuple[torch.nn.Module, Dict]:
    if not path.is_file():
        raise FileNotFoundError(f"Checkpoint not found: {path}")
    checkpoint = torch.load(path, map_location=device)
    state = checkpoint.get("model", checkpoint.get("state_dict", checkpoint))
    saved_mapping = checkpoint.get("train_identity_to_label")
    if saved_mapping is not None and saved_mapping != train_mapping:
        raise ValueError(
            f"Training identity mapping mismatch in {path}; the baseline and continual "
            "fold manifests must use the same seed and num_folds"
        )
    model = build_selected_encoder(config, len(train_mapping), device)
    result = model.load_state_dict(state, strict=True)
    if result.missing_keys or result.unexpected_keys:
        raise RuntimeError(
            f"Checkpoint mismatch: missing={result.missing_keys}, unexpected={result.unexpected_keys}"
        )
    return model, checkpoint if isinstance(checkpoint, dict) else {}


def checkpoint_payload(
        config: Config,
        model: torch.nn.Module,
        fold_number: int,
        epoch: int,
        score: float,
        metrics: baseline.ReIDMetrics,
        mapping: Dict[str, int],
        train_ids: Sequence[str],
        val_ids: Sequence[str],
        test_ids: Sequence[str],
        previous_session: str,
        adaptation_session: str,
        validation_session: str,
        selection_reason: str = "",
        representation_metrics: Optional[Mapping[str, float]] = None,
) -> Dict:
    representation_metrics = dict(representation_metrics or {})
    return {
        "model": model.state_dict(), "epoch": epoch,
        "selection_metric": config.selection_metric, "selection_score": score,
        "selection_reason": selection_reason,
        "selection_map_tolerance": config.selection_map_tolerance,
        "geometry_min_delta": config.geometry_min_delta,
        "rankme_min_delta": config.rankme_min_delta,
        "validation_representation_metrics": representation_metrics,
        "validation_metrics": asdict(metrics), "fold": fold_number,
        "train_identity_to_label": mapping, "train_identities": list(train_ids),
        "validation_identities": list(val_ids), "test_identities": list(test_ids),
        "previous_session": previous_session, "adaptation_session": adaptation_session,
        "validation_session": validation_session, "config": asdict(config),
    }


HISTORY_FIELDS = [
    "transition", "fold", "epoch", "loss", "task_loss", "proto_triplet_loss",
    "triplet_loss", "ce_loss", "prototype_loss", "distillation_loss",
    "offset_regularization",
    "train_ce_top1", "positive_distance", "negative_distance", "distance_gap",
    "triplet_violation_fraction", "learning_rate", "gradient_norm",
    "epoch_time_sec", "images_per_sec", "peak_memory_mb",
    "val_image_mapr", "val_image_map5", "val_image_rank1", "val_image_hit5",
    "val_image_recall5", "val_image_mrr5", "val_proto_rank1", "val_proto_hit5",
    "val_proto_mrr5", "val_vote_rank1", "val_mean_score_rank1",
    "val_alignment", "val_uniformity", "val_alignment_uniformity_score",
    "val_rankme", "val_rankme_ratio", "best_primary_observed",
    "selection_score", "selection_reason", "is_best",
    "epochs_without_improvement",
]

PERIODIC_TEST_FIELDS = [
    "transition", "fold", "epoch", "source_session", "query_session",
    "image_mapr", "image_map5", "image_rank1", "image_hit5", "image_recall5",
    "image_mrr5", "proto_rank1", "proto_hit5", "proto_mrr5", "vote_rank1",
    "mean_score_rank1", "num_queries", "num_identities",
    "used_for_model_selection",
]


def run_transition_fold(
        config: Config,
        fold_number: int,
        train_ids: Sequence[str],
        val_ids: Sequence[str],
        test_ids: Sequence[str],
        all_ids: Sequence[str],
        previous_session: str,
        adaptation_session: str,
        validation_session: str,
        test_sessions: Sequence[str],
        initial_checkpoint: Optional[Path],
        teacher_checkpoint: Optional[Path],
        replay_items: Sequence[ReplayItem],
        fold_dir: Path,
        device: torch.device,
) -> Tuple[Path, List[ReplayItem], Dict]:
    name = transfer_name(previous_session, adaptation_session)
    baseline.set_seed(config.seed + fold_number)
    fold_dir.mkdir(parents=True, exist_ok=True)
    history_path = fold_dir / "training_history.csv"
    periodic_path = fold_dir / "periodic_test_history.csv"
    best_path = fold_dir / "best_checkpoint.pt"
    final_path = fold_dir / "final_checkpoint.pt"
    if config.overwrite:
        for path in (history_path, periodic_path, best_path, final_path):
            if path.exists():
                path.unlink()

    train_loader, mapping = make_train_loader(
        config, adaptation_session, train_ids, replay_items
    )
    if config.use_sequential_initialization:
        if initial_checkpoint is None:
            raise RuntimeError(
                "Sequential initialization is enabled but no initial checkpoint "
                f"was provided for {name} fold {fold_number}."
            )
        model, _ = load_model_checkpoint(
            initial_checkpoint, config, mapping, device
        )
        initialization_label = str(initial_checkpoint)
    else:
        # Fresh-control path: build a new model for THIS transition and do not
        # inherit either the fold-specific baseline checkpoint or the previous
        # transition's selected checkpoint. Replay is handled independently and
        # remains cumulative.
        model = build_selected_encoder(config, len(mapping), device)
        initial_checkpoint = None
        initialization_label = "fresh"

    distillation_enabled = abs(float(config.distill_emb_alpha)) > 0.0
    teacher_checkpoint_label = "none"
    if distillation_enabled:
        if config.use_sequential_initialization:
            # Standard CST: before adaptation the student is exactly the previous
            # checkpoint, so a frozen copy of that pre-update model provides the
            # teacher retrieval embedding.
            teacher_source = model
            teacher_checkpoint_label = initialization_label
        else:
            # Fresh-student distillation: the student remains freshly built, while
            # representation transfer comes from the previous selected model.
            # For the first transition this is the fold-specific PST baseline;
            # later transitions use the previous fresh-student best checkpoint.
            if teacher_checkpoint is None:
                raise RuntimeError(
                    "Distillation is enabled with fresh student initialization, "
                    f"but no teacher checkpoint was provided for {name} fold {fold_number}."
                )
            teacher_source, _ = load_model_checkpoint(
                teacher_checkpoint, config, mapping, device
            )
            teacher_checkpoint_label = str(teacher_checkpoint)
        distiller = Distiller(teacher_source, config.distill_emb_alpha)
        # Distiller owns a frozen deep copy; release any separately loaded source.
        if not config.use_sequential_initialization:
            del teacher_source
    else:
        distiller = None

    if config.validation_gallery_scope == "train_validation":
        val_gallery_ids = sorted(set(train_ids) | set(val_ids))
    elif config.validation_gallery_scope == "validation":
        val_gallery_ids = list(val_ids)
    elif config.validation_gallery_scope == "full":
        val_gallery_ids = list(all_ids)
    else:
        raise ValueError(
            f"Unknown validation_gallery_scope={config.validation_gallery_scope!r}"
        )
    val_gallery_loader = baseline.make_eval_loader(
        config, adaptation_session, config.gallery_split, val_gallery_ids,
        max_images_per_identity=config.gallery_images_per_identity,
    )
    val_query_loader = baseline.make_eval_loader(
        config, validation_session, config.query_split, val_ids
    )
    periodic_gallery_ids = all_ids if config.test_gallery_scope == "full" else test_ids
    periodic_gallery_loader = baseline.make_eval_loader(
        config, adaptation_session, config.gallery_split, periodic_gallery_ids,
        max_images_per_identity=config.gallery_images_per_identity,
    ) if config.test_every > 0 else None
    periodic_query_loaders = {
        session: baseline.make_eval_loader(config, session, config.query_split, test_ids)
        for session in test_sessions
    } if config.test_every > 0 else {}

    optimizer = build_continual_optimizer(model, config)
    iterations = len(train_loader)
    scheduler = CosineLRScheduler(
        optimizer, t_initial=max(1, config.epochs * iterations), lr_min=config.lr_min,
        warmup_t=max(0, config.warmup_epochs * iterations),
        warmup_lr_init=config.lr * 0.1, cycle_limit=1, t_in_epochs=False,
    )
    scaler = torch.amp.GradScaler(
        device=device.type, enabled=baseline.amp_enabled(config, device)
    )
    best_score, best_epoch, best_metrics = -float("inf"), 0, None
    best_primary_observed = -float("inf")
    best_geometry = float("inf")
    best_rankme = -float("inf")
    best_representation_metrics: Dict[str, float] = {}
    best_selection_reason = ""
    epochs_without_improvement = 0
    global_iteration = 0
    epoch_times: List[float] = []
    throughputs: List[float] = []

    print(
        f"\n[{name}][FOLD {fold_number}] train={len(train_ids)}, val={len(val_ids)}, "
        f"test={len(test_ids)} | adapt={adaptation_session}/{'+'.join(config.train_splits)} | "
        f"validation={adaptation_session}/{config.gallery_split}->"
        f"{validation_session}/{config.query_split} | init={initialization_label} | "
        f"teacher={teacher_checkpoint_label}"
    )

    for epoch in range(1, config.epochs + 1):
        epoch_index = epoch - 1
        if epoch_index == 0 and hasattr(model, "backbone"):
            for parameter in model.backbone.parameters():
                parameter.requires_grad_(False)
        if epoch_index == 3 and hasattr(model, "backbone"):
            for parameter in model.backbone.parameters():
                parameter.requires_grad_(True)

        model.train()
        baseline.warmup_gem_p(model, epoch_index, warmup=50, p_min=1.0, p_max=4.0)
        if device.type == "cuda":
            torch.cuda.synchronize(device)
            torch.cuda.reset_peak_memory_stats(device)
        start = time.perf_counter()
        meters = {key: baseline.AvgMeter() for key in (
            "loss", "task", "proto", "trip", "ce", "prototype", "distill",
            "offset", "acc",
            "positive", "negative", "violation", "lr", "grad"
        )}
        images_seen = 0
        optimizer.zero_grad(set_to_none=True)
        progress = tqdm(
            enumerate(train_loader), total=len(train_loader),
            desc=f"{name} fold {fold_number} epoch {epoch}/{config.epochs}",
            leave=False, file=sys.stdout, dynamic_ncols=True,
        )
        for step, (images, labels) in progress:
            images = images.to(device, non_blocking=True)
            labels = labels.to(device, non_blocking=True)
            batch_n = images.shape[0]
            images_seen += batch_n
            with torch.amp.autocast(
                    device_type=device.type, enabled=baseline.amp_enabled(config, device)
            ):
                embeddings = model.forward_embed_bn(images)
                embeddings = F.normalize(embeddings, dim=1)
                proto_loss = baseline.prototypical_triplet_loss(
                    embeddings, labels, margin=config.proto_tri_margin
                )
                # Legacy history fields are retained as zeros so the existing
                # plotting/report code remains backward compatible.
                trip_loss = embeddings.new_zeros(())
                ce_loss = embeddings.new_zeros(())
                prototype_classification_loss = embeddings.new_zeros(())
                task_loss = config.proto_tri_w * proto_loss
                distill_loss = (
                    distiller.loss(embeddings, images)
                    if distillation_enabled and distiller is not None
                    else embeddings.new_zeros(())
                )
                offset_regularization = embeddings.new_zeros(())
                low_refine = getattr(model, "deform_refine_s8", None)
                if low_refine is not None and getattr(low_refine, "last_offset", None) is not None:
                    offset_regularization = offset_regularization + low_refine.last_offset.abs().mean()
                fuse_block = getattr(model, "fuse_block", None)
                high_refine = (
                    getattr(fuse_block, "deform_refine_high", None)
                    if fuse_block is not None else None
                )
                if high_refine is not None and getattr(high_refine, "last_offset", None) is not None:
                    offset_regularization = (
                            offset_regularization + 0.5 * high_refine.last_offset.abs().mean()
                    )
                total_loss = task_loss + distill_loss + 1e-4 * offset_regularization
                scaled_loss = total_loss / config.accum_steps
            if not torch.isfinite(scaled_loss):
                print(f"[WARNING] Non-finite loss at {name}/fold {fold_number}/epoch {epoch}")
                optimizer.zero_grad(set_to_none=True)
                continue
            scaler.scale(scaled_loss).backward()
            if (step + 1) % config.accum_steps == 0 or step + 1 == len(train_loader):
                scaler.unscale_(optimizer)
                max_norm = min(3.0, config.grad_clip) if epoch_index < 5 else config.grad_clip
                grad = nn_utils.clip_grad_norm_(model.parameters(), max_norm)
                scaler.step(optimizer)
                scaler.update()
                optimizer.zero_grad(set_to_none=True)
                meters["grad"].update(float(grad))
            for key, value in (
                    ("loss", total_loss), ("task", task_loss), ("proto", proto_loss),
                    ("trip", trip_loss), ("ce", ce_loss),
                    ("prototype", prototype_classification_loss),
                    ("distill", distill_loss), ("offset", offset_regularization),
            ):
                meters[key].update(float(value.item()), batch_n)
            # No closed-set classifier is used in the publication objective.
            meters["acc"].update(0.0, batch_n)
            positive, negative, violation = baseline.triplet_mining_stats(
                embeddings.detach(), labels, config.tri_margin
            )
            if positive is not None:
                meters["positive"].update(float(positive), batch_n)
                meters["negative"].update(float(negative), batch_n)
                meters["violation"].update(float(violation), batch_n)
            scheduler.step_update(global_iteration)
            global_iteration += 1
            lr = baseline.current_lr(optimizer)
            meters["lr"].update(float(lr))
            progress.set_postfix(loss=f"{baseline.safe_meter_average(meters['loss']):.4f}")
        progress.close()
        if device.type == "cuda":
            torch.cuda.synchronize(device)
        elapsed = time.perf_counter() - start
        throughput = images_seen / max(elapsed, 1e-9)
        epoch_times.append(elapsed)
        throughputs.append(throughput)

        gallery = baseline.collect_embeddings(model, val_gallery_loader, device, config)
        query = baseline.collect_embeddings(model, val_query_loader, device, config)
        metrics, _, _ = baseline.evaluate_reid(
            gallery, query, fold_number, "validation", adaptation_session,
            validation_session, config.top_k,
        )
        score = baseline.metric_value(metrics, config.selection_metric)
        representation_metrics = validation_representation_metrics(
            query.embeddings, query.identities, config
        )
        if epoch in REVIEWER_PLATEAU_EPOCHS and epoch >= config.min_epochs and score >= 0.99:
            torch.save(checkpoint_payload(
                config, model, fold_number, epoch, score, metrics, mapping,
                train_ids, val_ids, test_ids, previous_session, adaptation_session,
                validation_session, "predeclared_plateau_diagnostic", representation_metrics,
            ), fold_dir / f"plateau_epoch_{epoch:03d}.pt")
        if epoch >= config.min_epochs:
            selection_reason = checkpoint_selection_reason(
                score,
                representation_metrics["alignment_uniformity_score"],
                representation_metrics["rankme"],
                best_primary_observed,
                best_geometry,
                best_rankme,
                best_metrics is not None,
                config,
            )
            if math.isfinite(score):
                best_primary_observed = max(best_primary_observed, score)
        else:
            selection_reason = "not_eligible_before_min_epochs"
        improved = selection_reason in {
            "first_eligible_checkpoint",
            "higher_primary_metric",
            "primary_tie_lower_alignment_uniformity",
            "primary_geometry_tie_higher_rankme",
        }
        if improved:
            best_score, best_epoch, best_metrics = score, epoch, metrics
            best_geometry = representation_metrics["alignment_uniformity_score"]
            best_rankme = representation_metrics["rankme"]
            best_representation_metrics = dict(representation_metrics)
            best_selection_reason = selection_reason
            epochs_without_improvement = 0
            torch.save(checkpoint_payload(
                config, model, fold_number, epoch, score, metrics, mapping,
                train_ids, val_ids, test_ids, previous_session,
                adaptation_session, validation_session, selection_reason,
                representation_metrics,
            ), best_path)
        elif epoch >= config.min_epochs:
            epochs_without_improvement += 1

        positive = baseline.safe_meter_average(meters["positive"])
        negative = baseline.safe_meter_average(meters["negative"])
        row = {
            "transition": name, "fold": fold_number, "epoch": epoch,
            "loss": baseline.safe_meter_average(meters["loss"]),
            "task_loss": baseline.safe_meter_average(meters["task"]),
            "proto_triplet_loss": baseline.safe_meter_average(meters["proto"]),
            "triplet_loss": baseline.safe_meter_average(meters["trip"]),
            "ce_loss": baseline.safe_meter_average(meters["ce"]),
            "prototype_loss": baseline.safe_meter_average(meters["prototype"]),
            "distillation_loss": baseline.safe_meter_average(meters["distill"]),
            "offset_regularization": baseline.safe_meter_average(meters["offset"]),
            "train_ce_top1": baseline.safe_meter_average(meters["acc"]),
            "positive_distance": positive, "negative_distance": negative,
            "distance_gap": negative - positive,
            "triplet_violation_fraction": baseline.safe_meter_average(meters["violation"]),
            "learning_rate": baseline.safe_meter_average(meters["lr"]),
            "gradient_norm": baseline.safe_meter_average(meters["grad"]),
            "epoch_time_sec": elapsed, "images_per_sec": throughput,
            "peak_memory_mb": (
                torch.cuda.max_memory_allocated(device) / 1024 ** 2
                if device.type == "cuda" else float("nan")
            ),
            **{f"val_{key}": value for key, value in asdict(metrics).items()
               if key not in ("num_queries", "num_identities")},
            **{f"val_{key}": value for key, value in representation_metrics.items()},
            "best_primary_observed": best_primary_observed,
            "selection_score": score, "is_best": int(improved),
            "selection_reason": selection_reason,
            "epochs_without_improvement": epochs_without_improvement,
        }
        baseline.append_csv(history_path, row, HISTORY_FIELDS)
        print(
            f"[{name}][FOLD {fold_number}][EPOCH {epoch:03d}] "
            f"loss={row['loss']:.4f} | val mAP@R={metrics.image_mapr:.4f} | "
            f"R1={metrics.image_rank1:.4f} | RankMe={representation_metrics['rankme']:.2f} | "
            f"best={best_score:.4f}@{best_epoch} ({best_selection_reason})"
        )

        if config.plot_every > 0 and (epoch == 1 or epoch % config.plot_every == 0 or improved):
            baseline.plot_fold_training_curves(
                history_path, fold_dir, fold_number,
                best_epoch,
                config.save_plot_pdf,
            )

        if config.test_every > 0 and epoch % config.test_every == 0:
            test_gallery = baseline.collect_embeddings(
                model, periodic_gallery_loader, device, config
            )
            for session, loader in periodic_query_loaders.items():
                test_query = baseline.collect_embeddings(model, loader, device, config)
                test_metrics, _, _ = baseline.evaluate_reid(
                    test_gallery, test_query, fold_number, "periodic_test_diagnostic",
                    adaptation_session, session, config.top_k,
                )
                baseline.append_csv(periodic_path, {
                    "transition": name, "fold": fold_number, "epoch": epoch,
                    "source_session": adaptation_session, "query_session": session,
                    **asdict(test_metrics), "used_for_model_selection": 0,
                }, PERIODIC_TEST_FIELDS)

        if (
                epoch >= config.min_epochs and config.early_stop_patience is not None
                and epochs_without_improvement >= config.early_stop_patience
        ):
            print(f"[EARLY STOP] {name} fold {fold_number} at epoch {epoch}")
            break

    if not best_path.exists():
        # Covers configurations where min_epochs > epochs without silently losing a run.
        best_score = score
        best_epoch = epoch
        best_metrics = metrics
        torch.save(checkpoint_payload(
            config, model, fold_number, epoch, score, metrics, mapping,
            train_ids, val_ids, test_ids, previous_session,
            adaptation_session, validation_session, "fallback_final_epoch",
            representation_metrics,
        ), best_path)
        best_representation_metrics = dict(representation_metrics)
        best_selection_reason = "fallback_final_epoch"
        best_primary_observed = score
        best_geometry = representation_metrics["alignment_uniformity_score"]
        best_rankme = representation_metrics["rankme"]
    torch.save(checkpoint_payload(
        config, model, fold_number, epoch, score, metrics, mapping,
        train_ids, val_ids, test_ids, previous_session,
        adaptation_session, validation_session, selection_reason,
        representation_metrics,
    ), final_path)

    model, selected_checkpoint = load_model_checkpoint(best_path, config, mapping, device)
    model.eval()
    updated_replay = merge_replay(
        replay_items,
        select_exemplars(config, model, adaptation_session, train_ids, device),
    )
    save_replay(fold_dir / "replay_memory.json", updated_replay)

    val_gallery = baseline.collect_embeddings(model, val_gallery_loader, device, config)
    val_query = baseline.collect_embeddings(model, val_query_loader, device, config)
    val_metrics, val_query_rows, val_identity_rows = baseline.evaluate_reid(
        val_gallery, val_query, fold_number, "validation", adaptation_session,
        validation_session, config.top_k,
    )
    baseline.write_csv(fold_dir / "validation_metrics.csv", [{
        "transition": name, "fold": fold_number, "best_epoch": best_epoch,
        "source_session": adaptation_session, "query_session": validation_session,
        **asdict(val_metrics),
    }])
    baseline.write_csv(fold_dir / "validation_query_results.csv", val_query_rows)
    baseline.write_csv(fold_dir / "validation_identity_results.csv", val_identity_rows)

    # Reviewer pipeline passes no test sessions until configuration selection is locked.
    metric_rows, query_rows, identity_rows = [], [], []
    if test_sessions:
        test_gallery_ids = all_ids if config.test_gallery_scope == "full" else test_ids
        test_gallery_loader = baseline.make_eval_loader(
            config, adaptation_session, config.gallery_split, test_gallery_ids,
            max_images_per_identity=config.gallery_images_per_identity,
        )
        test_gallery = baseline.collect_embeddings(model, test_gallery_loader, device, config)
    for session in test_sessions:
        loader = baseline.make_eval_loader(config, session, config.query_split, test_ids)
        queries = baseline.collect_embeddings(model, loader, device, config)
        result, per_query, per_identity = baseline.evaluate_reid(
            test_gallery, queries, fold_number, "test", adaptation_session,
            session, config.top_k,
        )
        metric_row = {
            "transition": name, "fold": fold_number, "best_epoch": best_epoch,
            "source_session": adaptation_session, "query_session": session,
            "gallery_scope": config.test_gallery_scope,
            "gallery_num_identities": len(set(test_gallery.identities)),
            "gallery_num_images": len(test_gallery.identities), **asdict(result),
        }
        metric_rows.append(metric_row)
        query_rows.extend({"transition": name, **row} for row in per_query)
        identity_rows.extend({"transition": name, **row} for row in per_identity)
        stem = f"test_{adaptation_session}_to_{session}"
        baseline.write_csv(fold_dir / f"{stem}_metrics.csv", [metric_row])
        baseline.write_csv(fold_dir / f"{stem}_query_results.csv", per_query)
        baseline.write_csv(fold_dir / f"{stem}_identity_results.csv", per_identity)
    if test_sessions:
        baseline.write_csv(fold_dir / "all_test_session_metrics.csv", metric_rows)
        baseline.write_csv(fold_dir / "all_test_query_results.csv", query_rows)
        baseline.write_csv(fold_dir / "all_test_identity_results.csv", identity_rows)

    summary = {
        "transition": name, "fold": fold_number,
        "previous_session": previous_session, "adaptation_session": adaptation_session,
        "validation_session": validation_session, "test_sessions": list(test_sessions),
        "epochs_run": epoch, "best_epoch": best_epoch,
        "best_selection_score": best_score, "selection_metric": config.selection_metric,
        "best_primary_observed": best_primary_observed,
        "selection_reason": best_selection_reason,
        "best_alignment": best_representation_metrics.get("alignment", float("nan")),
        "best_uniformity": best_representation_metrics.get("uniformity", float("nan")),
        "best_alignment_uniformity_score": best_geometry,
        "best_rankme": best_rankme,
        "best_rankme_ratio": best_representation_metrics.get("rankme_ratio", float("nan")),
        "mean_epoch_time_sec": float(np.mean(epoch_times)),
        "mean_images_per_sec": float(np.mean(throughputs)),
        "replay_items_before": len(replay_items),
        "replay_items_after": len(updated_replay),
        "replay_selection_mode": config.replay_selection_mode,
        "distillation_type": "cosine_embedding_only",
        "distill_emb_alpha": config.distill_emb_alpha,
        "use_sequential_initialization": config.use_sequential_initialization,
        "initialization_mode": (
            "sequential_checkpoint"
            if config.use_sequential_initialization else "fresh_per_transition"
        ),
        "initial_checkpoint": (
            str(initial_checkpoint) if initial_checkpoint is not None else "fresh"
        ),
        "teacher_checkpoint": teacher_checkpoint_label,
        "teacher_mode": (
            "previous_checkpoint_teacher" if distillation_enabled else "none"
        ),
        "best_checkpoint": str(best_path),
        **{f"best_val_{key}": value for key, value in asdict(best_metrics).items()},
    }
    save_config(fold_dir / "training_summary.json", summary)
    baseline.plot_fold_training_curves(
        history_path, fold_dir, fold_number,
        best_epoch,
        config.save_plot_pdf,
    )
    return best_path, updated_replay, summary


def aggregate_results(
        config: Config,
        output_root: Path,
        metric_rows: Sequence[Dict],
        query_rows: Sequence[Dict],
        identity_rows: Sequence[Dict],
) -> None:
    baseline.write_csv(output_root / "all_transfers_folds_session_metrics.csv", metric_rows)
    baseline.write_csv(output_root / "all_transfers_folds_query_results.csv", query_rows)
    baseline.write_csv(output_root / "all_transfers_folds_identity_results.csv", identity_rows)
    aggregate, coverage = [], []
    groups = sorted({(row["transition"], row["query_session"]) for row in metric_rows})
    for transition, session in groups:
        metrics = [r for r in metric_rows if r["transition"] == transition and r["query_session"] == session]
        queries = [r for r in query_rows if r["transition"] == transition and r["query_session"] == session]
        identities = [r for r in identity_rows if r["transition"] == transition and r["query_session"] == session]
        values = [float(r["image_mapr"]) for r in metrics]
        aggregate.append({
            "transition": transition, "query_session": session,
            "num_folds": len(metrics), "num_queries": len(queries),
            "num_identities": len(identities),
            "gallery_scope": config.test_gallery_scope,
            "pooled_image_mapr": float(np.mean([float(r["image_apr"]) for r in queries])),
            "pooled_image_map5": float(np.mean([float(r["image_ap5"]) for r in queries])),
            "pooled_image_rank1": float(np.mean([int(r["image_rank1_correct"]) for r in queries])),
            "pooled_proto_rank1": float(np.mean([int(r["prototype_rank1_correct"]) for r in queries])),
            "pooled_vote_rank1": float(np.mean([int(r["majority_vote_correct"]) for r in identities])),
            "pooled_mean_score_rank1": float(np.mean([int(r["mean_score_correct"]) for r in identities])),
            "fold_mean_image_mapr": float(np.mean(values)),
            "fold_std_image_mapr": float(np.std(values, ddof=1)) if len(values) > 1 else 0.0,
        })
        counts = Counter(row["true_identity"] for row in identities)
        problems = sorted(identity for identity, count in counts.items() if count != 1)
        coverage.append({
            "transition": transition, "query_session": session,
            "unique_test_identities": len(counts),
            "identities_not_exactly_once": len(problems),
            "problem_identities": "|".join(problems),
        })
    baseline.write_csv(output_root / "aggregate_transfer_session_metrics.csv", aggregate)
    baseline.write_csv(output_root / "test_identity_coverage.csv", coverage)


def plot_average_transfer_curves(config: Config, output_root: Path) -> None:
    """Overlay fold-average curves; one consistent hue per transfer."""
    rows: List[Dict] = []
    series = []
    for index, (previous, adaptation, _, _) in enumerate(transfer_specs(config.sessions)):
        name = transfer_name(previous, adaptation)
        by_epoch: Dict[int, Dict[str, List[float]]] = defaultdict(
            lambda: {"loss": [], "mapr": []}
        )
        for fold in range(1, config.num_folds + 1):
            path = output_root / name / f"fold_{fold:02d}" / "training_history.csv"
            for row in baseline.read_csv_rows(path):
                by_epoch[int(row["epoch"])]["loss"].append(float(row["loss"]))
                by_epoch[int(row["epoch"])]["mapr"].append(float(row["val_image_mapr"]))
        if not by_epoch:
            continue
        epochs = np.array(sorted(by_epoch))
        values = {}
        for metric in ("loss", "mapr"):
            values[f"{metric}_mean"] = np.array([
                np.mean(by_epoch[e][metric]) for e in epochs
            ])
            values[f"{metric}_std"] = np.array([
                np.std(by_epoch[e][metric], ddof=1) if len(by_epoch[e][metric]) > 1 else 0.0
                for e in epochs
            ])
        counts = np.array([len(by_epoch[e]["loss"]) for e in epochs])
        for i, epoch in enumerate(epochs):
            rows.append({
                "transition": name, "epoch": int(epoch), "n_folds": int(counts[i]),
                "loss_mean": values["loss_mean"][i], "loss_std": values["loss_std"][i],
                "val_image_mapr_mean": values["mapr_mean"][i],
                "val_image_mapr_std": values["mapr_std"][i],
            })
        series.append((name, TRANSFER_COLORS[index % len(TRANSFER_COLORS)], epochs, values))
    baseline.write_csv(output_root / "average_transfer_training_curves.csv", rows)
    if not series:
        return

    fig, loss_axis = plt.subplots(figsize=(11.2, 6.6), constrained_layout=True)
    map_axis = loss_axis.twinx()
    for name, color, epochs, values in series:
        loss_mean, loss_std = values["loss_mean"], values["loss_std"]
        map_mean, map_std = values["mapr_mean"], values["mapr_std"]
        loss_axis.plot(epochs, loss_mean, color=color, linewidth=2.5, linestyle="-", alpha=0.88)
        loss_axis.fill_between(
            epochs, np.maximum(0.0, loss_mean - loss_std), loss_mean + loss_std,
            color=color, alpha=0.10, linewidth=0,
        )
        map_axis.plot(epochs, map_mean, color=color, linewidth=2.5, linestyle="--")
        map_axis.fill_between(
            epochs, np.clip(map_mean - map_std, 0, 1), np.clip(map_mean + map_std, 0, 1),
            color=color, alpha=0.18, linewidth=0,
        )
    loss_axis.set_xlabel("Epoch")
    loss_axis.set_ylabel("Mean training loss")
    map_axis.set_ylabel("Mean validation mAP@R")
    # map_axis.set_ylim(0.0, 1.0)
    mapr_means = [
        values["mapr_mean"]
        for _, _, _, values in series
    ]

    mapr_lowers = [
        np.clip(
            values["mapr_mean"] - values["mapr_std"],
            0.0,
            1.0,
        )
        for _, _, _, values in series
    ]

    mapr_uppers = [
        np.clip(
            values["mapr_mean"] + values["mapr_std"],
            0.0,
            1.0,
        )
        for _, _, _, values in series
    ]

    first_values = [
        float(values[0])
        for values in mapr_means
        if len(values) > 0
    ]

    observed_min = min(
        float(values.min())
        for values in mapr_lowers
    )

    observed_max = max(
        float(values.max())
        for values in mapr_uppers
    )

    data_low = min(first_values + [observed_min])
    data_span = max(0.0, observed_max - data_low)
    padding = max(0.005, 0.12 * data_span)

    lower_limit = max(0.0, data_low - padding)
    upper_limit = min(1.0, observed_max + padding)

    if upper_limit - lower_limit < 0.04:
        lower_limit = max(0.0, upper_limit - 0.04)

    map_axis.set_ylim(lower_limit, upper_limit)
    map_axis.set_yticks(
        np.linspace(lower_limit, upper_limit, 6)
    )
    loss_axis.grid(axis="y", color=GRID_COLOR, linewidth=0.8)
    loss_axis.set_axisbelow(True)
    loss_axis.set_title("Continual transfers: five-fold mean � 1 SD")
    transfer_handles = [
        Line2D([0], [0], color=color, lw=3, label=name.replace("_to_", " � "))
        for name, color, _, _ in series
    ]
    metric_handles = [
        Line2D([0], [0], color="#333333", lw=2.5, linestyle="-", label="Training loss"),
        Line2D([0], [0], color="#333333", lw=2.5, linestyle="--", label="Validation mAP@R"),
    ]
    first = loss_axis.legend(handles=transfer_handles, title="Transfer", loc="upper center",
                             ncol=min(3, len(transfer_handles)))
    loss_axis.add_artist(first)
    loss_axis.legend(handles=metric_handles, loc="upper right")
    png = output_root / "average_transfer_loss_validation_mapr.png"
    tmp = png.with_name(png.stem + ".tmp.png")
    fig.savefig(tmp, dpi=220, bbox_inches="tight")
    os.replace(tmp, png)
    if config.save_plot_pdf:
        pdf = output_root / "average_transfer_loss_validation_mapr.pdf"
        tmp_pdf = pdf.with_name(pdf.stem + ".tmp.pdf")
        fig.savefig(tmp_pdf, bbox_inches="tight")
        os.replace(tmp_pdf, pdf)
    plt.close(fig)


def collect_existing_outputs(output_root: Path) -> Tuple[List[Dict], List[Dict], List[Dict]]:
    metrics, queries, identities = [], [], []
    for path in sorted(output_root.glob("*_to_*/fold_*/all_test_session_metrics.csv")):
        metrics.extend(baseline.read_csv_rows(path))
        fold_dir = path.parent
        queries.extend(baseline.read_csv_rows(fold_dir / "all_test_query_results.csv"))
        identities.extend(baseline.read_csv_rows(fold_dir / "all_test_identity_results.csv"))
    return metrics, queries, identities


def run(config: Config) -> None:
    output_root = Path(config.output_root)
    output_root.mkdir(parents=True, exist_ok=True)
    save_config(output_root / "config.json", asdict(config))
    if config.selection_metric != "image_mapr":
        raise ValueError("This protocol fixes checkpoint selection to image_mapr")
    if config.encoder_variant != "s8_mixstyle_gem_bn":
        raise ValueError(
            "This protocol fixes the encoder to S8 + MixStyle + GeM + BNNeck"
        )
    if config.replay_selection_mode not in {"fixed_sorted", "herding"}:
        raise ValueError(
            "replay_selection_mode must be 'fixed_sorted' or 'herding'"
        )
    if config.validation_gallery_scope != "train_validation":
        raise ValueError(
            "Publication protocol requires validation_gallery_scope='train_validation'."
        )
    if config.test_every != 0:
        raise ValueError(
            "Publication protocol requires test_every=0 so future sessions are blind "
            "until checkpoint selection is complete."
        )
    if any(abs(float(value)) > 0.0 for value in (config.ce_w, config.tri_w, config.proto_w)):
        raise ValueError(
            "Publication protocol fixes the task objective to prototypical triplet only: "
            "ce_w=tri_w=proto_w=0."
        )
    if abs(float(config.proto_tri_w) - 1.0) > 1e-12:
        raise ValueError("Publication protocol requires proto_tri_w=1.0")
    if config.plots_only:
        plot_average_transfer_curves(config, output_root)
        return

    identities, count_rows = validate_dataset(config)
    baseline.write_csv(output_root / "dataset_image_counts.csv", count_rows)
    folds = baseline.make_identity_folds(identities, config.num_folds, config.seed)
    baseline.write_csv(output_root / "identity_fold_assignments.csv", [
        {"identity": identity, "identity_fold": fold_index + 1}
        for fold_index, fold in enumerate(folds) for identity in fold
    ])
    selected_folds = set(config.folds_to_run or range(1, config.num_folds + 1))
    invalid = sorted(selected_folds - set(range(1, config.num_folds + 1)))
    if invalid:
        raise ValueError(f"Invalid folds_to_run: {invalid}")
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    summaries: List[Dict] = []

    for test_fold_index in range(config.num_folds):
        fold_number = test_fold_index + 1
        if fold_number not in selected_folds:
            continue
        train_fold_indices, val_fold_index, train_ids, val_ids, test_ids = baseline.fold_roles(
            folds, test_fold_index
        )
        role_rows = [
            {"fold": fold_number, "identity": identity, "role": role}
            for role, values in (("train", train_ids), ("validation", val_ids), ("test", test_ids))
            for identity in values
        ]
        baseline.write_csv(output_root / f"fold_{fold_number:02d}_identity_roles.csv", role_rows)
        fold_baseline_checkpoint = baseline_checkpoint(config, fold_number)
        if not fold_baseline_checkpoint.exists():
            raise FileNotFoundError(
                "Missing fold-specific baseline checkpoint: "
                f"{fold_baseline_checkpoint}"
            )
        current_checkpoint: Optional[Path] = (
            fold_baseline_checkpoint if config.use_sequential_initialization else None
        )
        # Teacher history is independent of student initialization. This is what
        # makes fresh ImageNet + replay + distillation possible: the student is
        # reset, but the previous selected model remains available as teacher.
        teacher_checkpoint: Optional[Path] = fold_baseline_checkpoint
        replay_items: List[ReplayItem] = []
        # Preserve the original continual source-memory rule: take the first
        # sorted pool images per training identity. Later sessions use herding.
        replay_items = seed_replay_from_source(
            config, config.sessions[0], train_ids
        )

        for previous, adaptation, validation, tests in transfer_specs(config.sessions):
            name = transfer_name(previous, adaptation)
            fold_dir = output_root / name / f"fold_{fold_number:02d}"
            summary_path = fold_dir / "training_summary.json"
            replay_path = fold_dir / "replay_memory.json"
            if summary_path.exists() and replay_path.exists() and not config.overwrite:
                with summary_path.open("r", encoding="utf-8") as handle:
                    summaries.append(json.load(handle))
                selected_path = fold_dir / "best_checkpoint.pt"
                current_checkpoint = (
                    selected_path if config.use_sequential_initialization else None
                )
                teacher_checkpoint = selected_path
                replay_items = load_replay(replay_path)
                print(f"[RESUME] Reusing {name} fold {fold_number}")
                continue
            selected_checkpoint, replay_items, summary = run_transition_fold(
                config, fold_number, train_ids, val_ids, test_ids, identities,
                previous, adaptation, validation, tests, current_checkpoint,
                teacher_checkpoint, replay_items, fold_dir, device,
            )
            current_checkpoint = (
                selected_checkpoint
                if config.use_sequential_initialization else None
            )
            teacher_checkpoint = selected_checkpoint
            summaries.append(summary)

    baseline.write_csv(output_root / "sequence_fold_summaries.csv", summaries)
    metric_rows, query_rows, identity_rows = collect_existing_outputs(output_root)
    aggregate_results(config, output_root, metric_rows, query_rows, identity_rows)
    plot_average_transfer_curves(config, output_root)
    print(f"[DONE] Results: {output_root}")


def parse_args() -> Config:
    defaults = Config()
    parser = argparse.ArgumentParser(
        description="Five-fold identity-disjoint continual temporal fish Re-ID"
    )
    parser.add_argument("--data_root", default=defaults.data_root)
    parser.add_argument("--output_root", default=defaults.output_root)
    parser.add_argument(
        "--baseline_output_root", default=defaults.baseline_output_root
    )
    parser.add_argument("--sessions", nargs="+", default=list(defaults.sessions))
    parser.add_argument("--train_splits", nargs="+", choices=["pool", "support"], default=list(defaults.train_splits))
    parser.add_argument("--gallery_split", default=defaults.gallery_split)
    parser.add_argument("--query_split", default=defaults.query_split)
    parser.add_argument("--gallery_images_per_identity", type=int, default=defaults.gallery_images_per_identity)
    parser.add_argument(
        "--validation_gallery_scope", choices=["train_validation"],
        default=defaults.validation_gallery_scope,
    )
    parser.add_argument("--test_gallery_scope", choices=["fold", "full"], default=defaults.test_gallery_scope)
    parser.add_argument("--num_folds", type=int, default=defaults.num_folds)
    parser.add_argument("--seed", type=int, default=defaults.seed)
    parser.add_argument("--expected_images_per_split", type=int, default=defaults.expected_images_per_split)
    parser.add_argument("--expected_num_identities", type=int, default=defaults.expected_num_identities)
    parser.add_argument("--non_strict_dataset", action="store_true")
    parser.add_argument("--strict_image_count", action="store_true")
    parser.add_argument("--epochs", type=int, default=defaults.epochs)
    parser.add_argument("--batch_size", type=int, default=defaults.batch_size)
    parser.add_argument("--pk_P", type=int, default=defaults.pk_P)
    parser.add_argument("--pk_K", type=int, default=defaults.pk_K)
    parser.add_argument("--emb_dim", type=int, default=defaults.emb_dim)
    parser.add_argument("--img_size", type=int, default=defaults.img_size)
    parser.add_argument("--lr", type=float, default=defaults.lr)
    parser.add_argument("--lr_min", type=float, default=defaults.lr_min)
    parser.add_argument("--weight_decay", type=float, default=defaults.weight_decay)
    parser.add_argument("--warmup_epochs", type=int, default=defaults.warmup_epochs)
    parser.add_argument("--accum_steps", type=int, default=defaults.accum_steps)
    parser.add_argument("--grad_clip", type=float, default=defaults.grad_clip)
    parser.add_argument("--proto_tri_w", type=float, default=defaults.proto_tri_w)
    parser.add_argument("--proto_tri_margin", type=float, default=defaults.proto_tri_margin)
    parser.add_argument("--tri_w", type=float, default=defaults.tri_w)
    parser.add_argument("--tri_margin", type=float, default=defaults.tri_margin)
    parser.add_argument("--ce_w", type=float, default=defaults.ce_w)
    parser.add_argument("--proto_w", type=float, default=defaults.proto_w)
    parser.add_argument("--label_smoothing", type=float, default=defaults.label_smoothing)
    parser.add_argument("--soft_triplet_epochs", type=int, default=defaults.soft_triplet_epochs)
    parser.add_argument(
        "--distill_emb_alpha", type=float, default=defaults.distill_emb_alpha,
        help="Weight of cosine distillation on L2-normalized retrieval embeddings.",
    )
    parser.add_argument("--replay_per_session", type=int, default=defaults.replay_per_session)
    parser.add_argument(
        "--replay_selection_mode", choices=["fixed_sorted", "herding"],
        default=defaults.replay_selection_mode,
    )
    parser.add_argument(
        "--no_sequential_initialization",
        action="store_true",
        help=(
            "Build a fresh model for every adaptation transition instead of "
            "loading the baseline/previous-transition checkpoint. Replay memory "
            "is still cumulative."
        ),
    )
    parser.add_argument("--early_stop_patience", type=int, default=defaults.early_stop_patience)
    parser.add_argument("--early_stop_min_delta", type=float, default=defaults.early_stop_min_delta)
    parser.add_argument("--min_epochs", type=int, default=defaults.min_epochs)
    parser.add_argument("--selection_map_tolerance", type=float,
                        default=defaults.selection_map_tolerance)
    parser.add_argument("--geometry_min_delta", type=float,
                        default=defaults.geometry_min_delta)
    parser.add_argument("--rankme_min_delta", type=float,
                        default=defaults.rankme_min_delta)
    parser.add_argument("--alignment_weight", type=float,
                        default=defaults.alignment_weight)
    parser.add_argument("--uniformity_weight", type=float,
                        default=defaults.uniformity_weight)
    parser.add_argument("--test_every", type=int, default=defaults.test_every)
    parser.add_argument("--plot_every", type=int, default=defaults.plot_every)
    parser.add_argument("--no_plot_pdf", action="store_true")
    parser.add_argument("--plots_only", action="store_true")
    parser.add_argument("--num_workers_train", type=int, default=defaults.num_workers_train)
    parser.add_argument("--num_workers_eval", type=int, default=defaults.num_workers_eval)
    parser.add_argument("--style_dir", default=defaults.style_dir)
    parser.add_argument("--top_k", type=int, default=defaults.top_k)
    parser.add_argument("--folds_to_run", nargs="*", type=int, default=[])
    parser.add_argument("--no_amp", action="store_true")
    parser.add_argument("--overwrite", action="store_true")
    args = parser.parse_args()
    return Config(
        data_root=args.data_root, output_root=args.output_root,
        baseline_output_root=args.baseline_output_root, sessions=tuple(args.sessions),
        train_splits=tuple(args.train_splits), gallery_split=args.gallery_split,
        query_split=args.query_split,
        gallery_images_per_identity=args.gallery_images_per_identity,
        validation_gallery_scope=args.validation_gallery_scope,
        test_gallery_scope=args.test_gallery_scope, num_folds=args.num_folds,
        seed=args.seed, expected_images_per_split=args.expected_images_per_split,
        expected_num_identities=args.expected_num_identities,
        strict_dataset=not args.non_strict_dataset,
        strict_image_count=args.strict_image_count, epochs=args.epochs,
        batch_size=args.batch_size, pk_P=args.pk_P, pk_K=args.pk_K,
        emb_dim=args.emb_dim, img_size=args.img_size, lr=args.lr,
        lr_min=args.lr_min, weight_decay=args.weight_decay,
        warmup_epochs=args.warmup_epochs, accum_steps=args.accum_steps,
        grad_clip=args.grad_clip, proto_tri_w=args.proto_tri_w,
        proto_tri_margin=args.proto_tri_margin, tri_w=args.tri_w,
        tri_margin=args.tri_margin, ce_w=args.ce_w, proto_w=args.proto_w,
        label_smoothing=args.label_smoothing,
        soft_triplet_epochs=args.soft_triplet_epochs,
        distill_emb_alpha=args.distill_emb_alpha,
        replay_per_session=args.replay_per_session,
        use_sequential_initialization=not args.no_sequential_initialization,
        early_stop_patience=args.early_stop_patience,
        early_stop_min_delta=args.early_stop_min_delta,
        min_epochs=args.min_epochs,
        selection_map_tolerance=args.selection_map_tolerance,
        geometry_min_delta=args.geometry_min_delta,
        rankme_min_delta=args.rankme_min_delta,
        alignment_weight=args.alignment_weight,
        uniformity_weight=args.uniformity_weight,
        test_every=max(0, args.test_every),
        plot_every=max(0, args.plot_every), save_plot_pdf=not args.no_plot_pdf,
        plots_only=args.plots_only, num_workers_train=args.num_workers_train,
        num_workers_eval=args.num_workers_eval, amp=not args.no_amp,
        style_dir=args.style_dir, top_k=args.top_k,
        folds_to_run=tuple(args.folds_to_run), overwrite=args.overwrite,
    )


if __name__ == "__main__":
    run(parse_args())
