#!/usr/bin/env python3
"""Five-fold identity-disjoint temporal baseline for fish re-identification.

Dataset layout
--------------
DATA_ROOT/
    S03/
        pool/<identity>/*
        support/<identity>/*
    S04/...
    S05/...
    S06/...
    S07/...

Primary causal protocol for outer fold f
----------------------------------------
1. Test identities: fold f.
2. Validation identities: fold (f + 1) mod 5.
3. Training identities: the remaining three folds.
4. Train the encoder using S03 images of training identities only.
5. Select the best checkpoint using only the source session:
       gallery = S03/pool of validation identities
       queries = S03/support of validation identities
6. Freeze the selected checkpoint and test using:
       gallery = S03/pool of all 311 identities by default
       queries = S04/support, S05/support, S06/support, S07/support
                 from the held-out test identities only
7. Rotate folds so every identity is tested exactly once.

Future sessions are opened only after the source-session checkpoint is frozen.
When the primary validation metric saturates, checkpoints within a narrow metric
tolerance are compared by alignment + uniformity and then by RankMe. The script
saves checkpoints, per-epoch training history, per-query
rankings, per-identity trajectory results, per-fold metrics, and pooled five-fold
summaries as CSV files, together with fold-level and cross-fold loss/mAP@R plots.

This module is loaded by the repository training runner.

It imports the existing project modules:
    src.model.FishEncoder
    src.data.build_train_transform / build_eval_transform
    src.samplers.PKBatchSampler
    src.losses.*
    src.utils.*
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import os
import random
import shutil
import sys
import time
from collections import Counter, defaultdict
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Dict, Iterable, List, Optional, Sequence, Tuple

THIS_FILE = Path(__file__).resolve()
PROJECT_ROOT = THIS_FILE.parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.patches import Patch
import numpy as np

# Publication-oriented, colour-blind-safe plotting constants.
# Individual-fold and mean plots use neutral grey for loss, blue for mAP@R,
# and vermillion only to identify the selected checkpoint.
LOSS_COLOR = "#3A3A3A"
MAPR_COLOR = "#0072B2"
BEST_COLOR = "#D55E00"
GRID_COLOR = "#D7D7D7"
NEUTRAL_SPINE = "#4A4A4A"

import torch
import torch.nn.functional as F
import torch.nn.utils as nn_utils
import torch.optim as optim
from PIL import Image
from timm.scheduler import CosineLRScheduler
from torch.utils.data import DataLoader, Dataset
from tqdm import tqdm

from src.data import build_eval_transform, build_train_transform
from src.losses import (
    batch_hard_triplet_loss,
    prototypical_triplet_loss,
    soft_batch_hard_triplet_loss,
    triplet_mining_stats,
)
from src.model import FishEncoder
from src.samplers import PKBatchSampler
from src.utils import AvgMeter, current_lr, warmup_gem_p

IMAGE_EXTENSIONS = {
    ".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff", ".webp"
}
SESSION_SEQUENCE = ("S03", "S04", "S05", "S06", "S07")


@dataclass
class Config:
    data_root: str = str(PROJECT_ROOT / "data")
    output_root: str = str(
        PROJECT_ROOT / "outputs" / "baseline_identity_disjoint_temporal_cv_causal_saturation_aware"
    )

    source_session: str = "S03"
    validation_session: str = "S03"
    test_sessions: Tuple[str, ...] = ("S04", "S05", "S06", "S07")

    # Because train/validation/test identities are disjoint, all ten S03 images
    # of a training identity may be used for encoder training. Change this to
    # ("pool",) for direct comparability with the older five-shot baseline.
    train_splits: Tuple[str, ...] = ("pool", "support")
    gallery_split: str = "pool"
    query_split: str = "support"
    # Equal source-session enrollment shots across identities.
    # Set to 0 to use every available gallery image.
    gallery_images_per_identity: int = 5

    # Final test gallery scope. "full" evaluates every held-out query against
    # all 311 source-session identities. "fold" reproduces the older local
    # 62/63-candidate evaluation. Validation remains restricted to validation
    # identities so test identities do not influence checkpoint selection.
    test_gallery_scope: str = "full"

    num_folds: int = 5
    seed: int = 42
    # Used as an audit expectation only. Unequal non-zero counts are accepted
    # by default because retrieval/prototype evaluation supports variable shots.
    expected_images_per_split: int = 5
    strict_dataset: bool = True
    strict_image_count: bool = False

    # epochs: int = 400
    # batch_size: int = 256
    # pk_P: int = 64
    # pk_K: int = 4
    # emb_dim: int = 512
    # img_size: int = 128
    # lr: float = 3e-4
    # lr_min: float = 5e-6
    # weight_decay: float = 1e-4
    # warmup_epochs: int = 5
    # accum_steps: int = 1
    # grad_clip: float = 5.0

    epochs: int = 300

    batch_size: int = 128
    pk_P: int = 32
    pk_K: int = 2

    emb_dim: int = 512

    # Prefer rectangular input instead of a distorted square crop
    img_size: int = 128

    lr: float = 3e-4
    lr_min: float = 5e-6
    weight_decay: float = 5e-4

    warmup_epochs: int = 10
    accum_steps: int = 1
    grad_clip: float = 5.0

    # Defaults reproduce the current baseline: prototypical triplet only.
    proto_tri_w: float = 1.0
    proto_tri_margin: float = 1.0
    tri_w: float = 0.0
    tri_margin: float = 0.3
    ce_w: float = 0.0
    label_smoothing: float = 0.01
    soft_triplet_epochs: int = 10

    early_stop_patience: int = 35
    early_stop_min_delta: float = 1e-4
    min_epochs: int = 30
    selection_metric: str = "image_mapr"
    selection_map_tolerance: float = 1e-4
    geometry_min_delta: float = 1e-5
    rankme_min_delta: float = 1e-3
    alignment_weight: float = 1.0
    uniformity_weight: float = 1.0

    # Reserved for backward CLI compatibility. Strict causal runs require zero.
    test_every: int = 0

    # Save fold-level loss + validation mAP@R curves during training.
    # A value of 5 updates the PNG/PDF every five epochs and again at the end.
    # Set to 0 to create plots only after each fold finishes.
    plot_every: int = 5
    save_plot_pdf: bool = True
    # Regenerate plots from existing training_history.csv files without training.
    plots_only: bool = False

    num_workers_train: int = 48
    num_workers_eval: int = 48
    amp: bool = True
    style_dir: Optional[str] = None
    top_k: int = 5

    # Primary five-frame trajectory aggregation. The query embeddings belonging
    # to one fish are compared with one another, the least-consistent frame is
    # optionally removed, and the remaining embeddings are averaged before
    # retrieval against the 311 gallery prototypes. This replaces hard voting
    # as the recommended trajectory-level decision while preserving vote and
    # mean-score metrics for comparison.
    trajectory_remove_outliers: int = 1
    trajectory_min_frames_for_removal: int = 4

    # Empty tuple means all folds. CLI uses 1-based fold numbers.
    folds_to_run: Tuple[int, ...] = ()
    overwrite: bool = False


def validate_temporal_protocol(config: Config) -> None:
    """Reject future-assisted selection and invalid selector settings."""
    order = {session: index for index, session in enumerate(SESSION_SEQUENCE)}
    configured = {
        config.source_session,
        config.validation_session,
        *config.test_sessions,
    }
    unknown = sorted(configured - set(order))
    if unknown:
        raise ValueError(
            f"Unknown session(s) {unknown}; expected members of {SESSION_SEQUENCE}."
        )
    if config.validation_session != config.source_session:
        raise ValueError(
            "Causal checkpoint selection requires validation_session == "
            f"source_session; received source={config.source_session!r}, "
            f"validation={config.validation_session!r}."
        )
    source_index = order[config.source_session]
    invalid_tests = [
        session for session in config.test_sessions
        if order[session] <= source_index
    ]
    if invalid_tests:
        raise ValueError(
            "Every test session must follow the frozen source checkpoint; "
            f"invalid={invalid_tests}."
        )
    if config.test_every != 0:
        raise ValueError(
            "Strict causal evaluation requires test_every=0. Future-session "
            "queries may be evaluated only after checkpoint selection."
        )
    if config.selection_map_tolerance < 0:
        raise ValueError("selection_map_tolerance must be non-negative.")
    if config.geometry_min_delta < 0 or config.rankme_min_delta < 0:
        raise ValueError("Geometry and RankMe deltas must be non-negative.")
    if config.alignment_weight < 0 or config.uniformity_weight < 0:
        raise ValueError("Alignment and uniformity weights must be non-negative.")
    if config.alignment_weight == 0 and config.uniformity_weight == 0:
        raise ValueError("At least one geometry weight must be positive.")


@dataclass(frozen=True)
class ImageRecord:
    path: str
    identity: str
    session: str
    split: str


class FishDataset(Dataset):
    """Dataset for either training or metadata-preserving evaluation."""

    def __init__(
            self,
            records: Sequence[ImageRecord],
            identity_to_label: Dict[str, int],
            transform,
            return_metadata: bool,
    ):
        self.records = list(records)
        self.identity_to_label = dict(identity_to_label)
        self.transform = transform
        self.return_metadata = bool(return_metadata)
        self.targets = [self.identity_to_label[r.identity] for r in self.records]
        self.classes = [
            identity for identity, _ in sorted(
                self.identity_to_label.items(), key=lambda item: item[1]
            )
        ]

    def __len__(self) -> int:
        return len(self.records)

    def __getitem__(self, index: int):
        record = self.records[index]
        with Image.open(record.path) as image:
            image = image.convert("RGB")
            if self.transform is not None:
                image = self.transform(image)
        label = self.identity_to_label[record.identity]
        if self.return_metadata:
            return image, label, record.path, record.identity
        return image, label


@dataclass
class EmbeddingSet:
    embeddings: torch.Tensor
    labels: torch.Tensor
    paths: List[str]
    identities: List[str]


@dataclass
class ReIDMetrics:
    image_mapr: float
    image_map5: float
    image_rank1: float
    image_hit5: float
    image_recall5: float
    image_mrr5: float
    proto_rank1: float
    proto_hit5: float
    proto_mrr5: float
    trajectory_rank1: float
    trajectory_hit5: float
    trajectory_mrr5: float
    vote_rank1: float
    mean_score_rank1: float
    num_queries: int
    num_identities: int


# -----------------------------------------------------------------------------
# Reproducibility and I/O
# -----------------------------------------------------------------------------

def set_seed(seed: int) -> None:
    os.environ["PYTHONHASHSEED"] = str(seed)
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.benchmark = True


def json_default(value):
    if isinstance(value, Path):
        return str(value)
    if isinstance(value, tuple):
        return list(value)
    if isinstance(value, np.generic):
        return value.item()
    raise TypeError(f"Cannot serialize type: {type(value)!r}")


def write_json(path: Path, obj) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as handle:
        json.dump(obj, handle, indent=2, default=json_default)


def write_csv(path: Path, rows: Sequence[Dict], fieldnames: Optional[List[str]] = None) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    rows = list(rows)
    if fieldnames is None:
        if not rows:
            raise ValueError(f"fieldnames are required for empty CSV: {path}")
        fieldnames = list(rows[0].keys())
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)


def append_csv(path: Path, row: Dict, fieldnames: List[str]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    new_file = not path.exists()
    with path.open("a", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames, extrasaction="ignore")
        if new_file:
            writer.writeheader()
        writer.writerow(row)


def read_csv_rows(path: Path) -> List[Dict[str, str]]:
    if not path.exists():
        return []
    with path.open("r", newline="", encoding="utf-8") as handle:
        return list(csv.DictReader(handle))


def finite_float(value, default: float = float("nan")) -> float:
    try:
        result = float(value)
    except (TypeError, ValueError):
        return default
    return result if math.isfinite(result) else default


def _atomic_save_figure(fig, destination: Path, dpi: int = 220) -> None:
    destination.parent.mkdir(parents=True, exist_ok=True)
    temporary = destination.with_name(destination.stem + ".tmp" + destination.suffix)
    fig.savefig(temporary, dpi=dpi, bbox_inches="tight")
    os.replace(temporary, destination)


def _sparse_marker_interval(num_points: int, target_markers: int = 16) -> int:
    """Return a marker interval that avoids filling the curve with dots."""
    if num_points <= 0:
        return 1
    return max(1, int(math.ceil(num_points / max(1, target_markers))))


def _value_near_epoch(
        epochs: Sequence[int],
        values: Sequence[float],
        target_epoch: int,
) -> float:
    """Return the value at the recorded epoch nearest to ``target_epoch``."""
    index = int(np.argmin(np.abs(np.asarray(epochs, dtype=float) - target_epoch)))
    return float(values[index])


def _best_epoch_from_rows(rows: Sequence[Dict[str, str]]) -> int:
    """Infer the selected epoch, honoring saturation-aware is_best flags."""
    selected_epochs = []
    for row in rows:
        selected = finite_float(row.get("is_best"), 0.0)
        epoch = finite_float(row.get("epoch"))
        if selected > 0 and math.isfinite(epoch):
            selected_epochs.append(int(epoch))
    if selected_epochs:
        return selected_epochs[-1]

    # Backward-compatible fallback for histories created before is_best existed.
    best_epoch = 0
    best_score = -float("inf")
    for row in rows:
        score = finite_float(row.get("val_image_mapr", row.get("val_image_map5")))
        if math.isfinite(score) and score > best_score:
            best_score = score
            best_epoch = int(float(row["epoch"]))
    return best_epoch


def _set_publication_axes(
        loss_axis,
        mapr_axis,
        max_epoch: int,
        loss_label: str = "Training loss",
        mapr_label: str = "Validation mAP@R",
) -> None:
    """Style a one-panel twin-axis learning-curve figure.

    Only the axis labels and tick labels carry semantic colour. The plotting
    frame remains neutral, preventing the figure from looking decorative.
    """
    loss_axis.set_xlabel("Epoch", fontsize=10)
    loss_axis.set_ylabel(loss_label, fontsize=10, color=LOSS_COLOR)
    mapr_axis.set_ylabel(mapr_label, fontsize=10, color=MAPR_COLOR)

    loss_axis.tick_params(axis="x", labelsize=9, colors="0.20")
    loss_axis.tick_params(axis="y", labelsize=9, labelcolor=LOSS_COLOR)
    mapr_axis.tick_params(axis="y", labelsize=9, labelcolor=MAPR_COLOR)

    mapr_axis.set_ylim(0.0, 1.0)
    mapr_axis.set_yticks(np.linspace(0.0, 1.0, 6))
    loss_axis.set_xlim(0, max_epoch + max(5, int(max_epoch * 0.015)))
    loss_axis.set_ylim(bottom=0.0)

    for axis in (loss_axis, mapr_axis):
        axis.spines["top"].set_visible(False)
        for side in ("left", "right", "bottom"):
            axis.spines[side].set_color(NEUTRAL_SPINE)
            axis.spines[side].set_linewidth(0.8)

    loss_axis.grid(axis="y", color=GRID_COLOR, linewidth=0.7, alpha=0.70)
    loss_axis.grid(axis="x", visible=False)
    mapr_axis.grid(False)


def _best_epoch_handle() -> Line2D:
    return Line2D(
        [0],
        [0],
        color=BEST_COLOR,
        linewidth=1.0,
        linestyle=(0, (2.0, 2.0)),
        marker="D",
        markerfacecolor="white",
        markeredgecolor=BEST_COLOR,
        markeredgewidth=1.2,
        markersize=5.0,
        label="Selected checkpoint",
    )


def plot_fold_training_curves(
        history_path: Path,
        fold_dir: Path,
        fold_number: int,
        best_epoch: int = 0,
        save_pdf: bool = True,
) -> None:
    """Save a publication-style single-panel loss/mAP@R overlay.

    Visual encoding
    ---------------
    * dark-grey solid line: training loss, read from the left y-axis;
    * blue solid line with sparse open circles: validation mAP@R, read from the
      right y-axis;
    * vermillion dotted vertical line and open diamond: selected checkpoint.

    The sparse markers distinguish mAP@R without converting a long learning
    curve into a visually noisy chain of dots or short dashes.
    """
    rows = read_csv_rows(history_path)
    if not rows:
        return

    epochs = [int(float(row["epoch"])) for row in rows]
    losses = [finite_float(row.get("loss")) for row in rows]
    mapr_values = [
        finite_float(row.get("val_image_mapr", row.get("val_image_map5")))
        for row in rows
    ]
    if best_epoch <= 0:
        best_epoch = _best_epoch_from_rows(rows)

    fig, loss_axis = plt.subplots(figsize=(7.35, 4.55))
    mapr_axis = loss_axis.twinx()

    loss_line, = loss_axis.plot(
        epochs,
        losses,
        color=LOSS_COLOR,
        linewidth=1.8,
        linestyle="-",
        label="Training loss",
        zorder=3,
    )

    marker_step = _sparse_marker_interval(len(epochs), target_markers=16)
    mapr_line, = mapr_axis.plot(
        epochs,
        mapr_values,
        color=MAPR_COLOR,
        linewidth=1.8,
        linestyle="-",
        marker="o",
        markevery=marker_step,
        markersize=3.2,
        markerfacecolor="white",
        markeredgecolor=MAPR_COLOR,
        markeredgewidth=0.85,
        label="Validation mAP@R",
        zorder=4,
    )

    if best_epoch > 0:
        best_mapr = _value_near_epoch(epochs, mapr_values, best_epoch)
        if math.isfinite(best_mapr):
            loss_axis.axvline(
                best_epoch,
                color=BEST_COLOR,
                linewidth=1.0,
                linestyle=(0, (2.0, 2.0)),
                alpha=0.90,
                zorder=2,
            )
            mapr_axis.scatter(
                [best_epoch],
                [best_mapr],
                s=46,
                marker="D",
                facecolor="white",
                edgecolor=BEST_COLOR,
                linewidth=1.35,
                zorder=7,
            )

    _set_publication_axes(loss_axis, mapr_axis, max(epochs))
    loss_axis.set_title(f"Fold {fold_number} learning curves", fontsize=11, pad=34)

    # A single compact legend is less ambiguous than endpoint text and does not
    # cover the data because it sits in the reserved margin above the axes.
    fig.legend(
        handles=[loss_line, mapr_line, _best_epoch_handle()],
        loc="upper center",
        bbox_to_anchor=(0.50, 0.985),
        ncol=3,
        frameon=False,
        fontsize=9,
        handlelength=2.5,
        columnspacing=1.5,
    )

    fig.subplots_adjust(left=0.115, right=0.885, bottom=0.145, top=0.79)
    _atomic_save_figure(
        fig,
        fold_dir / "training_curves_loss_mapr.png",
        dpi=600,
    )
    if save_pdf:
        _atomic_save_figure(
            fig,
            fold_dir / "training_curves_loss_mapr.pdf",
            dpi=300,
        )
    plt.close(fig)


def save_all_fold_training_curves(
        output_root: Path,
        fold_numbers: Sequence[int],
        save_pdf: bool = True,
) -> None:
    """Save merged histories, an all-fold overlay, and a mean � SD overlay.

    In the all-fold figure, colour identifies the fold. Training-loss curves are
    thinner and semi-transparent; validation mAP@R curves are stronger and carry
    sparse open-circle markers. This avoids ten long legend entries while still
    keeping both metrics in one crossing plotting area.
    """
    histories: Dict[int, List[Dict[str, str]]] = {}
    merged_rows: List[Dict] = []

    for fold_number in sorted(set(fold_numbers)):
        history_path = output_root / f"fold_{fold_number:02d}" / "training_history.csv"
        rows = read_csv_rows(history_path)
        if not rows:
            continue
        histories[fold_number] = rows
        for row in rows:
            merged = dict(row)
            merged["fold"] = fold_number
            merged["val_image_mapr"] = row.get(
                "val_image_mapr", row.get("val_image_map5", "")
            )
            merged_rows.append(merged)

    if not histories:
        return

    write_csv(
        output_root / "all_folds_training_history.csv",
        merged_rows,
        fieldnames=list(merged_rows[0].keys()),
    )

    # ------------------------------------------------------------------
    # All folds in one plotting area
    # ------------------------------------------------------------------
    colours = plt.get_cmap("tab10").colors
    fig, loss_axis = plt.subplots(figsize=(9.2, 5.7))
    mapr_axis = loss_axis.twinx()
    fold_handles: List[Line2D] = []

    for position, (fold_number, rows) in enumerate(sorted(histories.items())):
        colour = colours[position % len(colours)]
        epochs = [int(float(row["epoch"])) for row in rows]
        losses = [finite_float(row.get("loss")) for row in rows]
        mapr_values = [
            finite_float(row.get("val_image_mapr", row.get("val_image_map5")))
            for row in rows
        ]
        marker_step = _sparse_marker_interval(len(epochs), target_markers=12)

        # Same fold colour for both metrics. Alpha/width identify loss, while
        # open-circle markers identify validation mAP@R.
        loss_axis.plot(
            epochs,
            losses,
            linewidth=1.15,
            linestyle="-",
            color=colour,
            alpha=0.40,
            zorder=2,
        )
        mapr_axis.plot(
            epochs,
            mapr_values,
            linewidth=1.65,
            linestyle="-",
            color=colour,
            alpha=0.95,
            marker="o",
            markevery=marker_step,
            markersize=2.8,
            markerfacecolor="white",
            markeredgecolor=colour,
            markeredgewidth=0.75,
            zorder=4,
        )

        best_epoch = _best_epoch_from_rows(rows)
        if best_epoch > 0:
            best_mapr = _value_near_epoch(epochs, mapr_values, best_epoch)
            if math.isfinite(best_mapr):
                mapr_axis.scatter(
                    [best_epoch],
                    [best_mapr],
                    s=32,
                    marker="D",
                    facecolor="white",
                    edgecolor=colour,
                    linewidth=1.2,
                    zorder=7,
                )

        fold_handles.append(
            Line2D(
                [0],
                [0],
                color=colour,
                linewidth=2.2,
                label=f"Fold {fold_number}",
            )
        )

    max_epoch = max(
        int(float(row["epoch"]))
        for rows in histories.values()
        for row in rows
    )
    _set_publication_axes(loss_axis, mapr_axis, max_epoch)
    loss_axis.set_title("Learning curves across identity folds", fontsize=11, pad=50)

    fold_legend = fig.legend(
        handles=fold_handles,
        loc="upper center",
        bbox_to_anchor=(0.50, 0.985),
        ncol=len(fold_handles),
        frameon=False,
        fontsize=8.8,
        handlelength=2.2,
        columnspacing=1.25,
        title="Identity fold (colour)",
        title_fontsize=8.8,
    )
    fig.add_artist(fold_legend)

    metric_handles = [
        Line2D(
            [0], [0], color="0.25", linewidth=1.3, alpha=0.45,
            label="Training loss"
        ),
        Line2D(
            [0], [0], color="0.25", linewidth=1.7, marker="o",
            markerfacecolor="white", markeredgecolor="0.25",
            markeredgewidth=0.8, markersize=3.5,
            label="Validation mAP@R"
        ),
        Line2D(
            [0], [0], color="0.25", linewidth=0, marker="D",
            markerfacecolor="white", markeredgecolor="0.25",
            markeredgewidth=1.1, markersize=4.5,
            label="Selected checkpoint"
        ),
    ]
    loss_axis.legend(
        handles=metric_handles,
        loc="upper center",
        bbox_to_anchor=(0.50, 1.085),
        ncol=3,
        frameon=False,
        fontsize=8.8,
        handlelength=2.3,
        columnspacing=1.25,
    )

    fig.subplots_adjust(left=0.09, right=0.91, bottom=0.13, top=0.70)
    _atomic_save_figure(
        fig,
        output_root / "all_folds_training_curves_loss_mapr.png",
        dpi=600,
    )
    if save_pdf:
        _atomic_save_figure(
            fig,
            output_root / "all_folds_training_curves_loss_mapr.pdf",
            dpi=300,
        )
    plt.close(fig)

    # ------------------------------------------------------------------
    # Cross-fold mean � one standard deviation in one plotting area
    # ------------------------------------------------------------------
    by_epoch_loss: Dict[int, List[float]] = defaultdict(list)
    by_epoch_mapr: Dict[int, List[float]] = defaultdict(list)
    for rows in histories.values():
        for row in rows:
            epoch = int(float(row["epoch"]))
            loss = finite_float(row.get("loss"))
            mapr = finite_float(row.get("val_image_mapr", row.get("val_image_map5")))
            if math.isfinite(loss):
                by_epoch_loss[epoch].append(loss)
            if math.isfinite(mapr):
                by_epoch_mapr[epoch].append(mapr)

    # Only epochs represented by at least two folds contribute to the mean � SD
    # figure; otherwise SD is not meaningful after early stopping removes folds.
    common_epochs = sorted(
        epoch
        for epoch in (set(by_epoch_loss) & set(by_epoch_mapr))
        if len(by_epoch_loss[epoch]) >= 2 and len(by_epoch_mapr[epoch]) >= 2
    )
    if not common_epochs:
        return

    mean_loss = np.asarray(
        [float(np.mean(by_epoch_loss[e])) for e in common_epochs], dtype=float
    )
    std_loss = np.asarray(
        [float(np.std(by_epoch_loss[e], ddof=1)) for e in common_epochs], dtype=float
    )
    mean_mapr = np.asarray(
        [float(np.mean(by_epoch_mapr[e])) for e in common_epochs], dtype=float
    )
    std_mapr = np.asarray(
        [float(np.std(by_epoch_mapr[e], ddof=1)) for e in common_epochs], dtype=float
    )

    mean_rows = [
        {
            "epoch": epoch,
            "num_folds_loss": len(by_epoch_loss[epoch]),
            "mean_training_loss": mean_loss[index],
            "std_training_loss": std_loss[index],
            "num_folds_mapr": len(by_epoch_mapr[epoch]),
            "mean_validation_mapr": mean_mapr[index],
            "std_validation_mapr": std_mapr[index],
        }
        for index, epoch in enumerate(common_epochs)
    ]
    write_csv(output_root / "mean_training_curves_by_epoch.csv", mean_rows)

    mean_fig, mean_loss_axis = plt.subplots(figsize=(7.35, 4.55))
    mean_mapr_axis = mean_loss_axis.twinx()

    loss_line, = mean_loss_axis.plot(
        common_epochs,
        mean_loss,
        color=LOSS_COLOR,
        linewidth=1.9,
        linestyle="-",
        label="Mean training loss",
        zorder=4,
    )
    mean_loss_axis.fill_between(
        common_epochs,
        np.maximum(0.0, mean_loss - std_loss),
        mean_loss + std_loss,
        color=LOSS_COLOR,
        alpha=0.13,
        linewidth=0,
        zorder=1,
    )

    marker_step = _sparse_marker_interval(len(common_epochs), target_markers=16)
    mapr_line, = mean_mapr_axis.plot(
        common_epochs,
        mean_mapr,
        color=MAPR_COLOR,
        linewidth=1.9,
        linestyle="-",
        marker="o",
        markevery=marker_step,
        markersize=3.2,
        markerfacecolor="white",
        markeredgecolor=MAPR_COLOR,
        markeredgewidth=0.85,
        label="Mean validation mAP@R",
        zorder=5,
    )
    mean_mapr_axis.fill_between(
        common_epochs,
        np.clip(mean_mapr - std_mapr, 0.0, 1.0),
        np.clip(mean_mapr + std_mapr, 0.0, 1.0),
        color=MAPR_COLOR,
        alpha=0.12,
        linewidth=0,
        zorder=2,
    )

    _set_publication_axes(mean_loss_axis, mean_mapr_axis, max(common_epochs))
    mean_loss_axis.set_title("Cross-fold learning curves", fontsize=11, pad=34)

    band_handle = Patch(
        facecolor="0.55",
        alpha=0.18,
        edgecolor="none",
        label="�1 SD",
    )
    mean_fig.legend(
        handles=[loss_line, mapr_line, band_handle],
        loc="upper center",
        bbox_to_anchor=(0.50, 0.985),
        ncol=3,
        frameon=False,
        fontsize=9,
        handlelength=2.5,
        columnspacing=1.5,
    )

    mean_fig.subplots_adjust(left=0.115, right=0.885, bottom=0.145, top=0.79)
    _atomic_save_figure(
        mean_fig,
        output_root / "mean_training_curves_loss_mapr.png",
        dpi=600,
    )
    if save_pdf:
        _atomic_save_figure(
            mean_fig,
            output_root / "mean_training_curves_loss_mapr.pdf",
            dpi=300,
        )
    plt.close(mean_fig)


# -----------------------------------------------------------------------------
# Dataset discovery and fold creation
# -----------------------------------------------------------------------------

def image_files(folder: Path) -> List[Path]:
    if not folder.is_dir():
        return []
    return sorted(
        path for path in folder.iterdir()
        if path.is_file() and path.suffix.lower() in IMAGE_EXTENSIONS
    )


def identities_in_split(data_root: Path, session: str, split: str) -> List[str]:
    split_root = data_root / session / split
    if not split_root.is_dir():
        raise FileNotFoundError(f"Missing dataset folder: {split_root}")
    return sorted(path.name for path in split_root.iterdir() if path.is_dir())


def validate_dataset(config: Config) -> Tuple[List[str], List[Dict]]:
    """Validate dataset structure without requiring equal shot counts.

    Fatal/structural checks:
      - required session/split folders must exist;
      - identity folders must match across required session/split folders;
      - no identity folder may be empty;
      - the common identity count should be 311 when strict mode is enabled.

    Image-count differences are audit warnings by default. They become fatal only
    with ``--strict_image_count``. All downstream loaders and metrics use every
    available image and support variable gallery/query counts per identity.
    """
    data_root = Path(config.data_root)
    # Validate only folders that this protocol actually reads. Future-session
    # pool folders are intentionally excluded because testing uses support only.
    required_pairs = set()
    for split in config.train_splits:
        required_pairs.add((config.source_session, split))
    required_pairs.add((config.source_session, config.gallery_split))
    required_pairs.add((config.validation_session, config.query_split))
    for session in config.test_sessions:
        required_pairs.add((session, config.query_split))
    required_pairs = sorted(required_pairs)

    reference_set: Optional[set] = None
    reference_name = ""
    count_rows: List[Dict] = []
    structural_problems: List[str] = []
    count_warnings: List[str] = []

    for session, split in required_pairs:
        ids = identities_in_split(data_root, session, split)
        current_set = set(ids)
        if reference_set is None:
            reference_set = current_set
            reference_name = f"{session}/{split}"
        elif current_set != reference_set:
            missing = sorted(reference_set - current_set)
            extra = sorted(current_set - reference_set)
            structural_problems.append(
                f"Identity mismatch in {session}/{split} relative to {reference_name}: "
                f"missing={missing[:20]}, extra={extra[:20]}"
            )

        for identity in ids:
            files = image_files(data_root / session / split / identity)
            num_images = len(files)
            count_rows.append(
                {
                    "session": session,
                    "split": split,
                    "identity": identity,
                    "num_images": num_images,
                    "expected_images": config.expected_images_per_split,
                    "count_matches_expected": int(
                        config.expected_images_per_split <= 0
                        or num_images == config.expected_images_per_split
                    ),
                }
            )

            if num_images == 0:
                structural_problems.append(
                    f"No supported image files found in {session}/{split}/{identity}"
                )
            elif (
                    session == config.source_session
                    and split == config.gallery_split
                    and config.gallery_images_per_identity > 0
                    and num_images < config.gallery_images_per_identity
            ):
                structural_problems.append(
                    f"Source gallery requires at least "
                    f"{config.gallery_images_per_identity} images, but found "
                    f"{num_images} in {session}/{split}/{identity}"
                )
            elif (
                    config.expected_images_per_split > 0
                    and num_images != config.expected_images_per_split
            ):
                count_warnings.append(
                    f"Expected {config.expected_images_per_split} images but found "
                    f"{num_images} in {session}/{split}/{identity}"
                )

    if reference_set is None:
        raise RuntimeError("No identities were found")

    if structural_problems:
        message = "\n".join(structural_problems[:100])
        if len(structural_problems) > 100:
            message += (
                f"\n... and {len(structural_problems) - 100} additional "
                "structural problems"
            )
        if config.strict_dataset:
            raise ValueError("Dataset structural validation failed:\n" + message)
        print("[DATA STRUCTURE WARNING]\n" + message)

    if count_warnings:
        message = "\n".join(count_warnings[:100])
        if len(count_warnings) > 100:
            message += (
                f"\n... and {len(count_warnings) - 100} additional count differences"
            )
        if config.strict_image_count:
            raise ValueError(
                "Dataset image-count validation failed:\n" + message
            )
        print(
            "[IMAGE COUNT WARNING] Variable non-zero image counts were found. "
            "They are accepted and all available images will be used.\n"
            + message
        )

    identities = sorted(reference_set)
    if len(identities) != 311:
        warning = f"Expected 311 common identities, found {len(identities)}"
        if config.strict_dataset:
            raise ValueError(warning)
        print(f"[DATA WARNING] {warning}")

    return identities, count_rows


def make_identity_folds(
        identities: Sequence[str], num_folds: int, seed: int
) -> List[List[str]]:
    shuffled = list(sorted(identities))
    rng = random.Random(seed)
    rng.shuffle(shuffled)
    folds = [[] for _ in range(num_folds)]
    for index, identity in enumerate(shuffled):
        folds[index % num_folds].append(identity)
    return [sorted(fold) for fold in folds]


def fold_roles(folds: Sequence[Sequence[str]], test_fold_index: int):
    num_folds = len(folds)
    val_fold_index = (test_fold_index + 1) % num_folds
    train_fold_indices = [
        index for index in range(num_folds)
        if index not in (test_fold_index, val_fold_index)
    ]
    train_ids = sorted(
        identity
        for index in train_fold_indices
        for identity in folds[index]
    )
    val_ids = sorted(folds[val_fold_index])
    test_ids = sorted(folds[test_fold_index])
    return train_fold_indices, val_fold_index, train_ids, val_ids, test_ids


def collect_records(
        data_root: Path,
        sessions: Sequence[str],
        splits: Sequence[str],
        identities: Sequence[str],
        max_images_per_identity: Optional[int] = None,
) -> List[ImageRecord]:
    records: List[ImageRecord] = []
    for session in sessions:
        for split in splits:
            for identity in identities:
                folder = data_root / session / split / identity
                files = image_files(folder)
                if not files:
                    raise FileNotFoundError(f"No images found in {folder}")
                if max_images_per_identity is not None and max_images_per_identity > 0:
                    if len(files) < max_images_per_identity:
                        raise ValueError(
                            f"Requested {max_images_per_identity} images from {folder}, "
                            f"but only {len(files)} are available"
                        )
                    # image_files() is sorted, so selection is reproducible.
                    files = files[:max_images_per_identity]
                records.extend(
                    ImageRecord(
                        path=str(path),
                        identity=identity,
                        session=session,
                        split=split,
                    )
                    for path in files
                )
    return records


# -----------------------------------------------------------------------------
# Dataloaders and model
# -----------------------------------------------------------------------------

def make_train_loader(
        config: Config,
        identities: Sequence[str],
) -> Tuple[DataLoader, Dict[str, int]]:
    mapping = {identity: index for index, identity in enumerate(sorted(identities))}
    records = collect_records(
        Path(config.data_root),
        sessions=[config.source_session],
        splits=config.train_splits,
        identities=identities,
    )
    dataset = FishDataset(
        records,
        mapping,
        transform=build_train_transform(config.img_size, style_dir=config.style_dir),
        return_metadata=False,
    )
    if config.pk_K > min(Counter(dataset.targets).values()):
        raise ValueError(
            f"pk_K={config.pk_K} exceeds the number of source images available "
            "for at least one training identity"
        )
    sampler = PKBatchSampler(labels=dataset.targets, P=config.pk_P, K=config.pk_K)
    loader = DataLoader(
        dataset,
        batch_sampler=sampler,
        num_workers=config.num_workers_train,
        pin_memory=torch.cuda.is_available(),
        persistent_workers=config.num_workers_train > 0,
    )
    return loader, mapping


def make_eval_loader(
        config: Config,
        session: str,
        split: str,
        identities: Sequence[str],
        max_images_per_identity: Optional[int] = None,
) -> DataLoader:
    mapping = {identity: index for index, identity in enumerate(sorted(identities))}
    records = collect_records(
        Path(config.data_root),
        sessions=[session],
        splits=[split],
        identities=identities,
        max_images_per_identity=max_images_per_identity,
    )
    dataset = FishDataset(
        records,
        mapping,
        transform=build_eval_transform(config.img_size),
        return_metadata=True,
    )
    return DataLoader(
        dataset,
        batch_size=config.batch_size,
        shuffle=False,
        num_workers=config.num_workers_eval,
        pin_memory=torch.cuda.is_available(),
        persistent_workers=config.num_workers_eval > 0,
    )


def build_model(num_train_classes: int, config: Config, device: torch.device):
    model = FishEncoder(num_classes=num_train_classes, out_dim=config.emb_dim)
    return model.to(device)


def build_optimizer(model: torch.nn.Module, config: Config):
    def is_norm(name: str) -> bool:
        lower = name.lower()
        return any(token in lower for token in ("norm", "bn", "ln", "gn"))

    decay, no_decay = [], []
    for name, parameter in model.named_parameters():
        if not parameter.requires_grad:
            continue
        if parameter.ndim == 1 or name.endswith(".bias") or is_norm(name):
            no_decay.append(parameter)
        else:
            decay.append(parameter)

    return optim.AdamW(
        [
            {"params": decay, "weight_decay": config.weight_decay, "lr": config.lr},
            {"params": no_decay, "weight_decay": 0.0, "lr": config.lr},
        ],
        betas=(0.9, 0.999),
        eps=1e-8,
    )


# -----------------------------------------------------------------------------
# Embedding extraction and retrieval evaluation
# -----------------------------------------------------------------------------

def amp_enabled(config: Config, device: torch.device) -> bool:
    return bool(config.amp and device.type == "cuda")


@torch.no_grad()
def collect_embeddings(
        model: FishEncoder,
        loader: DataLoader,
        device: torch.device,
        config: Config,
) -> EmbeddingSet:
    model.eval()
    embeddings: List[torch.Tensor] = []
    labels: List[torch.Tensor] = []
    paths: List[str] = []
    identities: List[str] = []

    for images, batch_labels, batch_paths, batch_ids in loader:
        images = images.to(device, non_blocking=True)
        with torch.amp.autocast(
                device_type=device.type,
                enabled=amp_enabled(config, device),
        ):
            batch_embeddings = model.forward_embed_bn(images)
        batch_embeddings = F.normalize(batch_embeddings.float(), dim=1)
        embeddings.append(batch_embeddings.cpu())
        labels.append(batch_labels.long().cpu())
        paths.extend(list(batch_paths))
        identities.extend(list(batch_ids))

    if not embeddings:
        raise RuntimeError("Embedding loader is empty")

    return EmbeddingSet(
        embeddings=torch.cat(embeddings, dim=0),
        labels=torch.cat(labels, dim=0),
        paths=paths,
        identities=identities,
    )


def average_precision_at_k(correct: torch.Tensor, num_relevant: int, k: int) -> float:
    correct = correct[:k].float()
    if num_relevant <= 0:
        return 0.0
    cumulative = torch.cumsum(correct, dim=0)
    ranks = torch.arange(1, correct.numel() + 1, dtype=torch.float32)
    precision = cumulative / ranks
    denominator = min(num_relevant, k)
    return float((precision * correct).sum().item() / max(1, denominator))


def first_true_rank(ranked_ids: Sequence[str], true_identity: str) -> int:
    for rank, identity in enumerate(ranked_ids, start=1):
        if identity == true_identity:
            return rank
    return len(ranked_ids) + 1


def build_prototypes(gallery: EmbeddingSet) -> Tuple[torch.Tensor, List[str]]:
    """Build one normalized gallery prototype per identity."""
    indices_by_id: Dict[str, List[int]] = defaultdict(list)
    for index, identity in enumerate(gallery.identities):
        indices_by_id[identity].append(index)

    prototype_ids = sorted(indices_by_id)
    prototypes = []
    for identity in prototype_ids:
        indices = indices_by_id[identity]
        identity_embeddings = F.normalize(
            gallery.embeddings[indices].float(), dim=1
        )
        center = identity_embeddings.mean(dim=0, keepdim=True)
        prototypes.append(F.normalize(center, dim=1).squeeze(0))
    return torch.stack(prototypes, dim=0), prototype_ids


def robust_trajectory_embedding(
        frame_embeddings: torch.Tensor,
        remove_outliers: int = 1,
        min_frames_for_removal: int = 4,
) -> Tuple[torch.Tensor, List[int], List[int], torch.Tensor]:
    """Aggregate a short trajectory into one robust normalized embedding.

    The consistency of each frame is its mean cosine similarity to all other
    frames from the same trajectory. When enough frames are available, the
    requested number of least-consistent frames is removed. The remaining
    embeddings are averaged and L2-normalized.

    Args:
        frame_embeddings: Tensor with shape [N, D].
        remove_outliers: Number of least-consistent frames to discard.
        min_frames_for_removal: Do not remove frames when N is below this value.

    Returns:
        trajectory_embedding: One normalized [D] embedding.
        kept_local_indices: Indices retained within the input trajectory.
        dropped_local_indices: Indices removed within the input trajectory.
        consistency: Per-frame mean cosine consistency, shape [N].
    """
    if frame_embeddings.ndim != 2 or frame_embeddings.shape[0] == 0:
        raise ValueError(
            "frame_embeddings must have shape [N, D] with N >= 1; "
            f"received {tuple(frame_embeddings.shape)}"
        )

    embeddings = F.normalize(frame_embeddings.float(), dim=1)
    num_frames = int(embeddings.shape[0])

    if num_frames == 1:
        return embeddings[0], [0], [], torch.ones(1, dtype=embeddings.dtype)

    pairwise_similarity = embeddings @ embeddings.T
    consistency = (
                          pairwise_similarity.sum(dim=1) - 1.0
                  ) / float(num_frames - 1)

    requested_remove = max(0, int(remove_outliers))
    if num_frames < max(1, int(min_frames_for_removal)):
        actual_remove = 0
    else:
        # Always retain at least one frame.
        actual_remove = min(requested_remove, num_frames - 1)

    order = torch.argsort(consistency, descending=True)
    num_keep = num_frames - actual_remove
    kept = order[:num_keep]
    dropped = order[num_keep:]

    trajectory = embeddings[kept].mean(dim=0, keepdim=True)
    trajectory = F.normalize(trajectory, dim=1).squeeze(0)

    return (
        trajectory,
        [int(index) for index in kept.tolist()],
        [int(index) for index in dropped.tolist()],
        consistency,
    )


def evaluate_reid(
        gallery: EmbeddingSet,
        query: EmbeddingSet,
        fold_number: int,
        phase: str,
        source_session: str,
        query_session: str,
        top_k: int = 5,
        trajectory_remove_outliers: int = 1,
        trajectory_min_frames_for_removal: int = 4,
) -> Tuple[ReIDMetrics, List[Dict], List[Dict]]:
    gallery_emb = F.normalize(gallery.embeddings.float(), dim=1)
    query_emb = F.normalize(query.embeddings.float(), dim=1)
    image_similarity = query_emb @ gallery_emb.T

    prototypes, prototype_ids = build_prototypes(gallery)
    prototype_similarity = query_emb @ prototypes.T
    prototype_index_by_id = {
        identity: index for index, identity in enumerate(prototype_ids)
    }

    num_gallery = gallery_emb.shape[0]
    gallery_num_identities = len(set(gallery.identities))
    query_num_identities = len(set(query.identities))
    image_order = image_similarity.argsort(dim=1, descending=True)
    proto_order = prototype_similarity.argsort(dim=1, descending=True)

    query_rows: List[Dict] = []
    proto_top1_by_true_id: Dict[str, List[str]] = defaultdict(list)
    query_indices_by_true_id: Dict[str, List[int]] = defaultdict(list)

    image_apr_values = []
    image_ap_values = []
    image_rank1_values = []
    image_hit_values = []
    image_recall_values = []
    image_mrr_values = []
    proto_rank1_values = []
    proto_hit_values = []
    proto_mrr_values = []

    for query_index, true_identity in enumerate(query.identities):
        ranked_image_indices = image_order[query_index].tolist()
        ranked_image_ids = [gallery.identities[index] for index in ranked_image_indices]
        image_true_rank = first_true_rank(ranked_image_ids, true_identity)
        image_correct = torch.tensor(
            [identity == true_identity for identity in ranked_image_ids],
            dtype=torch.bool,
        )
        num_relevant = sum(identity == true_identity for identity in gallery.identities)
        image_apr = average_precision_at_k(
            image_correct, num_relevant, min(num_relevant, num_gallery)
        )
        image_ap5 = average_precision_at_k(image_correct, num_relevant, top_k)
        image_hits5 = int(bool(image_correct[:top_k].any()))
        image_recall5 = float(image_correct[:top_k].sum().item() / max(1, num_relevant))
        image_rr5 = 1.0 / image_true_rank if image_true_rank <= top_k else 0.0

        ranked_proto_indices = proto_order[query_index].tolist()
        ranked_proto_ids = [prototype_ids[index] for index in ranked_proto_indices]
        proto_true_rank = first_true_rank(ranked_proto_ids, true_identity)
        proto_rr5 = 1.0 / proto_true_rank if proto_true_rank <= top_k else 0.0

        image_top_indices = ranked_image_indices[:top_k]
        proto_top_indices = ranked_proto_indices[:top_k]
        image_top_ids = [gallery.identities[index] for index in image_top_indices]
        image_top_scores = [
            float(image_similarity[query_index, index].item())
            for index in image_top_indices
        ]
        proto_top_ids = [prototype_ids[index] for index in proto_top_indices]
        proto_top_scores = [
            float(prototype_similarity[query_index, index].item())
            for index in proto_top_indices
        ]

        image_rank1 = int(image_top_ids[0] == true_identity)
        proto_rank1 = int(proto_top_ids[0] == true_identity)
        proto_hit5 = int(true_identity in proto_top_ids)

        image_apr_values.append(image_apr)
        image_ap_values.append(image_ap5)
        image_rank1_values.append(image_rank1)
        image_hit_values.append(image_hits5)
        image_recall_values.append(image_recall5)
        image_mrr_values.append(image_rr5)
        proto_rank1_values.append(proto_rank1)
        proto_hit_values.append(proto_hit5)
        proto_mrr_values.append(proto_rr5)

        proto_top1_by_true_id[true_identity].append(proto_top_ids[0])
        query_indices_by_true_id[true_identity].append(query_index)

        row = {
            "fold": fold_number,
            "phase": phase,
            "source_session": source_session,
            "query_session": query_session,
            "query_path": query.paths[query_index],
            "true_identity": true_identity,
            "gallery_num_identities": gallery_num_identities,
            "gallery_num_images": num_gallery,
            "query_num_identities": query_num_identities,
            "image_top1_identity": image_top_ids[0],
            "image_top1_similarity": image_top_scores[0],
            "image_rank1_correct": image_rank1,
            "image_true_rank": image_true_rank,
            "image_apr": image_apr,
            "image_ap5": image_ap5,
            "image_hit5": image_hits5,
            "image_recall5": image_recall5,
            "image_mrr5": image_rr5,
            "prototype_top1_identity": proto_top_ids[0],
            "prototype_top1_similarity": proto_top_scores[0],
            "prototype_rank1_correct": proto_rank1,
            "prototype_true_rank": proto_true_rank,
            "prototype_hit5": proto_hit5,
            "prototype_mrr5": proto_rr5,
        }
        for rank in range(top_k):
            image_id = image_top_ids[rank] if rank < len(image_top_ids) else ""
            image_score = (
                image_top_scores[rank]
                if rank < len(image_top_scores)
                else float("nan")
            )
            proto_id = proto_top_ids[rank] if rank < len(proto_top_ids) else ""
            proto_score = (
                proto_top_scores[rank]
                if rank < len(proto_top_scores)
                else float("nan")
            )
            row[f"image_top{rank + 1}_identity"] = image_id
            row[f"image_top{rank + 1}_similarity"] = image_score
            row[f"prototype_top{rank + 1}_identity"] = proto_id
            row[f"prototype_top{rank + 1}_similarity"] = proto_score
        query_rows.append(row)

    identity_rows: List[Dict] = []
    trajectory_correct_values = []
    trajectory_hit_values = []
    trajectory_mrr_values = []
    vote_correct_values = []
    mean_score_correct_values = []

    for true_identity in sorted(query_indices_by_true_id):
        indices = query_indices_by_true_id[true_identity]
        predictions = proto_top1_by_true_id[true_identity]

        # -------------------------------------------------------------
        # Legacy majority voting, retained only for comparison.
        # -------------------------------------------------------------
        counts = Counter(predictions)
        highest_count = max(counts.values())
        tied = sorted(
            identity for identity, count in counts.items()
            if count == highest_count
        )

        # -------------------------------------------------------------
        # Mean prototype score across every query frame, retained as an
        # additional comparison with the robust trajectory method.
        # -------------------------------------------------------------
        mean_scores = prototype_similarity[indices].mean(dim=0)
        mean_order = mean_scores.argsort(descending=True).tolist()
        mean_ranked_ids = [prototype_ids[index] for index in mean_order]
        mean_score_prediction = mean_ranked_ids[0]
        mean_score_true_rank = first_true_rank(mean_ranked_ids, true_identity)

        if len(tied) == 1:
            vote_prediction = tied[0]
        else:
            tied_scores = {
                identity: float(
                    mean_scores[prototype_index_by_id[identity]].item()
                )
                for identity in tied
            }
            vote_prediction = max(tied_scores, key=tied_scores.get)

        # -------------------------------------------------------------
        # Primary trajectory decision: reject the least-consistent frame
        # and retrieve once using one robust trajectory embedding.
        # -------------------------------------------------------------
        trajectory_embedding, kept_local, dropped_local, consistency = (
            robust_trajectory_embedding(
                query_emb[indices],
                remove_outliers=trajectory_remove_outliers,
                min_frames_for_removal=trajectory_min_frames_for_removal,
            )
        )
        trajectory_scores = trajectory_embedding @ prototypes.T
        trajectory_order = trajectory_scores.argsort(descending=True).tolist()
        trajectory_ranked_ids = [
            prototype_ids[index] for index in trajectory_order
        ]
        trajectory_prediction = trajectory_ranked_ids[0]
        trajectory_true_rank = first_true_rank(
            trajectory_ranked_ids, true_identity
        )
        trajectory_hit5 = int(true_identity in trajectory_ranked_ids[:top_k])
        trajectory_mrr5 = (
            1.0 / trajectory_true_rank
            if trajectory_true_rank <= top_k
            else 0.0
        )
        trajectory_correct = int(trajectory_prediction == true_identity)

        trajectory_top1_similarity = float(
            trajectory_scores[trajectory_order[0]].item()
        )
        trajectory_top2_similarity = (
            float(trajectory_scores[trajectory_order[1]].item())
            if len(trajectory_order) > 1
            else float("nan")
        )
        trajectory_margin = (
            trajectory_top1_similarity - trajectory_top2_similarity
            if math.isfinite(trajectory_top2_similarity)
            else float("nan")
        )

        kept_global_indices = [indices[local] for local in kept_local]
        dropped_global_indices = [indices[local] for local in dropped_local]
        kept_global_set = set(kept_global_indices)

        # Store the set-level decision and consistency on every frame row so
        # later visualization can show which frame was rejected.
        for local_index, global_index in enumerate(indices):
            query_rows[global_index]["trajectory_frame_consistency"] = float(
                consistency[local_index].item()
            )
            query_rows[global_index]["trajectory_frame_kept"] = int(
                global_index in kept_global_set
            )
            query_rows[global_index]["trajectory_prediction"] = (
                trajectory_prediction
            )
            query_rows[global_index]["trajectory_correct"] = trajectory_correct

        vote_correct = int(vote_prediction == true_identity)
        mean_score_correct = int(mean_score_prediction == true_identity)

        trajectory_correct_values.append(trajectory_correct)
        trajectory_hit_values.append(trajectory_hit5)
        trajectory_mrr_values.append(trajectory_mrr5)
        vote_correct_values.append(vote_correct)
        mean_score_correct_values.append(mean_score_correct)

        identity_rows.append(
            {
                "fold": fold_number,
                "phase": phase,
                "source_session": source_session,
                "query_session": query_session,
                "true_identity": true_identity,
                "gallery_num_identities": gallery_num_identities,
                "gallery_num_images": num_gallery,
                "query_num_identities": query_num_identities,
                "num_query_images": len(indices),
                "frame_prototype_rank1": float(
                    np.mean([
                        query_rows[index]["prototype_rank1_correct"]
                        for index in indices
                    ])
                ),
                # Recommended primary trajectory result.
                "trajectory_prediction": trajectory_prediction,
                "trajectory_correct": trajectory_correct,
                "trajectory_true_rank": trajectory_true_rank,
                "trajectory_hit5": trajectory_hit5,
                "trajectory_mrr5": trajectory_mrr5,
                "trajectory_top1_similarity": trajectory_top1_similarity,
                "trajectory_top2_similarity": trajectory_top2_similarity,
                "trajectory_margin": trajectory_margin,
                "trajectory_num_kept": len(kept_global_indices),
                "trajectory_num_dropped": len(dropped_global_indices),
                "trajectory_kept_paths": "|".join(
                    query.paths[index] for index in kept_global_indices
                ),
                "trajectory_dropped_paths": "|".join(
                    query.paths[index] for index in dropped_global_indices
                ),
                "trajectory_mean_consistency": float(consistency.mean().item()),
                "trajectory_min_consistency": float(consistency.min().item()),
                # Legacy results retained for direct comparison.
                "majority_vote_prediction": vote_prediction,
                "majority_vote_correct": vote_correct,
                "majority_vote_count": highest_count,
                "mean_score_prediction": mean_score_prediction,
                "mean_score_correct": mean_score_correct,
                "mean_score_true_rank": mean_score_true_rank,
            }
        )

    metrics = ReIDMetrics(
        image_mapr=float(np.mean(image_apr_values)),
        image_map5=float(np.mean(image_ap_values)),
        image_rank1=float(np.mean(image_rank1_values)),
        image_hit5=float(np.mean(image_hit_values)),
        image_recall5=float(np.mean(image_recall_values)),
        image_mrr5=float(np.mean(image_mrr_values)),
        proto_rank1=float(np.mean(proto_rank1_values)),
        proto_hit5=float(np.mean(proto_hit_values)),
        proto_mrr5=float(np.mean(proto_mrr_values)),
        trajectory_rank1=float(np.mean(trajectory_correct_values)),
        trajectory_hit5=float(np.mean(trajectory_hit_values)),
        trajectory_mrr5=float(np.mean(trajectory_mrr_values)),
        vote_rank1=float(np.mean(vote_correct_values)),
        mean_score_rank1=float(np.mean(mean_score_correct_values)),
        num_queries=len(query_rows),
        num_identities=len(identity_rows),
    )
    return metrics, query_rows, identity_rows


def metric_value(metrics: ReIDMetrics, name: str) -> float:
    aliases = {
        "mapr": "image_mapr",
        "map@r": "image_mapr",
        "map5": "image_map5",
        "rank1": "image_rank1",
        "proto_rank1": "proto_rank1",
        "prototype_rank1": "proto_rank1",
        "trajectory": "trajectory_rank1",
        "trajectory_r1": "trajectory_rank1",
    }
    name = aliases.get(name, name)
    if not hasattr(metrics, name):
        valid = ", ".join(asdict(metrics).keys())
        raise ValueError(f"Unknown selection metric {name!r}. Valid metrics: {valid}")
    return float(getattr(metrics, name))


@torch.no_grad()
def representation_geometry_metrics(
        query: EmbeddingSet,
        uniformity_t: float = 2.0,
) -> Dict[str, float]:
    """Compute validation alignment, uniformity, and effective rank.

    Alignment uses every unordered same-identity query pair. Uniformity uses
    every unordered validation-query pair. RankMe is the entropy-based
    effective rank of the uncentered, L2-normalized query embedding matrix.
    """
    z = F.normalize(query.embeddings.float(), dim=1)
    labels = query.labels.long()
    if z.shape[0] < 2:
        nan = float("nan")
        return {
            "alignment": nan,
            "uniformity": nan,
            "rankme": nan,
            "rankme_ratio": nan,
        }

    positive_sum = torch.zeros((), dtype=z.dtype)
    positive_count = 0
    for class_id in torch.unique(labels):
        class_embeddings = z[labels == class_id]
        if class_embeddings.shape[0] < 2:
            continue
        squared_distances = torch.pdist(class_embeddings, p=2).pow(2)
        positive_sum += squared_distances.sum()
        positive_count += squared_distances.numel()
    alignment = (
        positive_sum / positive_count
        if positive_count > 0
        else torch.tensor(float("nan"))
    )

    all_squared_distances = torch.pdist(z, p=2).pow(2)
    uniformity = torch.log(
        torch.exp(-float(uniformity_t) * all_squared_distances).mean()
    )

    singular_values = torch.linalg.svdvals(z)
    eps = torch.finfo(singular_values.dtype).eps
    spectrum = singular_values / singular_values.sum().clamp_min(eps)
    rankme = torch.exp(-(spectrum * spectrum.clamp_min(eps).log()).sum())
    rankme_ratio = rankme / max(1, min(z.shape))
    return {
        "alignment": float(alignment.item()),
        "uniformity": float(uniformity.item()),
        "rankme": float(rankme.item()),
        "rankme_ratio": float(rankme_ratio.item()),
    }


# -----------------------------------------------------------------------------
# Fold training
# -----------------------------------------------------------------------------

def safe_meter_average(meter: AvgMeter) -> float:
    value = getattr(meter, "avg", 0.0)
    return float(value) if math.isfinite(float(value)) else float("nan")


def train_one_fold(
        config: Config,
        fold_number: int,
        train_ids: Sequence[str],
        val_ids: Sequence[str],
        test_ids: Sequence[str],
        all_ids: Sequence[str],
        fold_dir: Path,
        device: torch.device,
) -> Tuple[Path, Dict]:
    validate_temporal_protocol(config)
    set_seed(config.seed + fold_number)
    fold_dir.mkdir(parents=True, exist_ok=True)
    checkpoint_path = fold_dir / "best_checkpoint.pt"
    history_path = fold_dir / "training_history.csv"

    train_loader, train_mapping = make_train_loader(config, train_ids)
    # Validation queries contain only validation identities, while the gallery
    # contains all identities available during model development. Held-out test
    # identities remain completely excluded from checkpoint selection.
    validation_gallery_ids = sorted(set(train_ids) | set(val_ids))

    val_gallery_loader = make_eval_loader(
        config,
        config.source_session,
        config.gallery_split,
        validation_gallery_ids,
        max_images_per_identity=config.gallery_images_per_identity,
    )

    val_query_loader = make_eval_loader(
        config,
        config.validation_session,
        config.query_split,
        val_ids,
    )

    model = build_model(len(train_mapping), config, device)
    optimizer = build_optimizer(model, config)
    iterations_per_epoch = len(train_loader)
    scheduler = CosineLRScheduler(
        optimizer,
        t_initial=max(1, config.epochs * iterations_per_epoch),
        lr_min=config.lr_min,
        warmup_t=max(0, config.warmup_epochs * iterations_per_epoch),
        warmup_lr_init=min(3e-5, config.lr),
        cycle_limit=1,
        t_in_epochs=False,
    )
    scaler = torch.amp.GradScaler(
        device=device.type,
        enabled=amp_enabled(config, device),
    )

    history_fields = [
        "fold", "epoch", "loss", "proto_triplet_loss", "triplet_loss",
        "ce_loss", "train_ce_top1", "positive_distance", "negative_distance",
        "distance_gap", "triplet_violation_fraction", "learning_rate",
        "gradient_norm", "epoch_time_sec", "images_per_sec", "peak_memory_mb",
        "val_image_mapr", "val_image_map5", "val_image_rank1", "val_image_hit5",
        "val_image_recall5", "val_image_mrr5", "val_proto_rank1",
        "val_proto_hit5", "val_proto_mrr5",
        "val_trajectory_rank1", "val_trajectory_hit5",
        "val_trajectory_mrr5", "val_vote_rank1",
        "val_mean_score_rank1", "val_alignment", "val_uniformity",
        "val_alignment_uniformity_score", "val_rankme", "val_rankme_ratio",
        "best_primary_observed", "selection_score", "selection_reason", "is_best",
        "epochs_without_improvement",
    ]
    periodic_test_path = fold_dir / "periodic_test_history.csv"
    periodic_test_fields = [
        "fold", "epoch", "source_session", "query_session",
        "image_mapr", "image_map5", "image_rank1", "image_hit5", "image_recall5",
        "image_mrr5", "proto_rank1", "proto_hit5", "proto_mrr5",
        "trajectory_rank1", "trajectory_hit5", "trajectory_mrr5",
        "vote_rank1", "mean_score_rank1", "num_queries", "num_identities",
        "used_for_model_selection",
    ]
    if history_path.exists():
        history_path.unlink()
    if periodic_test_path.exists():
        periodic_test_path.unlink()

    # Prepare periodic diagnostic test loaders once. Embeddings are recomputed
    # only at epochs divisible by config.test_every. Test metrics never affect
    # early stopping or the saved best checkpoint.
    periodic_test_gallery_loader = None
    periodic_test_query_loaders = {}
    if config.test_every > 0:
        periodic_gallery_ids = (
            all_ids if config.test_gallery_scope == "full" else test_ids
        )
        periodic_test_gallery_loader = make_eval_loader(
            config,
            config.source_session,
            config.gallery_split,
            periodic_gallery_ids,
            max_images_per_identity=config.gallery_images_per_identity,
        )
        periodic_test_query_loaders = {
            session: make_eval_loader(
                config, session, config.query_split, test_ids
            )
            for session in config.test_sessions
        }

    best_score = -float("inf")
    best_primary_observed = -float("inf")
    best_geometry_score = float("inf")
    best_rankme = -float("inf")
    best_alignment = float("nan")
    best_uniformity = float("nan")
    best_selection_reason = ""
    best_epoch = 0
    best_metrics: Optional[ReIDMetrics] = None
    epochs_without_improvement = 0
    global_iteration = 0

    print(
        f"\n[FOLD {fold_number}] train={len(train_ids)} IDs, "
        f"val={len(val_ids)} IDs, test={len(test_ids)} IDs"
    )
    print(
        f"[FOLD {fold_number}] train={config.source_session}/"
        f"{'+'.join(config.train_splits)} | "
        f"validation gallery={config.source_session}/{config.gallery_split} "
        f"({len(validation_gallery_ids)} train+validation IDs) -> "
        f"queries={config.validation_session}/{config.query_split} "
        f"({len(val_ids)} validation IDs)"
    )

    for epoch_index in range(config.epochs):
        epoch = epoch_index + 1
        model.train()
        warmup_gem_p(model, epoch_index, warmup=50, p_min=1.0, p_max=4.0)
        use_soft_triplet = epoch <= config.soft_triplet_epochs
        current_margin = config.tri_margin * min(
            1.0, epoch / max(1, config.soft_triplet_epochs)
        )

        if torch.cuda.is_available():
            torch.cuda.reset_peak_memory_stats()
        start_time = time.time()

        loss_meter = AvgMeter()
        proto_tri_meter = AvgMeter()
        trip_meter = AvgMeter()
        ce_meter = AvgMeter()
        accuracy_meter = AvgMeter()
        positive_meter = AvgMeter()
        negative_meter = AvgMeter()
        violation_meter = AvgMeter()
        lr_meter = AvgMeter()
        gradient_meter = AvgMeter()
        images_seen = 0

        optimizer.zero_grad(set_to_none=True)
        # Use the same output stream as normal print calls.  PyCharm can
        # otherwise display stderr-based tqdm bars before buffered stdout
        # summaries from the preceding epoch.
        progress = tqdm(
            enumerate(train_loader),
            total=len(train_loader),
            desc=f"Fold {fold_number} epoch {epoch}/{config.epochs}",
            leave=False,
            file=sys.stdout,
            dynamic_ncols=True,
            mininterval=0.2,
        )

        for step, (images, labels) in progress:
            images = images.to(device, non_blocking=True)
            labels = labels.to(device, non_blocking=True)
            batch_size = images.shape[0]
            images_seen += batch_size

            with torch.amp.autocast(
                    device_type=device.type,
                    enabled=amp_enabled(config, device),
            ):
                embeddings, logits = model.forward_with_logits(images, labels)
                embeddings = F.normalize(embeddings, dim=1)

                proto_tri_loss = prototypical_triplet_loss(
                    embeddings,
                    labels,
                    margin=config.proto_tri_margin,
                )
                if use_soft_triplet:
                    triplet_loss = soft_batch_hard_triplet_loss(
                        embeddings, labels, tau=0.5
                    )
                else:
                    triplet_loss = batch_hard_triplet_loss(
                        embeddings, labels, margin=current_margin
                    )
                ce_loss = F.cross_entropy(
                    logits.float(),
                    labels,
                    label_smoothing=config.label_smoothing,
                )
                total_loss = (
                        config.proto_tri_w * proto_tri_loss
                        + config.tri_w * triplet_loss
                        + config.ce_w * ce_loss
                )
                scaled_loss = total_loss / config.accum_steps

            if not torch.isfinite(scaled_loss):
                print(
                    f"[WARNING][fold {fold_number} epoch {epoch}] "
                    f"non-finite loss at step {step}; batch skipped"
                )
                optimizer.zero_grad(set_to_none=True)
                continue

            scaler.scale(scaled_loss).backward()
            should_step = (
                    (step + 1) % config.accum_steps == 0
                    or step + 1 == len(train_loader)
            )
            if should_step:
                scaler.unscale_(optimizer)
                gradient_norm = nn_utils.clip_grad_norm_(
                    model.parameters(), config.grad_clip
                )
                scaler.step(optimizer)
                scaler.update()
                optimizer.zero_grad(set_to_none=True)
                gradient_meter.update(float(gradient_norm))

            loss_meter.update(float(total_loss.item()), batch_size)
            proto_tri_meter.update(float(proto_tri_loss.item()), batch_size)
            trip_meter.update(float(triplet_loss.item()), batch_size)
            ce_meter.update(float(ce_loss.item()), batch_size)
            accuracy_meter.update(
                float((logits.argmax(dim=1) == labels).float().mean().item()),
                batch_size,
            )

            positive, negative, violation = triplet_mining_stats(
                embeddings.detach(), labels, config.tri_margin
            )
            if positive is not None:
                positive_meter.update(float(positive), batch_size)
                negative_meter.update(float(negative), batch_size)
                violation_meter.update(float(violation), batch_size)

            scheduler.step_update(global_iteration)
            global_iteration += 1
            learning_rate = current_lr(optimizer)
            lr_meter.update(float(learning_rate))
            progress.set_postfix(
                loss=f"{safe_meter_average(loss_meter):.4f}",
                lr=f"{learning_rate:.2e}",
            )

        # Explicitly close and flush the completed bar before validation and
        # before any epoch-summary line is printed.
        progress.close()
        sys.stdout.flush()

        epoch_time = time.time() - start_time
        peak_memory_mb = (
            torch.cuda.max_memory_allocated() / (1024 ** 2)
            if torch.cuda.is_available()
            else 0.0
        )

        # Causal source-session validation on identity-disjoint validation IDs.
        val_gallery = collect_embeddings(model, val_gallery_loader, device, config)
        val_query = collect_embeddings(model, val_query_loader, device, config)
        val_metrics, _, _ = evaluate_reid(
            gallery=val_gallery,
            query=val_query,
            fold_number=fold_number,
            phase="validation",
            source_session=config.source_session,
            query_session=config.validation_session,
            top_k=config.top_k,
            trajectory_remove_outliers=config.trajectory_remove_outliers,
            trajectory_min_frames_for_removal=(
                config.trajectory_min_frames_for_removal
            ),
        )
        selection_score = metric_value(val_metrics, config.selection_metric)
        geometry = representation_geometry_metrics(val_query)
        alignment = geometry["alignment"]
        uniformity = geometry["uniformity"]
        rankme = geometry["rankme"]
        rankme_ratio = geometry["rankme_ratio"]
        geometry_score = (
                config.alignment_weight * alignment
                + config.uniformity_weight * uniformity
        )

        if epoch >= config.min_epochs and math.isfinite(selection_score):
            best_primary_observed = max(best_primary_observed, selection_score)

        selection_reason = "not_selected"
        eligible = epoch >= config.min_epochs and math.isfinite(selection_score)
        primary_improved = (
                eligible
                and selection_score > best_score + config.early_stop_min_delta
        )
        within_saturation_band = (
                eligible
                and selection_score
                >= best_primary_observed - config.selection_map_tolerance
        )
        geometry_improved = (
                math.isfinite(geometry_score)
                and geometry_score < best_geometry_score - config.geometry_min_delta
        )
        geometry_tied = (
                math.isfinite(geometry_score)
                and abs(geometry_score - best_geometry_score)
                <= config.geometry_min_delta
        )
        rankme_improved = (
                math.isfinite(rankme)
                and rankme > best_rankme + config.rankme_min_delta
        )

        if primary_improved:
            improved = True
            selection_reason = "higher_primary_metric"
        elif within_saturation_band and geometry_improved:
            improved = True
            selection_reason = "primary_tie_lower_alignment_uniformity"
        elif within_saturation_band and geometry_tied and rankme_improved:
            improved = True
            selection_reason = "primary_geometry_tie_higher_rankme"
        else:
            improved = False

        if improved:
            best_score = selection_score
            best_geometry_score = geometry_score
            best_rankme = rankme
            best_alignment = alignment
            best_uniformity = uniformity
            best_selection_reason = selection_reason
            best_epoch = epoch
            best_metrics = val_metrics
            epochs_without_improvement = 0
            torch.save(
                {
                    "model": model.state_dict(),
                    "epoch": epoch,
                    "selection_metric": config.selection_metric,
                    "selection_score": selection_score,
                    "selection_reason": selection_reason,
                    "best_primary_observed": best_primary_observed,
                    "alignment": alignment,
                    "uniformity": uniformity,
                    "alignment_uniformity_score": geometry_score,
                    "rankme": rankme,
                    "rankme_ratio": rankme_ratio,
                    "validation_metrics": asdict(val_metrics),
                    "train_identity_to_label": train_mapping,
                    "train_identities": list(train_ids),
                    "validation_identities": list(val_ids),
                    "test_identities": list(test_ids),
                    "config": asdict(config),
                },
                checkpoint_path,
            )
        else:
            if epoch >= config.min_epochs:
                epochs_without_improvement += 1

        positive_avg = safe_meter_average(positive_meter)
        negative_avg = safe_meter_average(negative_meter)
        distance_gap = negative_avg - positive_avg
        history_row = {
            "fold": fold_number,
            "epoch": epoch,
            "loss": safe_meter_average(loss_meter),
            "proto_triplet_loss": safe_meter_average(proto_tri_meter),
            "triplet_loss": safe_meter_average(trip_meter),
            "ce_loss": safe_meter_average(ce_meter),
            "train_ce_top1": safe_meter_average(accuracy_meter),
            "positive_distance": positive_avg,
            "negative_distance": negative_avg,
            "distance_gap": distance_gap,
            "triplet_violation_fraction": safe_meter_average(violation_meter),
            "learning_rate": safe_meter_average(lr_meter),
            "gradient_norm": safe_meter_average(gradient_meter),
            "epoch_time_sec": epoch_time,
            "images_per_sec": images_seen / max(epoch_time, 1e-9),
            "peak_memory_mb": peak_memory_mb,
            "val_image_mapr": val_metrics.image_mapr,
            "val_image_map5": val_metrics.image_map5,
            "val_image_rank1": val_metrics.image_rank1,
            "val_image_hit5": val_metrics.image_hit5,
            "val_image_recall5": val_metrics.image_recall5,
            "val_image_mrr5": val_metrics.image_mrr5,
            "val_proto_rank1": val_metrics.proto_rank1,
            "val_proto_hit5": val_metrics.proto_hit5,
            "val_proto_mrr5": val_metrics.proto_mrr5,
            "val_trajectory_rank1": val_metrics.trajectory_rank1,
            "val_trajectory_hit5": val_metrics.trajectory_hit5,
            "val_trajectory_mrr5": val_metrics.trajectory_mrr5,
            "val_vote_rank1": val_metrics.vote_rank1,
            "val_mean_score_rank1": val_metrics.mean_score_rank1,
            "val_alignment": alignment,
            "val_uniformity": uniformity,
            "val_alignment_uniformity_score": geometry_score,
            "val_rankme": rankme,
            "val_rankme_ratio": rankme_ratio,
            "best_primary_observed": (
                best_primary_observed
                if math.isfinite(best_primary_observed)
                else float("nan")
            ),
            "selection_score": selection_score,
            "selection_reason": selection_reason,
            "is_best": int(improved),
            "epochs_without_improvement": epochs_without_improvement,
        }
        append_csv(history_path, history_row, history_fields)

        print(
            f"[FOLD {fold_number}][EPOCH {epoch:03d}] "
            f"loss={history_row['loss']:.4f} | "
            f"val mAP@R={val_metrics.image_mapr:.4f} | "
            f"mAP@5={val_metrics.image_map5:.4f} | "
            f"val R1={val_metrics.image_rank1:.4f} | "
            f"proto R1={val_metrics.proto_rank1:.4f} | "
            f"trajectory R1={val_metrics.trajectory_rank1:.4f} | "
            f"vote R1={val_metrics.vote_rank1:.4f} | "
            f"selection={selection_score:.4f} | "
            f"A+U={geometry_score:.5f} | RankMe={rankme:.2f} | "
            f"reason={selection_reason}"
            + (" [BEST]" if improved else ""),
            flush=True,
        )

        if (
                config.plot_every > 0
                and (epoch == 1 or epoch % config.plot_every == 0 or improved)
        ):
            plot_fold_training_curves(
                history_path=history_path,
                fold_dir=fold_dir,
                fold_number=fold_number,
                best_epoch=best_epoch,
                save_pdf=config.save_plot_pdf,
            )

        # Optional periodic diagnostic test, matching the previous baseline's
        # test_every behavior. This is deliberately placed after validation and
        # is not referenced anywhere in checkpoint selection.
        if (
                config.test_every > 0
                and epoch % config.test_every == 0
                and periodic_test_gallery_loader is not None
        ):
            current_test_gallery = collect_embeddings(
                model, periodic_test_gallery_loader, device, config
            )
            for test_session, test_query_loader in periodic_test_query_loaders.items():
                current_test_query = collect_embeddings(
                    model, test_query_loader, device, config
                )
                current_test_metrics, _, _ = evaluate_reid(
                    gallery=current_test_gallery,
                    query=current_test_query,
                    fold_number=fold_number,
                    phase="periodic_test_diagnostic",
                    source_session=config.source_session,
                    query_session=test_session,
                    top_k=config.top_k,
                    trajectory_remove_outliers=(
                        config.trajectory_remove_outliers
                    ),
                    trajectory_min_frames_for_removal=(
                        config.trajectory_min_frames_for_removal
                    ),
                )
                append_csv(
                    periodic_test_path,
                    {
                        "fold": fold_number,
                        "epoch": epoch,
                        "source_session": config.source_session,
                        "query_session": test_session,
                        **asdict(current_test_metrics),
                        "used_for_model_selection": 0,
                    },
                    periodic_test_fields,
                )
                print(
                    f"[FOLD {fold_number}][TEST@{epoch:03d} "
                    f"{config.source_session}->{test_session}] "
                    f"mAP@R={current_test_metrics.image_mapr:.4f} | "
                    f"mAP@5={current_test_metrics.image_map5:.4f} | "
                    f"image R1={current_test_metrics.image_rank1:.4f} | "
                    f"proto R1={current_test_metrics.proto_rank1:.4f} | "
                    f"trajectory R1={current_test_metrics.trajectory_rank1:.4f} | "
                    f"vote R1={current_test_metrics.vote_rank1:.4f}",
                    flush=True,
                )

        if (
                epoch >= config.min_epochs
                and epochs_without_improvement >= config.early_stop_patience
        ):
            print(
                f"[FOLD {fold_number}] Early stop at epoch {epoch}; "
                f"best epoch={best_epoch}, selected {config.selection_metric}="
                f"{best_score:.4f}, A+U={best_geometry_score:.5f}, "
                f"RankMe={best_rankme:.2f}"
            )
            break

    if not checkpoint_path.exists():
        # This only occurs if min_epochs exceeds the actual number of epochs.
        raise RuntimeError(
            f"No checkpoint was saved for fold {fold_number}. "
            "Set min_epochs <= epochs."
        )

    plot_fold_training_curves(
        history_path=history_path,
        fold_dir=fold_dir,
        fold_number=fold_number,
        best_epoch=best_epoch,
        save_pdf=config.save_plot_pdf,
    )

    summary = {
        "fold": fold_number,
        "best_epoch": best_epoch,
        "best_selection_score": best_score,
        "best_primary_observed": best_primary_observed,
        "selection_metric": config.selection_metric,
        "selection_reason": best_selection_reason,
        "best_alignment": best_alignment,
        "best_uniformity": best_uniformity,
        "best_alignment_uniformity_score": best_geometry_score,
        "best_rankme": best_rankme,
        "num_train_identities": len(train_ids),
        "num_validation_identities": len(val_ids),
        "num_test_identities": len(test_ids),
    }
    if best_metrics is not None:
        summary.update({f"best_val_{k}": v for k, v in asdict(best_metrics).items()})
    write_json(fold_dir / "training_summary.json", summary)
    return checkpoint_path, summary


# -----------------------------------------------------------------------------
# Best-checkpoint validation and temporal test
# -----------------------------------------------------------------------------

def load_best_model(
        checkpoint_path: Path,
        config: Config,
        device: torch.device,
) -> Tuple[FishEncoder, Dict]:
    checkpoint = torch.load(checkpoint_path, map_location=device)
    train_mapping = checkpoint["train_identity_to_label"]
    model = build_model(len(train_mapping), config, device)
    load_result = model.load_state_dict(checkpoint["model"], strict=True)
    if load_result.missing_keys or load_result.unexpected_keys:
        raise RuntimeError(
            f"Checkpoint mismatch: missing={load_result.missing_keys}, "
            f"unexpected={load_result.unexpected_keys}"
        )
    model.eval()
    return model, checkpoint


def evaluate_best_checkpoint(
        config: Config,
        fold_number: int,
        checkpoint_path: Path,
        train_ids: Sequence[str],
        val_ids: Sequence[str],
        test_ids: Sequence[str],
        all_ids: Sequence[str],
        fold_dir: Path,
        device: torch.device,
) -> Tuple[List[Dict], List[Dict], List[Dict]]:
    model, checkpoint = load_best_model(checkpoint_path, config, device)
    metric_rows: List[Dict] = []
    all_query_rows: List[Dict] = []
    all_identity_rows: List[Dict] = []

    # Recompute and save detailed validation output using the selected checkpoint.
    validation_gallery_ids = sorted(set(train_ids) | set(val_ids))

    val_gallery_loader = make_eval_loader(
        config,
        config.source_session,
        config.gallery_split,
        validation_gallery_ids,
        max_images_per_identity=config.gallery_images_per_identity,
    )

    val_query_loader = make_eval_loader(
        config,
        config.validation_session,
        config.query_split,
        val_ids,
    )
    val_gallery = collect_embeddings(model, val_gallery_loader, device, config)
    val_query = collect_embeddings(model, val_query_loader, device, config)
    val_metrics, val_query_rows, val_identity_rows = evaluate_reid(
        val_gallery,
        val_query,
        fold_number=fold_number,
        phase="validation",
        source_session=config.source_session,
        query_session=config.validation_session,
        top_k=config.top_k,
        trajectory_remove_outliers=config.trajectory_remove_outliers,
        trajectory_min_frames_for_removal=(
            config.trajectory_min_frames_for_removal
        ),
    )
    write_csv(fold_dir / "validation_query_results.csv", val_query_rows)
    write_csv(fold_dir / "validation_identity_results.csv", val_identity_rows)
    write_csv(
        fold_dir / "validation_metrics.csv",
        [{
            "fold": fold_number,
            "best_epoch": checkpoint["epoch"],
            "source_session": config.source_session,
            "query_session": config.validation_session,
            **asdict(val_metrics),
        }],
    )

    # Build the test gallery once. In the publication setting each held-out
    # query is ranked against all 311 enrolled identities, not only the local
    # 62/63-identity test fold. Test identities remain unseen by gradient-based
    # training; their S03 images are used only as enrollment references.
    test_gallery_ids = (
        list(all_ids) if config.test_gallery_scope == "full" else list(test_ids)
    )
    test_gallery_loader = make_eval_loader(
        config,
        config.source_session,
        config.gallery_split,
        test_gallery_ids,
        max_images_per_identity=config.gallery_images_per_identity,
    )
    test_gallery = collect_embeddings(model, test_gallery_loader, device, config)
    print(
        f"[FOLD {fold_number}][FINAL TEST] gallery_scope={config.test_gallery_scope} | "
        f"gallery_ids={len(set(test_gallery.identities))} | "
        f"gallery_images={len(test_gallery.identities)} | "
        f"held-out_query_ids={len(test_ids)}"
    )

    for test_session in config.test_sessions:
        query_loader = make_eval_loader(
            config, test_session, config.query_split, test_ids
        )
        query_set = collect_embeddings(model, query_loader, device, config)
        metrics, query_rows, identity_rows = evaluate_reid(
            test_gallery,
            query_set,
            fold_number=fold_number,
            phase="test",
            source_session=config.source_session,
            query_session=test_session,
            top_k=config.top_k,
            trajectory_remove_outliers=config.trajectory_remove_outliers,
            trajectory_min_frames_for_removal=(
                config.trajectory_min_frames_for_removal
            ),
        )
        metric_row = {
            "fold": fold_number,
            "best_epoch": checkpoint["epoch"],
            "source_session": config.source_session,
            "query_session": test_session,
            "gallery_scope": config.test_gallery_scope,
            "gallery_num_identities": len(set(test_gallery.identities)),
            "gallery_num_images": len(test_gallery.identities),
            "query_num_identities": len(set(query_set.identities)),
            **asdict(metrics),
        }
        metric_rows.append(metric_row)
        all_query_rows.extend(query_rows)
        all_identity_rows.extend(identity_rows)

        stem = f"test_{config.source_session}_to_{test_session}"
        write_csv(fold_dir / f"{stem}_query_results.csv", query_rows)
        write_csv(fold_dir / f"{stem}_identity_results.csv", identity_rows)
        write_csv(fold_dir / f"{stem}_metrics.csv", [metric_row])

        print(
            f"[FOLD {fold_number}][TEST {config.source_session}->{test_session}] "
            f"mAP@R={metrics.image_mapr:.4f} | "
            f"mAP@5={metrics.image_map5:.4f} | "
            f"image R1={metrics.image_rank1:.4f} | "
            f"proto R1={metrics.proto_rank1:.4f} | "
            f"trajectory R1={metrics.trajectory_rank1:.4f} | "
            f"vote R1={metrics.vote_rank1:.4f} | "
            f"mean-score R1={metrics.mean_score_rank1:.4f}"
        )

    write_csv(fold_dir / "all_test_session_metrics.csv", metric_rows)
    write_csv(fold_dir / "all_test_query_results.csv", all_query_rows)
    write_csv(fold_dir / "all_test_identity_results.csv", all_identity_rows)
    return metric_rows, all_query_rows, all_identity_rows


# -----------------------------------------------------------------------------
# Pooled summaries
# -----------------------------------------------------------------------------

def aggregate_results(
        config: Config,
        output_root: Path,
        metric_rows: Sequence[Dict],
        query_rows: Sequence[Dict],
        identity_rows: Sequence[Dict],
) -> None:
    write_csv(output_root / "all_folds_session_metrics.csv", metric_rows)
    write_csv(output_root / "all_folds_query_results.csv", query_rows)
    write_csv(output_root / "all_folds_identity_results.csv", identity_rows)

    aggregate_rows = []
    for session in config.test_sessions:
        session_queries = [
            row for row in query_rows if row["query_session"] == session
        ]
        session_identities = [
            row for row in identity_rows if row["query_session"] == session
        ]
        session_fold_metrics = [
            row for row in metric_rows if row["query_session"] == session
        ]
        if not session_queries:
            continue

        aggregate_rows.append(
            {
                "source_session": config.source_session,
                "query_session": session,
                "num_folds": len(session_fold_metrics),
                "num_queries": len(session_queries),
                "num_identities": len(session_identities),
                "gallery_scope": config.test_gallery_scope,
                "gallery_num_identities": int(max(
                    int(row.get("gallery_num_identities", 0))
                    for row in session_fold_metrics
                )),
                "gallery_num_images": int(max(
                    int(row.get("gallery_num_images", 0))
                    for row in session_fold_metrics
                )),
                "pooled_image_mapr": float(np.mean([
                    float(row["image_apr"]) for row in session_queries
                ])),
                "pooled_image_map5": float(np.mean([
                    float(row["image_ap5"]) for row in session_queries
                ])),
                "pooled_image_rank1": float(np.mean([
                    int(row["image_rank1_correct"]) for row in session_queries
                ])),
                "pooled_image_hit5": float(np.mean([
                    int(row["image_hit5"]) for row in session_queries
                ])),
                "pooled_image_recall5": float(np.mean([
                    float(row["image_recall5"]) for row in session_queries
                ])),
                "pooled_image_mrr5": float(np.mean([
                    float(row["image_mrr5"]) for row in session_queries
                ])),
                "pooled_proto_rank1": float(np.mean([
                    int(row["prototype_rank1_correct"]) for row in session_queries
                ])),
                "pooled_proto_hit5": float(np.mean([
                    int(row["prototype_hit5"]) for row in session_queries
                ])),
                "pooled_proto_mrr5": float(np.mean([
                    float(row["prototype_mrr5"]) for row in session_queries
                ])),
                "pooled_trajectory_rank1": float(np.mean([
                    int(row["trajectory_correct"]) for row in session_identities
                ])),
                "pooled_trajectory_hit5": float(np.mean([
                    int(row["trajectory_hit5"]) for row in session_identities
                ])),
                "pooled_trajectory_mrr5": float(np.mean([
                    float(row["trajectory_mrr5"]) for row in session_identities
                ])),
                "pooled_vote_rank1": float(np.mean([
                    int(row["majority_vote_correct"]) for row in session_identities
                ])),
                "pooled_mean_score_rank1": float(np.mean([
                    int(row["mean_score_correct"]) for row in session_identities
                ])),
                "fold_mean_image_mapr": float(np.mean([
                    float(row["image_mapr"]) for row in session_fold_metrics
                ])),
                "fold_std_image_mapr": float(np.std([
                    float(row["image_mapr"]) for row in session_fold_metrics
                ], ddof=1)) if len(session_fold_metrics) > 1 else 0.0,
                "fold_mean_image_map5": float(np.mean([
                    float(row["image_map5"]) for row in session_fold_metrics
                ])),
                "fold_std_image_map5": float(np.std([
                    float(row["image_map5"]) for row in session_fold_metrics
                ], ddof=1)) if len(session_fold_metrics) > 1 else 0.0,
                "fold_mean_proto_rank1": float(np.mean([
                    float(row["proto_rank1"]) for row in session_fold_metrics
                ])),
                "fold_std_proto_rank1": float(np.std([
                    float(row["proto_rank1"]) for row in session_fold_metrics
                ], ddof=1)) if len(session_fold_metrics) > 1 else 0.0,
                "fold_mean_trajectory_rank1": float(np.mean([
                    float(row["trajectory_rank1"]) for row in session_fold_metrics
                ])),
                "fold_std_trajectory_rank1": float(np.std([
                    float(row["trajectory_rank1"]) for row in session_fold_metrics
                ], ddof=1)) if len(session_fold_metrics) > 1 else 0.0,
                "fold_mean_vote_rank1": float(np.mean([
                    float(row["vote_rank1"]) for row in session_fold_metrics
                ])),
                "fold_std_vote_rank1": float(np.std([
                    float(row["vote_rank1"]) for row in session_fold_metrics
                ], ddof=1)) if len(session_fold_metrics) > 1 else 0.0,
            }
        )

    write_csv(output_root / "aggregate_session_metrics.csv", aggregate_rows)

    # Verify that every identity appears exactly once as test identity per session.
    coverage_rows = []
    for session in config.test_sessions:
        counts = Counter(
            row["true_identity"]
            for row in identity_rows
            if row["query_session"] == session
        )
        duplicates = sorted(identity for identity, count in counts.items() if count != 1)
        coverage_rows.append(
            {
                "query_session": session,
                "unique_test_identities": len(counts),
                "identities_not_exactly_once": len(duplicates),
                "problem_identities": "|".join(duplicates),
            }
        )
    write_csv(output_root / "test_identity_coverage.csv", coverage_rows)


# -----------------------------------------------------------------------------
# Main orchestration
# -----------------------------------------------------------------------------

def run(config: Config) -> None:
    validate_temporal_protocol(config)
    output_root = Path(config.output_root)

    folds_requested = (
        set(config.folds_to_run)
        if config.folds_to_run
        else set(range(1, config.num_folds + 1))
    )
    invalid_folds = sorted(
        fold for fold in folds_requested
        if fold < 1 or fold > config.num_folds
    )
    if invalid_folds:
        raise ValueError(f"Invalid fold numbers: {invalid_folds}")

    if config.plots_only:
        if not output_root.exists():
            raise FileNotFoundError(
                f"Cannot use --plots_only because output directory does not exist: {output_root}"
            )
        for fold_number in sorted(folds_requested):
            fold_dir = output_root / f"fold_{fold_number:02d}"
            history_path = fold_dir / "training_history.csv"
            best_epoch = 0
            summary_path = fold_dir / "training_summary.json"
            if summary_path.exists():
                with summary_path.open("r", encoding="utf-8") as handle:
                    best_epoch = int(json.load(handle).get("best_epoch", 0))
            plot_fold_training_curves(
                history_path=history_path,
                fold_dir=fold_dir,
                fold_number=fold_number,
                best_epoch=best_epoch,
                save_pdf=config.save_plot_pdf,
            )
        save_all_fold_training_curves(
            output_root=output_root,
            fold_numbers=sorted(folds_requested),
            save_pdf=config.save_plot_pdf,
        )
        print(f"[PLOTS ONLY] Curves saved under: {output_root}")
        return

    if output_root.exists() and config.overwrite:
        shutil.rmtree(output_root)
    output_root.mkdir(parents=True, exist_ok=True)

    set_seed(config.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"[DEVICE] {device}")

    identities, count_rows = validate_dataset(config)
    write_csv(output_root / "dataset_image_counts.csv", count_rows)
    write_json(output_root / "run_config.json", asdict(config))

    folds = make_identity_folds(identities, config.num_folds, config.seed)
    assignment_rows = []
    for fold_index, fold_ids in enumerate(folds):
        for identity in fold_ids:
            assignment_rows.append(
                {
                    "identity": identity,
                    "identity_fold": fold_index + 1,
                }
            )
    write_csv(output_root / "identity_fold_assignments.csv", assignment_rows)

    all_metric_rows: List[Dict] = []
    all_query_rows: List[Dict] = []
    all_identity_rows: List[Dict] = []
    fold_summaries: List[Dict] = []

    for test_fold_index in range(config.num_folds):
        fold_number = test_fold_index + 1
        if fold_number not in folds_requested:
            continue

        (
            train_fold_indices,
            val_fold_index,
            train_ids,
            val_ids,
            test_ids,
        ) = fold_roles(folds, test_fold_index)

        fold_dir = output_root / f"fold_{fold_number:02d}"
        fold_dir.mkdir(parents=True, exist_ok=True)
        role_rows = []
        for identity in train_ids:
            role_rows.append({"identity": identity, "role": "train"})
        for identity in val_ids:
            role_rows.append({"identity": identity, "role": "validation"})
        for identity in test_ids:
            role_rows.append({"identity": identity, "role": "test"})
        write_csv(fold_dir / "identity_roles.csv", role_rows)
        write_json(
            fold_dir / "fold_definition.json",
            {
                "fold": fold_number,
                "test_identity_fold": test_fold_index + 1,
                "validation_identity_fold": val_fold_index + 1,
                "training_identity_folds": [index + 1 for index in train_fold_indices],
                "num_train_identities": len(train_ids),
                "num_validation_identities": len(val_ids),
                "num_test_identities": len(test_ids),
                "validation_gallery_scope": "train_plus_validation",
                "validation_gallery_identities": len(set(train_ids) | set(val_ids)),
                "test_gallery_scope": config.test_gallery_scope,
                "test_gallery_identities": (
                    len(identities) if config.test_gallery_scope == "full"
                    else len(test_ids)
                ),
            },
        )

        checkpoint_path = fold_dir / "best_checkpoint.pt"
        summary_path = fold_dir / "training_summary.json"
        if checkpoint_path.exists() and summary_path.exists() and not config.overwrite:
            print(f"[FOLD {fold_number}] Reusing existing checkpoint: {checkpoint_path}")
            with summary_path.open("r", encoding="utf-8") as handle:
                training_summary = json.load(handle)
        else:
            checkpoint_path, training_summary = train_one_fold(
                config=config,
                fold_number=fold_number,
                train_ids=train_ids,
                val_ids=val_ids,
                test_ids=test_ids,
                all_ids=identities,
                fold_dir=fold_dir,
                device=device,
            )

        metric_rows, query_rows, identity_rows = evaluate_best_checkpoint(
            config=config,
            fold_number=fold_number,
            checkpoint_path=checkpoint_path,
            train_ids=train_ids,
            val_ids=val_ids,
            test_ids=test_ids,
            all_ids=identities,
            fold_dir=fold_dir,
            device=device,
        )
        all_metric_rows.extend(metric_rows)
        all_query_rows.extend(query_rows)
        all_identity_rows.extend(identity_rows)
        fold_summaries.append(training_summary)

    write_csv(output_root / "fold_training_summaries.csv", fold_summaries)
    save_all_fold_training_curves(
        output_root=output_root,
        fold_numbers=sorted(folds_requested),
        save_pdf=config.save_plot_pdf,
    )
    aggregate_results(
        config,
        output_root,
        all_metric_rows,
        all_query_rows,
        all_identity_rows,
    )

    print("\n[DONE]")
    print(f"Results: {output_root}")
    print(f"Main summary: {output_root / 'aggregate_session_metrics.csv'}")
    print(f"All query results: {output_root / 'all_folds_query_results.csv'}")
    print(f"All identity results: {output_root / 'all_folds_identity_results.csv'}")
    print("Primary trajectory metric: pooled_trajectory_rank1")


def parse_args() -> Config:
    defaults = Config()
    parser = argparse.ArgumentParser(
        description="Five-fold identity-disjoint temporal fish Re-ID baseline"
    )
    parser.add_argument("--data_root", default=defaults.data_root)
    parser.add_argument("--output_root", default=defaults.output_root)
    parser.add_argument("--source_session", default=defaults.source_session)
    parser.add_argument("--validation_session", default=defaults.validation_session)
    parser.add_argument(
        "--test_sessions", nargs="+", default=list(defaults.test_sessions)
    )
    parser.add_argument(
        "--train_splits", nargs="+", default=list(defaults.train_splits),
        choices=["pool", "support"],
    )
    parser.add_argument("--gallery_split", default=defaults.gallery_split)
    parser.add_argument("--query_split", default=defaults.query_split)
    parser.add_argument(
        "--gallery_images_per_identity",
        type=int,
        default=defaults.gallery_images_per_identity,
        help=(
            "Fixed number of source-session gallery images per identity. "
            "Default 5; use 0 to use all available images."
        ),
    )
    parser.add_argument(
        "--test_gallery_scope",
        choices=["full", "fold"],
        default=defaults.test_gallery_scope,
        help=(
            "'full' ranks held-out test queries against all source-session "
            "identities (311-way); 'fold' uses only the local 62/63 test IDs."
        ),
    )
    parser.add_argument("--num_folds", type=int, default=defaults.num_folds)
    parser.add_argument("--seed", type=int, default=defaults.seed)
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
    parser.add_argument(
        "--proto_tri_margin", type=float, default=defaults.proto_tri_margin
    )
    parser.add_argument("--tri_w", type=float, default=defaults.tri_w)
    parser.add_argument("--tri_margin", type=float, default=defaults.tri_margin)
    parser.add_argument("--ce_w", type=float, default=defaults.ce_w)
    parser.add_argument(
        "--label_smoothing", type=float, default=defaults.label_smoothing
    )
    parser.add_argument(
        "--early_stop_patience", type=int, default=defaults.early_stop_patience
    )
    parser.add_argument(
        "--early_stop_min_delta", type=float, default=defaults.early_stop_min_delta
    )
    parser.add_argument("--min_epochs", type=int, default=defaults.min_epochs)
    parser.add_argument(
        "--selection_map_tolerance",
        type=float,
        default=defaults.selection_map_tolerance,
        help=(
            "Primary-metric tolerance used to identify saturated checkpoints "
            "eligible for geometry tie-breaking."
        ),
    )
    parser.add_argument(
        "--geometry_min_delta",
        type=float,
        default=defaults.geometry_min_delta,
    )
    parser.add_argument(
        "--rankme_min_delta",
        type=float,
        default=defaults.rankme_min_delta,
    )
    parser.add_argument(
        "--alignment_weight",
        type=float,
        default=defaults.alignment_weight,
    )
    parser.add_argument(
        "--uniformity_weight",
        type=float,
        default=defaults.uniformity_weight,
    )
    parser.add_argument(
        "--test_every",
        type=int,
        default=defaults.test_every,
        help=(
            "Reserved for backward CLI compatibility. Strict causal runs "
            "require 0; positive values are rejected."
        ),
    )
    parser.add_argument(
        "--trajectory_remove_outliers",
        type=int,
        default=defaults.trajectory_remove_outliers,
        help=(
            "Number of least-consistent query frames removed before forming "
            "the trajectory embedding. Recommended: 1 for five-frame tracks; "
            "use 0 for ordinary mean-score aggregation."
        ),
    )
    parser.add_argument(
        "--trajectory_min_frames_for_removal",
        type=int,
        default=defaults.trajectory_min_frames_for_removal,
        help=(
            "Minimum number of query frames required before outlier removal "
            "is allowed. Default: 4."
        ),
    )
    parser.add_argument(
        "--selection_metric", default=defaults.selection_metric,
        choices=[
            "image_mapr", "image_map5", "image_rank1", "image_hit5", "image_mrr5",
            "proto_rank1", "proto_hit5", "proto_mrr5",
            "trajectory_rank1", "trajectory_hit5", "trajectory_mrr5",
            "vote_rank1", "mean_score_rank1",
        ],
    )
    parser.add_argument(
        "--plot_every",
        type=int,
        default=defaults.plot_every,
        help=(
            "Update each fold's loss + validation mAP@R PNG/PDF every N epochs. "
            "Use 0 to plot only after the fold finishes."
        ),
    )
    parser.add_argument(
        "--no_plot_pdf",
        action="store_true",
        help="Save PNG plots only and skip PDF copies.",
    )
    parser.add_argument(
        "--plots_only",
        action="store_true",
        help=(
            "Read existing fold_XX/training_history.csv files and regenerate all "
            "loss/mAP@R plots without training or testing."
        ),
    )
    parser.add_argument(
        "--num_workers_train", type=int, default=defaults.num_workers_train
    )
    parser.add_argument(
        "--num_workers_eval", type=int, default=defaults.num_workers_eval
    )
    parser.add_argument("--style_dir", default=defaults.style_dir)
    parser.add_argument("--top_k", type=int, default=defaults.top_k)
    parser.add_argument(
        "--expected_images_per_split",
        type=int,
        default=defaults.expected_images_per_split,
    )
    parser.add_argument(
        "--folds_to_run", nargs="*", type=int, default=list(defaults.folds_to_run),
        help="Optional 1-based fold numbers, e.g. --folds_to_run 1 2",
    )
    parser.add_argument(
        "--non_strict_dataset", action="store_true",
        help=(
            "Warn instead of stopping for structural problems such as identity "
            "mismatches. Variable non-zero image counts are already accepted."
        ),
    )
    parser.add_argument(
        "--strict_image_count", action="store_true",
        help=(
            "Require every identity/session/split to contain exactly "
            "--expected_images_per_split images. By default count differences "
            "are only reported as warnings."
        ),
    )
    parser.add_argument("--no_amp", action="store_true")
    parser.add_argument("--overwrite", action="store_true")

    args = parser.parse_args()
    return Config(
        data_root=args.data_root,
        output_root=args.output_root,
        source_session=args.source_session,
        validation_session=args.validation_session,
        test_sessions=tuple(args.test_sessions),
        train_splits=tuple(args.train_splits),
        gallery_split=args.gallery_split,
        query_split=args.query_split,
        gallery_images_per_identity=args.gallery_images_per_identity,
        test_gallery_scope=args.test_gallery_scope,
        num_folds=args.num_folds,
        seed=args.seed,
        expected_images_per_split=args.expected_images_per_split,
        strict_dataset=not args.non_strict_dataset,
        strict_image_count=args.strict_image_count,
        epochs=args.epochs,
        batch_size=args.batch_size,
        pk_P=args.pk_P,
        pk_K=args.pk_K,
        emb_dim=args.emb_dim,
        img_size=args.img_size,
        lr=args.lr,
        lr_min=args.lr_min,
        weight_decay=args.weight_decay,
        warmup_epochs=args.warmup_epochs,
        accum_steps=args.accum_steps,
        grad_clip=args.grad_clip,
        proto_tri_w=args.proto_tri_w,
        proto_tri_margin=args.proto_tri_margin,
        tri_w=args.tri_w,
        tri_margin=args.tri_margin,
        ce_w=args.ce_w,
        label_smoothing=args.label_smoothing,
        early_stop_patience=args.early_stop_patience,
        early_stop_min_delta=args.early_stop_min_delta,
        min_epochs=args.min_epochs,
        selection_metric=args.selection_metric,
        selection_map_tolerance=args.selection_map_tolerance,
        geometry_min_delta=args.geometry_min_delta,
        rankme_min_delta=args.rankme_min_delta,
        alignment_weight=args.alignment_weight,
        uniformity_weight=args.uniformity_weight,
        test_every=max(0, args.test_every),
        plot_every=max(0, args.plot_every),
        save_plot_pdf=not args.no_plot_pdf,
        plots_only=args.plots_only,
        num_workers_train=args.num_workers_train,
        num_workers_eval=args.num_workers_eval,
        amp=not args.no_amp,
        style_dir=args.style_dir,
        top_k=args.top_k,
        trajectory_remove_outliers=max(0, args.trajectory_remove_outliers),
        trajectory_min_frames_for_removal=max(1, args.trajectory_min_frames_for_removal),
        folds_to_run=tuple(args.folds_to_run),
        overwrite=args.overwrite,
    )


if __name__ == "__main__":
    run(parse_args())
