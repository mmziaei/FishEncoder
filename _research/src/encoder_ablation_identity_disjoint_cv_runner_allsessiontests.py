#!/usr/bin/env python3
"""Encoder ablation runner for causal per-source temporal evaluations.

The runner executes the same causal identity-disjoint temporal CV protocol for
every encoder variant at every source session:

* train/validate on S03, then test on S04, S05, S06 and S07;
* train/validate on S04, then test on S05, S06 and S07;
* train/validate on S05, then test on S06 and S07;
* train/validate on S06, then test on S07.

Every update is stored under ``<out_root>/train_<source>_val_<source>/<variant>``.
Each source-session model is trained independently. This is a PST-style encoder
ablation, not a CST/continual-learning implementation with replay or teachers.
The script also creates per-update summaries, global summaries averaged over all
updates, temporal-gap summaries, inference-complexity measurements, and complete
training/convergence telemetry.

Training telemetry
------------------
The runner dynamically wraps the base CV script's single-epoch training function
when one is exposed. This records epoch duration, effective and unique training
images, throughput, and peak GPU memory without changing the training algorithm.
Best-checkpoint and stopping epochs are additionally recovered from checkpoints,
history CSV files, and JSON summaries. Every reported field includes a source
column so estimated or unavailable values are never silently presented as exact.

Direct PyCharm use
------------------
Save this file under the project ``src`` directory, verify the editable defaults,
and press Run. No command-line arguments are required.

Default computational load
--------------------------
Six variants x four temporal updates x five folds = 120 fold trainings. Run a
smoke test first with ``--folds_to_run 1`` and optionally one update with
``--updates_to_run S03``.
"""

from __future__ import annotations

import argparse
import csv
import functools
import importlib.util
import inspect
import json
import math
import os
import random
import re
import sys
import time
from dataclasses import asdict, dataclass, field, fields
from pathlib import Path
from typing import Any, Dict, Iterable, List, Mapping, Optional, Sequence, Tuple

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

# -----------------------------------------------------------------------------
# Repository-relative defaults.
# -----------------------------------------------------------------------------
THIS_FILE = Path(__file__).resolve()
THIS_DIR = THIS_FILE.parent
INFERRED_PROJECT_ROOT = THIS_DIR.parent if THIS_DIR.name == "src" else THIS_DIR

DEFAULT_PROJECT_ROOT = INFERRED_PROJECT_ROOT
DEFAULT_DATA_ROOT = DEFAULT_PROJECT_ROOT / "data"
DEFAULT_OUT_ROOT = (
    DEFAULT_PROJECT_ROOT
    / "outputs"
    / "encoder_ablation_causal_saturation_aware_v2"
)

# Robust trajectory evaluation is mandatory for this ablation runner.
DEFAULT_CV_SCRIPT: Optional[Path] = (
    THIS_DIR / "causal_identity_disjoint_temporal_cv_rankme.py"
)
DEFAULT_SESSION_SEQUENCE = ("S03", "S04", "S05", "S06", "S07")
DEFAULT_FIRST_SOURCE_SESSION = "S03"
DEFAULT_LAST_SOURCE_SESSION = "S06"

# DEFAULT_VARIANTS = (
#     "orig_gap",
#     "orig_gem_bn",
#     "s8_gem_bn",
#     "s8_fusion_gem_bn",
#     "s8_mixstyle_gem_bn",
#     "fishencoder_full",
# )
DEFAULT_VARIANTS = (
    "fishencoder_full",
    "s8_mixstyle_gem_bn",
    "s8_fusion_gem_bn",
    "s8_gem_bn",
    "orig_gem_bn",
    "orig_gap",
)

# -----------------------------------------------------------------------------
# Project import setup.
# -----------------------------------------------------------------------------
for candidate_root in (INFERRED_PROJECT_ROOT, DEFAULT_PROJECT_ROOT):
    if candidate_root.exists() and str(candidate_root) not in sys.path:
        sys.path.insert(0, str(candidate_root))

try:
    import timm
except Exception as exc:  # pragma: no cover - environment dependent
    raise RuntimeError(
        "Could not import timm. Activate the same environment used for training."
    ) from exc

try:
    from src.augmentations import MixStyle
except Exception:
    class MixStyle(nn.Module):
        """No-op fallback used only when the project MixStyle cannot be imported."""

        def __init__(self, *args, **kwargs):
            super().__init__()

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            return x


# -----------------------------------------------------------------------------
# Ablation-ready encoder.
# -----------------------------------------------------------------------------
class GeM(nn.Module):
    """Channel-wise generalized mean pooling."""

    def __init__(self, in_dim: int, p: float = 3.0, eps: float = 1e-6):
        super().__init__()
        self.p = nn.Parameter(torch.full((in_dim,), float(p)))
        self.eps = float(eps)
        self.in_dim = int(in_dim)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        p = self.p.clamp(1.0, 6.0).view(1, self.in_dim, 1, 1)
        x = x.clamp(min=self.eps).pow(p)
        x = F.adaptive_avg_pool2d(x, output_size=(1, 1))
        return x.pow(1.0 / p)


class AvgPoolWithFakeP(nn.Module):
    """GAP replacement that remains compatible with ``warmup_gem_p``."""

    def __init__(self, in_dim: int):
        super().__init__()
        self.p = nn.Parameter(torch.ones(in_dim), requires_grad=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return F.adaptive_avg_pool2d(x, output_size=(1, 1))


class AdaCos(nn.Module):
    """AdaCos-style classifier compatible with the existing trainer API."""

    def __init__(
            self,
            in_dim: int,
            n_classes: int,
            m: float = 0.2,
            init_s: float = 30.0,
    ):
        super().__init__()
        self.weight = nn.Parameter(torch.empty(n_classes, in_dim))
        nn.init.xavier_normal_(self.weight)
        self.s = float(init_s)
        self.m = float(m)

    @torch.no_grad()
    def set_scale(self, scale: float) -> None:
        self.s = float(scale)

    @torch.no_grad()
    def set_margin(self, margin: float) -> None:
        self.m = float(margin)

    def forward(
            self,
            x: torch.Tensor,
            labels: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        x = F.normalize(x, dim=1)
        weight = F.normalize(self.weight, dim=1)
        cosine = x @ weight.t()

        if labels is not None:
            one_hot = torch.zeros_like(cosine)
            one_hot.scatter_(1, labels.view(-1, 1), 1.0)
            cosine_for_logits = cosine - one_hot * self.m
        else:
            cosine_for_logits = cosine

        # Keep the scale update stable and independent of the target margin.
        with torch.no_grad():
            batch_size = x.shape[0]
            theta = torch.acos(cosine.clamp(-1.0 + 1e-7, 1.0 - 1e-7))
            theta_med = float(torch.median(theta).item())
            denominator = max(math.cos(min(math.pi / 4.0, theta_med)), 1e-6)
            self.s = math.log(max(batch_size - 1, 2)) / denominator

        return self.s * cosine_for_logits


class GlobalContext(nn.Module):
    def __init__(self, channels: int, reduction: int = 4):
        super().__init__()
        hidden = max(channels // reduction, 16)
        self.fc1 = nn.Conv2d(channels, hidden, kernel_size=1, bias=False)
        self.act = nn.SiLU(inplace=True)
        self.fc2 = nn.Conv2d(hidden, channels, kernel_size=1, bias=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        pooled = x.mean(dim=(2, 3), keepdim=True)
        gate = torch.sigmoid(self.fc2(self.act(self.fc1(pooled))))
        return x * gate


class HighResFusion(nn.Module):
    """Fuse stride-4 detail features into the stride-8 target representation."""

    def __init__(
            self,
            high_channels: int,
            target_channels: int,
            out_channels: int,
            mixstyle: Optional[nn.Module] = None,
            use_global_context: bool = True,
            use_residual: bool = True,
    ):
        super().__init__()
        self.use_residual = bool(use_residual)

        self.align = nn.Sequential(
            nn.Conv2d(high_channels, high_channels, kernel_size=1, bias=False),
            nn.BatchNorm2d(high_channels),
            nn.SiLU(inplace=True),
        )
        self.mixstyle = mixstyle if mixstyle is not None else nn.Identity()

        self.down = nn.Sequential(
            nn.Conv2d(
                high_channels,
                high_channels,
                kernel_size=3,
                stride=2,
                padding=1,
                groups=high_channels,
                bias=False,
            ),
            nn.BatchNorm2d(high_channels),
            nn.SiLU(inplace=True),
            nn.Conv2d(high_channels, high_channels, kernel_size=1, bias=False),
            nn.BatchNorm2d(high_channels),
            nn.SiLU(inplace=True),
        )

        self.fuse = nn.Sequential(
            nn.Conv2d(
                target_channels + high_channels,
                out_channels,
                kernel_size=1,
                bias=False,
            ),
            nn.BatchNorm2d(out_channels),
            nn.SiLU(inplace=True),
        )
        self.context = (
            GlobalContext(out_channels, reduction=4)
            if use_global_context
            else nn.Identity()
        )
        self.residual_projection = (
            nn.Conv2d(target_channels, out_channels, kernel_size=1, bias=False)
            if target_channels != out_channels
            else nn.Identity()
        )

    def forward(
            self,
            high_feature: torch.Tensor,
            target_feature: torch.Tensor,
    ) -> torch.Tensor:
        high_feature = self.align(high_feature)
        high_feature = self.mixstyle(high_feature)
        high_feature = self.down(high_feature)

        if high_feature.shape[-2:] != target_feature.shape[-2:]:
            high_feature = F.interpolate(
                high_feature,
                size=target_feature.shape[-2:],
                mode="bilinear",
                align_corners=False,
            )

        fused = torch.cat([target_feature, high_feature], dim=1)
        fused = self.context(self.fuse(fused))
        if self.use_residual:
            fused = fused + self.residual_projection(target_feature)
        return fused


class AblationFishEncoder(nn.Module):
    """FishEncoder with explicit switches for scientifically controlled ablations."""

    def __init__(
            self,
            num_classes: int,
            out_dim: int = 512,
            model_name: str = "convnext_small.fb_in22k_ft_in1k",
            pretrained: bool = True,
            feature_level: str = "s8",
            use_highres_fusion: bool = True,
            use_mixstyle_high: bool = True,
            use_mixstyle_s8: bool = True,
            use_gem: bool = True,
            use_bnneck: bool = True,
            use_global_context: bool = True,
            use_fusion_residual: bool = True,
            mixstyle_p: float = 0.5,
            mixstyle_alpha: float = 0.3,
    ):
        super().__init__()
        self.model_name = str(model_name)
        self.feature_level = str(feature_level)
        self.use_highres_fusion = bool(use_highres_fusion)
        self.use_mixstyle_high = bool(use_mixstyle_high)
        self.use_mixstyle_s8 = bool(use_mixstyle_s8)
        self.use_gem = bool(use_gem)
        self.use_bnneck = bool(use_bnneck)
        self.use_global_context = bool(use_global_context)
        self.use_fusion_residual = bool(use_fusion_residual)

        # This matches the architecture in the attached ablation implementation.
        # The deepest extracted feature is stride 16, while stride 4 and stride 8
        # are available for the high-resolution branch and S8 target.
        self.backbone = timm.create_model(
            self.model_name,
            pretrained=pretrained,
            features_only=True,
            out_indices=(0, 1, 2),
        )

        reductions = list(self.backbone.feature_info.reduction())
        channels = list(self.backbone.feature_info.channels())

        if self.feature_level == "final":
            self.target_index = len(reductions) - 1
        elif self.feature_level == "s8":
            if 8 in reductions:
                self.target_index = reductions.index(8)
            else:
                self.target_index = min(
                    range(len(reductions)),
                    key=lambda index: abs(reductions[index] - 8),
                )
        else:
            raise ValueError(
                f"Unsupported feature_level={self.feature_level!r}; use 'final' or 's8'."
            )

        target_channels = channels[self.target_index]
        can_fuse = self.feature_level == "s8" and self.target_index > 0
        self.fusion_enabled = bool(self.use_highres_fusion and can_fuse)

        self.fusion: Optional[HighResFusion] = None
        if self.fusion_enabled:
            high_channels = channels[self.target_index - 1]
            high_mixstyle = (
                MixStyle(p=mixstyle_p, alpha=mixstyle_alpha)
                if self.use_mixstyle_high
                else nn.Identity()
            )
            self.fusion = HighResFusion(
                high_channels=high_channels,
                target_channels=target_channels,
                out_channels=target_channels,
                mixstyle=high_mixstyle,
                use_global_context=self.use_global_context,
                use_residual=self.use_fusion_residual,
            )

        self.mixstyle_s8 = (
            MixStyle(p=mixstyle_p, alpha=mixstyle_alpha)
            if self.use_mixstyle_s8
            else nn.Identity()
        )
        self.reduce = nn.Conv2d(target_channels, out_dim, kernel_size=1, bias=False)
        self.gem = GeM(out_dim) if self.use_gem else AvgPoolWithFakeP(out_dim)
        self.bnneck = nn.BatchNorm1d(out_dim) if self.use_bnneck else nn.Identity()
        self.classifier = AdaCos(out_dim, num_classes, m=0.2, init_s=30.0)

    def _pre_bn_feature(self, x: torch.Tensor) -> torch.Tensor:
        features = self.backbone(x)
        target = features[self.target_index]

        if self.fusion_enabled and self.fusion is not None:
            high = features[self.target_index - 1]
            target = self.fusion(high, target)

        target = self.mixstyle_s8(target)
        target = self.reduce(target)
        return self.gem(target).flatten(1)

    def _post_bn_feature(self, feature: torch.Tensor) -> torch.Tensor:
        return self.bnneck(feature)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        feature = self._pre_bn_feature(x)
        feature_bn = self._post_bn_feature(feature)
        return F.normalize(feature_bn, dim=-1)

    def forward_embed_bn(self, x: torch.Tensor) -> torch.Tensor:
        return self.forward(x)

    def forward_embed_prebn(self, x: torch.Tensor) -> torch.Tensor:
        feature = self._pre_bn_feature(x)
        return F.normalize(feature, dim=-1)

    def forward_feat_bn_and_emb(
            self,
            x: torch.Tensor,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        feature = self._pre_bn_feature(x)
        feature_bn = self._post_bn_feature(feature)
        embedding = F.normalize(feature_bn, dim=-1)
        return feature_bn, embedding

    def forward_with_logits(
            self,
            x: torch.Tensor,
            labels: Optional[torch.Tensor] = None,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        feature = self._pre_bn_feature(x)
        feature_bn = self._post_bn_feature(feature)
        embedding = F.normalize(feature_bn, dim=-1)
        logits = self.classifier(feature_bn, labels)
        return embedding, logits

    def forward_all(
            self,
            x: torch.Tensor,
            labels: Optional[torch.Tensor] = None,
    ):
        feature = self._pre_bn_feature(x)
        feature_bn = self._post_bn_feature(feature)
        embedding = F.normalize(feature_bn, dim=-1)
        logits = self.classifier(feature_bn, labels)
        return feature, feature_bn, embedding, logits


# -----------------------------------------------------------------------------
# Variants.
# -----------------------------------------------------------------------------
@dataclass(frozen=True)
class Variant:
    variant_id: str
    block: str
    table_name: str
    encoder_kwargs: Mapping[str, object] = field(default_factory=dict)


def make_variants() -> List[Variant]:
    """Core progressive ablations plus optional leave-one-component-out rows."""
    return [
        Variant(
            variant_id="orig_gap",
            block="Main encoder upgrades",
            table_name="Deepest extracted ConvNeXt feature + GAP",
            encoder_kwargs={
                "feature_level": "final",
                "use_highres_fusion": False,
                "use_mixstyle_high": False,
                "use_mixstyle_s8": False,
                "use_gem": False,
                "use_bnneck": False,
                "use_global_context": False,
            },
        ),
        Variant(
            variant_id="orig_gem_bn",
            block="Main encoder upgrades",
            table_name="Deepest extracted ConvNeXt feature + GeM + BNNeck",
            encoder_kwargs={
                "feature_level": "final",
                "use_highres_fusion": False,
                "use_mixstyle_high": False,
                "use_mixstyle_s8": False,
                "use_gem": True,
                "use_bnneck": True,
                "use_global_context": False,
            },
        ),
        Variant(
            variant_id="s8_gem_bn",
            block="Main encoder upgrades",
            table_name="ConvNeXt-S8 + GeM + BNNeck",
            encoder_kwargs={
                "feature_level": "s8",
                "use_highres_fusion": False,
                "use_mixstyle_high": False,
                "use_mixstyle_s8": False,
                "use_gem": True,
                "use_bnneck": True,
                "use_global_context": False,
            },
        ),
        Variant(
            variant_id="s8_fusion_gem_bn",
            block="Fusion-regularization interaction",
            table_name="ConvNeXt-S8 + S4-S8 fusion + GeM + BNNeck",
            encoder_kwargs={
                "feature_level": "s8",
                "use_highres_fusion": True,
                "use_mixstyle_high": False,
                "use_mixstyle_s8": False,
                "use_gem": True,
                "use_bnneck": True,
                "use_global_context": True,
            },
        ),
        Variant(
            variant_id="s8_mixstyle_gem_bn",
            block="Fusion-regularization interaction",
            table_name="ConvNeXt-S8 + MixStyle + GeM + BNNeck",
            encoder_kwargs={
                "feature_level": "s8",
                "use_highres_fusion": False,
                "use_mixstyle_high": False,
                "use_mixstyle_s8": True,
                "use_gem": True,
                "use_bnneck": True,
                "use_global_context": False,
            },
        ),
        Variant(
            variant_id="fishencoder_full",
            block="Fusion-regularization interaction",
            table_name="FishEncoder: S8 + S4-S8 fusion + MixStyle + GeM + BNNeck",
            encoder_kwargs={
                "feature_level": "s8",
                "use_highres_fusion": True,
                "use_mixstyle_high": True,
                "use_mixstyle_s8": True,
                "use_gem": True,
                "use_bnneck": True,
                "use_global_context": True,
            },
        ),
        # Optional diagnostic variants. They are available through --variants,
        # but are not part of DEFAULT_VARIANTS because they add substantial cost.
        Variant(
            variant_id="full_no_gc",
            block="Leave-one-component-out",
            table_name="FishEncoder without global context",
            encoder_kwargs={
                "feature_level": "s8",
                "use_highres_fusion": True,
                "use_mixstyle_high": True,
                "use_mixstyle_s8": True,
                "use_gem": True,
                "use_bnneck": True,
                "use_global_context": False,
            },
        ),
        Variant(
            variant_id="full_no_s4_mixstyle",
            block="Leave-one-component-out",
            table_name="FishEncoder without S4 MixStyle",
            encoder_kwargs={
                "feature_level": "s8",
                "use_highres_fusion": True,
                "use_mixstyle_high": False,
                "use_mixstyle_s8": True,
                "use_gem": True,
                "use_bnneck": True,
                "use_global_context": True,
            },
        ),
        Variant(
            variant_id="full_no_s8_mixstyle",
            block="Leave-one-component-out",
            table_name="FishEncoder without S8 MixStyle",
            encoder_kwargs={
                "feature_level": "s8",
                "use_highres_fusion": True,
                "use_mixstyle_high": True,
                "use_mixstyle_s8": False,
                "use_gem": True,
                "use_bnneck": True,
                "use_global_context": True,
            },
        ),
        Variant(
            variant_id="full_no_gem",
            block="Leave-one-component-out",
            table_name="FishEncoder with GAP instead of GeM",
            encoder_kwargs={
                "feature_level": "s8",
                "use_highres_fusion": True,
                "use_mixstyle_high": True,
                "use_mixstyle_s8": True,
                "use_gem": False,
                "use_bnneck": True,
                "use_global_context": True,
            },
        ),
        Variant(
            variant_id="full_no_bnneck",
            block="Leave-one-component-out",
            table_name="FishEncoder without BNNeck",
            encoder_kwargs={
                "feature_level": "s8",
                "use_highres_fusion": True,
                "use_mixstyle_high": True,
                "use_mixstyle_s8": True,
                "use_gem": True,
                "use_bnneck": False,
                "use_global_context": True,
            },
        ),
    ]


def variant_map() -> Dict[str, Variant]:
    return {variant.variant_id: variant for variant in make_variants()}


# -----------------------------------------------------------------------------
# Base CV script discovery and loading.
# -----------------------------------------------------------------------------
def candidate_cv_scripts(project_root: Path) -> List[Path]:
    """Return robust-trajectory CV candidates only.

    The older full-gallery script is deliberately excluded because it has no
    trajectory_remove_outliers configuration and no pooled_trajectory_rank1
    output. Silently using it would make the ablation protocol inconsistent.
    """
    names = [
        "causal_identity_disjoint_temporal_cv_rankme.py",
        "main_baseline_identity_disjoint_temporal_cv_V3_robust_trajectory.py",
    ]
    candidates: List[Path] = []
    for name in names:
        candidates.append(project_root / "src" / name)
        candidates.append(project_root / name)
    return candidates


def discover_cv_script(
        project_root: Path,
        explicit_path: Optional[str],
) -> Path:
    if explicit_path:
        path = Path(explicit_path).expanduser().resolve()
        if not path.is_file():
            raise FileNotFoundError(f"CV script does not exist: {path}")
        return path

    if DEFAULT_CV_SCRIPT is not None:
        path = Path(DEFAULT_CV_SCRIPT).expanduser().resolve()
        if path.is_file():
            return path

    for path in candidate_cv_scripts(project_root):
        if path.is_file():
            return path.resolve()

    checked = "\n".join(str(path) for path in candidate_cv_scripts(project_root))
    raise FileNotFoundError(
        "Could not locate the required robust-trajectory CV script. Copy "
        "causal_identity_disjoint_temporal_cv_rankme.py into the project src "
        "directory, or pass its exact path with "
        f"--cv_script. Checked:\n{checked}"
    )


def load_cv_module(path: Path):
    module_name = "fish_reid_temporal_cv_ablation_base"
    spec = importlib.util.spec_from_file_location(module_name, str(path))
    if spec is None or spec.loader is None:
        raise ImportError(f"Could not create import specification for {path}")
    module = importlib.util.module_from_spec(spec)
    sys.modules[module_name] = module
    spec.loader.exec_module(module)

    required_api = ("Config", "run", "build_model")
    missing_api = [name for name in required_api if not hasattr(module, name)]
    if missing_api:
        train_only_hint = (
            " The selected file exposes train_clip_model and is a single-run "
            "trainer, not the identity-disjoint outer-CV module."
            if hasattr(module, "train_clip_model")
            else ""
        )
        raise RuntimeError(
            "The selected baseline is incompatible with the encoder ablation "
            f"runner. Missing API: {missing_api}.\nSelected file: {path}\n"
            "Use causal_identity_disjoint_temporal_cv_rankme.py, which exposes "
            "Config, run, and build_model, and pass it with --cv_script if it "
            f"is stored under another name.{train_only_hint}"
        )

    config = module.Config()
    required_config_fields = (
        "data_root",
        "output_root",
        "source_session",
        "validation_session",
        "test_sessions",
        "test_gallery_scope",
        "num_folds",
        "trajectory_remove_outliers",
        "trajectory_min_frames_for_removal",
        "selection_map_tolerance",
        "geometry_min_delta",
        "rankme_min_delta",
        "alignment_weight",
        "uniformity_weight",
    )
    missing = [name for name in required_config_fields if not hasattr(config, name)]
    if missing:
        raise RuntimeError(
            "The selected CV script is not the required robust-trajectory "
            "identity-disjoint full-gallery runner.\n"
            f"Selected file: {path}\n"
            f"Missing Config fields: {missing}\n"
            "Use causal_identity_disjoint_temporal_cv_rankme.py, not the "
            "single-run train_clip_model baseline."
        )

    aggregate_source = inspect.getsource(module.aggregate_results) if hasattr(module, "aggregate_results") else ""
    if "pooled_trajectory_rank1" not in aggregate_source:
        raise RuntimeError(
            "The selected CV script has trajectory configuration fields but does "
            "not write pooled_trajectory_rank1.\n"
            f"Selected file: {path}\n"
            "Replace it with the supplied robust-trajectory CV script."
        )

    print(f"[CV BASE] Robust trajectory script: {path}")
    return module


# -----------------------------------------------------------------------------
# Small I/O helpers.
# -----------------------------------------------------------------------------
def write_json(path: Path, value) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as handle:
        json.dump(value, handle, indent=2, default=str)


def read_csv_rows(path: Path) -> List[Dict[str, str]]:
    if not path.is_file():
        return []
    with path.open("r", newline="", encoding="utf-8") as handle:
        return list(csv.DictReader(handle))


def write_csv_rows(path: Path, rows: Sequence[Mapping[str, object]]) -> None:
    rows = list(rows)
    if not rows:
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    fieldnames: List[str] = []
    seen = set()
    for row in rows:
        for key in row.keys():
            if key not in seen:
                seen.add(key)
                fieldnames.append(key)
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)


def finite_float(value, default: float = float("nan")) -> float:
    try:
        result = float(value)
    except (TypeError, ValueError):
        return default
    return result if math.isfinite(result) else default


def percent(value) -> float:
    return 100.0 * finite_float(value)


def selected_variants(variant_ids: Iterable[str]) -> List[Variant]:
    mapping = variant_map()
    unknown = [variant_id for variant_id in variant_ids if variant_id not in mapping]
    if unknown:
        raise ValueError(
            f"Unknown variants: {unknown}. Available: {sorted(mapping)}"
        )
    return [mapping[variant_id] for variant_id in variant_ids]


# -----------------------------------------------------------------------------
# Install a variant into the loaded CV module.
# -----------------------------------------------------------------------------
def install_variant(
        cv_module,
        variant: Variant,
        model_name: str,
        pretrained: bool,
        mixstyle_p: float,
        mixstyle_alpha: float,
) -> None:
    encoder_kwargs = dict(variant.encoder_kwargs)

    class InstalledFishEncoder(AblationFishEncoder):
        def __init__(self, num_classes: int, out_dim: int = 512, **kwargs):
            merged = dict(encoder_kwargs)
            merged.update(kwargs)
            super().__init__(
                num_classes=num_classes,
                out_dim=out_dim,
                model_name=model_name,
                pretrained=pretrained,
                mixstyle_p=mixstyle_p,
                mixstyle_alpha=mixstyle_alpha,
                **merged,
            )

    InstalledFishEncoder.__name__ = f"FishEncoder_{variant.variant_id}"
    InstalledFishEncoder.__qualname__ = InstalledFishEncoder.__name__

    cv_module.FishEncoder = InstalledFishEncoder

    def build_variant_model(
            num_train_classes: int,
            config,
            device: torch.device,
    ):
        model = InstalledFishEncoder(
            num_classes=num_train_classes,
            out_dim=config.emb_dim,
        )
        return model.to(device)

    cv_module.build_model = build_variant_model


# -----------------------------------------------------------------------------
# Build one base-CV Config per variant.
# -----------------------------------------------------------------------------
# -----------------------------------------------------------------------------
# Progressive update plans and base-CV configuration.
# -----------------------------------------------------------------------------
@dataclass(frozen=True)
class UpdatePlan:
    order: int
    source_session: str
    validation_session: str
    test_sessions: Tuple[str, ...]

    @property
    def update_id(self) -> str:
        return f"train_{self.source_session}_val_{self.validation_session}"


def build_update_plans(args) -> List[UpdatePlan]:
    sessions = tuple(str(value) for value in args.session_sequence)
    if len(sessions) < 2:
        raise ValueError("--session_sequence must contain at least two sessions.")
    if len(set(sessions)) != len(sessions):
        raise ValueError(f"Duplicate sessions in --session_sequence: {sessions}")

    # Explicit single-update mode preserves compatibility with the old runner.
    explicit_values = (
        args.source_session,
        args.validation_session,
        args.test_sessions,
    )
    if any(value not in (None, []) for value in explicit_values):
        if not args.source_session or not args.validation_session:
            raise ValueError(
                "Single-update mode requires both --source_session and "
                "--validation_session."
            )
        if args.source_session not in sessions or args.validation_session not in sessions:
            raise ValueError(
                "Explicit source/validation sessions must occur in --session_sequence."
            )
        source_index = sessions.index(args.source_session)
        validation_index = sessions.index(args.validation_session)
        if validation_index != source_index:
            raise ValueError(
                "The causal publication protocol requires validation_session "
                "to equal source_session."
            )
        tests = tuple(args.test_sessions or sessions[source_index + 1:])
        if not tests:
            raise ValueError("At least one test session is required.")
        invalid_tests = [
            session for session in tests
            if session not in sessions or sessions.index(session) <= source_index
        ]
        if invalid_tests:
            raise ValueError(
                f"Every test session must follow {args.source_session}: "
                f"{invalid_tests}"
            )
        return [
            UpdatePlan(
                order=1,
                source_session=args.source_session,
                validation_session=args.validation_session,
                test_sessions=tests,
            )
        ]

    try:
        first_index = sessions.index(args.first_source_session)
        last_index = sessions.index(args.last_source_session)
    except ValueError as exc:
        raise ValueError(
            "--first_source_session and --last_source_session must occur in "
            "--session_sequence."
        ) from exc

    if first_index > last_index:
        raise ValueError("The first source session must not follow the last source session.")
    if last_index >= len(sessions) - 1:
        raise ValueError("The last source session must have a subsequent test session.")

    requested_sources = set(args.updates_to_run or [])
    plans: List[UpdatePlan] = []
    for source_index in range(first_index, last_index + 1):
        source = sessions[source_index]
        if requested_sources and source not in requested_sources:
            continue
        validation = source
        tests = sessions[source_index + 1:]
        plans.append(
            UpdatePlan(
                order=len(plans) + 1,
                source_session=source,
                validation_session=validation,
                test_sessions=tuple(tests),
            )
        )

    unknown = requested_sources - {plan.source_session for plan in plans}
    if requested_sources and not plans:
        raise ValueError(
            f"No update matched --updates_to_run={sorted(requested_sources)}."
        )
    if unknown:
        raise ValueError(
            f"Unknown or out-of-range update source session(s): {sorted(unknown)}"
        )
    return plans


def set_config_value(config, name: str, value, required: bool = False) -> None:
    if hasattr(config, name):
        setattr(config, name, value)
    elif required:
        raise AttributeError(
            f"The selected CV Config has no field {name!r}. Use the latest robust "
            "trajectory CV script."
        )


def make_cv_config(
        cv_module,
        args,
        variant_dir: Path,
        plan: UpdatePlan,
):
    config = cv_module.Config()

    # Dataset and progressive temporal protocol.
    set_config_value(config, "data_root", str(Path(args.data_root).resolve()), True)
    set_config_value(config, "output_root", str(variant_dir.resolve()), True)
    set_config_value(config, "source_session", plan.source_session, True)
    set_config_value(config, "validation_session", plan.validation_session, True)
    set_config_value(config, "test_sessions", tuple(plan.test_sessions), True)
    set_config_value(config, "train_splits", tuple(args.train_splits))
    set_config_value(config, "gallery_split", args.gallery_split)
    set_config_value(config, "query_split", args.query_split)
    set_config_value(
        config,
        "gallery_images_per_identity",
        args.gallery_images_per_identity,
    )
    set_config_value(config, "test_gallery_scope", "full", True)
    set_config_value(config, "num_folds", args.num_folds, True)
    set_config_value(config, "seed", args.seed)
    set_config_value(config, "expected_images_per_split", args.expected_images_per_split)
    set_config_value(config, "strict_dataset", not args.non_strict_dataset)
    set_config_value(config, "strict_image_count", args.strict_image_count)

    # Training.
    set_config_value(config, "epochs", args.epochs)
    set_config_value(config, "batch_size", args.batch_size)
    set_config_value(config, "pk_P", args.pk_P)
    set_config_value(config, "pk_K", args.pk_K)
    set_config_value(config, "emb_dim", args.emb_dim)
    set_config_value(config, "img_size", args.img_size)
    set_config_value(config, "lr", args.lr)
    set_config_value(config, "lr_min", args.lr_min)
    set_config_value(config, "weight_decay", args.weight_decay)
    set_config_value(config, "warmup_epochs", args.warmup_epochs)
    set_config_value(config, "accum_steps", args.accum_steps)
    set_config_value(config, "grad_clip", args.grad_clip)
    set_config_value(config, "proto_tri_w", args.proto_tri_w)
    set_config_value(config, "proto_tri_margin", args.proto_tri_margin)
    set_config_value(config, "tri_w", args.tri_w)
    set_config_value(config, "tri_margin", args.tri_margin)
    set_config_value(config, "ce_w", args.ce_w)
    set_config_value(config, "label_smoothing", args.label_smoothing)
    set_config_value(config, "soft_triplet_epochs", args.soft_triplet_epochs)
    set_config_value(config, "early_stop_patience", args.early_stop_patience)
    set_config_value(config, "early_stop_min_delta", args.early_stop_min_delta)
    set_config_value(config, "min_epochs", args.min_epochs)
    set_config_value(config, "selection_metric", args.selection_metric)
    set_config_value(
        config, "selection_map_tolerance", args.selection_map_tolerance, True
    )
    set_config_value(config, "geometry_min_delta", args.geometry_min_delta, True)
    set_config_value(config, "rankme_min_delta", args.rankme_min_delta, True)
    set_config_value(config, "alignment_weight", args.alignment_weight, True)
    set_config_value(config, "uniformity_weight", args.uniformity_weight, True)

    # Evaluation and runtime.
    if args.test_every != 0:
        raise ValueError(
            "Strict causal ablations require --test_every 0; future sessions "
            "may be evaluated only after checkpoint selection."
        )
    set_config_value(config, "test_every", 0, True)
    set_config_value(config, "plot_every", args.plot_every)
    set_config_value(config, "save_plot_pdf", not args.no_plot_pdf)
    set_config_value(config, "plots_only", False)
    set_config_value(config, "num_workers_train", args.num_workers_train)
    set_config_value(config, "num_workers_eval", args.num_workers_eval)
    set_config_value(config, "amp", not args.no_amp)
    set_config_value(config, "style_dir", args.style_dir)
    set_config_value(config, "top_k", args.top_k)
    set_config_value(
        config,
        "trajectory_remove_outliers",
        args.trajectory_remove_outliers,
        required=True,
    )
    set_config_value(
        config,
        "trajectory_min_frames_for_removal",
        args.trajectory_min_frames_for_removal,
        required=True,
    )
    set_config_value(config, "folds_to_run", tuple(args.folds_to_run))
    set_config_value(config, "overwrite", args.overwrite_variant_outputs)
    return config


# -----------------------------------------------------------------------------
# Runtime epoch telemetry.
# -----------------------------------------------------------------------------
def _is_loader_like(value: object) -> bool:
    return (
            value is not None
            and hasattr(value, "dataset")
            and hasattr(value, "__len__")
            and (hasattr(value, "batch_size") or hasattr(value, "batch_sampler"))
    )


def _numeric_from_bound(
        bound: Mapping[str, object],
        candidate_names: Sequence[str],
) -> Optional[int]:
    for name in candidate_names:
        if name not in bound:
            continue
        value = bound[name]
        if isinstance(value, bool):
            continue
        try:
            return int(value)
        except (TypeError, ValueError):
            continue
    return None


def _loader_counts(loader: object) -> Tuple[float, float]:
    unique_images = float("nan")
    effective_images = float("nan")
    try:
        unique_images = float(len(loader.dataset))
    except Exception:
        pass
    # Prefer the sampler length because it is the exact number of sampled
    # images in an epoch for PK/balanced samplers and correctly handles a
    # partial final batch for ordinary DataLoaders.
    try:
        sampler = getattr(loader, "sampler", None)
        if sampler is not None:
            effective_images = float(len(sampler))
    except Exception:
        pass
    if not math.isfinite(effective_images):
        try:
            batch_sampler = getattr(loader, "batch_sampler", None)
            batch_size = getattr(loader, "batch_size", None)
            if batch_size is None and batch_sampler is not None:
                batch_size = getattr(batch_sampler, "batch_size", None)
            if batch_size is not None:
                effective_images = float(int(len(loader)) * int(batch_size))
            elif math.isfinite(unique_images):
                effective_images = unique_images
        except Exception:
            pass
    return unique_images, effective_images


class EpochTelemetryHook:
    """Wrap one exposed single-epoch train function in the imported CV module."""

    PRIORITY_NAMES = (
        "train_one_epoch",
        "train_epoch",
        "run_train_epoch",
        "train_epoch_pk",
        "train_one_epoch_pk",
    )

    def __init__(self, cv_module, folds_to_run: Sequence[int], num_folds: int):
        self.cv_module = cv_module
        self.folds_to_run = tuple(folds_to_run) or tuple(range(1, num_folds + 1))
        self.function_name: Optional[str] = None
        self.original_function = None
        self.signature = None
        self.records: List[Dict[str, object]] = []
        self.context: Dict[str, object] = {}
        self.output_path: Optional[Path] = None
        self.inferred_fold_position = 0
        self.last_epoch: Optional[int] = None
        self.explicit_folds_are_zero_based: Optional[bool] = None
        self._install()

    @property
    def installed(self) -> bool:
        return self.original_function is not None

    def _candidate_name(self) -> Optional[str]:
        for name in self.PRIORITY_NAMES:
            value = getattr(self.cv_module, name, None)
            if inspect.isfunction(value):
                return name

        for name, value in vars(self.cv_module).items():
            if not inspect.isfunction(value):
                continue
            lower = name.lower()
            if "train" not in lower or "epoch" not in lower:
                continue
            try:
                parameters = inspect.signature(value).parameters
            except (TypeError, ValueError):
                continue
            if any("epoch" in parameter.lower() for parameter in parameters):
                return name
        return None

    def _install(self) -> None:
        name = self._candidate_name()
        if name is None:
            print(
                "[TELEMETRY WARNING] No exposed single-epoch training function was "
                "found. Convergence will be recovered from saved histories/checkpoints."
            )
            return

        original = getattr(self.cv_module, name)
        signature = inspect.signature(original)
        self.function_name = name
        self.original_function = original
        self.signature = signature

        @functools.wraps(original)
        def wrapped(*call_args, **call_kwargs):
            try:
                bound = signature.bind_partial(*call_args, **call_kwargs).arguments
            except Exception:
                bound = {}

            train_loader = None
            replay_images = float("nan")
            for argument_name, value in bound.items():
                lower = argument_name.lower()
                if _is_loader_like(value):
                    if "replay" in lower or "memory" in lower:
                        try:
                            replay_images = float(len(value.dataset))
                        except Exception:
                            pass
                    elif train_loader is None and (
                            "train" in lower or "loader" in lower or "data" in lower
                    ):
                        train_loader = value
            if train_loader is None:
                for value in bound.values():
                    if _is_loader_like(value):
                        train_loader = value
                        break

            epoch = _numeric_from_bound(
                bound,
                ("epoch", "epoch_idx", "epoch_index", "current_epoch"),
            )
            fold = _numeric_from_bound(
                bound,
                ("fold", "fold_idx", "fold_index", "fold_id"),
            )
            if fold is not None:
                if self.explicit_folds_are_zero_based is None:
                    self.explicit_folds_are_zero_based = fold == 0
                if self.explicit_folds_are_zero_based:
                    fold += 1

            # When the fold index is not passed into the epoch function, detect a
            # new fold from the epoch counter resetting.
            if fold is None:
                if epoch is not None and self.last_epoch is not None and epoch <= self.last_epoch:
                    self.inferred_fold_position = min(
                        self.inferred_fold_position + 1,
                        len(self.folds_to_run) - 1,
                    )
                fold = self.folds_to_run[self.inferred_fold_position]
            if epoch is None:
                previous = [
                    int(row["epoch"])
                    for row in self.records
                    if int(row.get("fold", -1)) == int(fold)
                ]
                epoch = (max(previous) + 1) if previous else 1
            self.last_epoch = int(epoch)

            unique_images, effective_images = (
                _loader_counts(train_loader)
                if train_loader is not None
                else (float("nan"), float("nan"))
            )

            if torch.cuda.is_available():
                torch.cuda.synchronize()
                torch.cuda.reset_peak_memory_stats()
            started = time.perf_counter()
            error_text = ""
            try:
                result = original(*call_args, **call_kwargs)
                return result
            except Exception as exc:
                error_text = f"{type(exc).__name__}: {exc}"
                raise
            finally:
                if torch.cuda.is_available():
                    torch.cuda.synchronize()
                elapsed = time.perf_counter() - started
                peak_allocated = (
                    torch.cuda.max_memory_allocated() / (1024.0 ** 3)
                    if torch.cuda.is_available()
                    else float("nan")
                )
                peak_reserved = (
                    torch.cuda.max_memory_reserved() / (1024.0 ** 3)
                    if torch.cuda.is_available()
                    else float("nan")
                )
                throughput = (
                    effective_images / elapsed
                    if math.isfinite(effective_images) and elapsed > 0
                    else float("nan")
                )
                row: Dict[str, object] = dict(self.context)
                row.update(
                    {
                        "fold": int(fold),
                        "epoch": int(epoch),
                        "epoch_time_s": round(elapsed, 6),
                        "unique_training_images": (
                            int(unique_images) if math.isfinite(unique_images) else ""
                        ),
                        "effective_training_images_per_epoch": (
                            int(effective_images) if math.isfinite(effective_images) else ""
                        ),
                        "replay_images_per_epoch": (
                            int(replay_images) if math.isfinite(replay_images) else ""
                        ),
                        "training_throughput_images_per_s": (
                            round(throughput, 6) if math.isfinite(throughput) else ""
                        ),
                        "peak_gpu_memory_allocated_gb": (
                            round(peak_allocated, 6)
                            if math.isfinite(peak_allocated)
                            else ""
                        ),
                        "peak_gpu_memory_reserved_gb": (
                            round(peak_reserved, 6)
                            if math.isfinite(peak_reserved)
                            else ""
                        ),
                        "telemetry_function": self.function_name or "",
                        "error": error_text,
                    }
                )
                self.records.append(row)
                if self.output_path is not None:
                    write_csv_rows(self.output_path, self.records)

        setattr(self.cv_module, name, wrapped)
        print(f"[TELEMETRY] Wrapped CV function: {name}")

    def set_context(
            self,
            output_path: Path,
            plan: UpdatePlan,
            variant: Variant,
    ) -> None:
        self.records = []
        self.output_path = output_path
        self.context = {
            "update_id": plan.update_id,
            "source_session": plan.source_session,
            "validation_session": plan.validation_session,
            "variant_id": variant.variant_id,
            "variant": variant.table_name,
        }
        self.inferred_fold_position = 0
        self.last_epoch = None
        self.explicit_folds_are_zero_based = None

    def finish_context(self) -> List[Dict[str, object]]:
        records = list(self.records)
        if self.output_path is not None and records:
            write_csv_rows(self.output_path, records)
        self.records = []
        self.context = {}
        self.output_path = None
        self.inferred_fold_position = 0
        self.last_epoch = None
        self.explicit_folds_are_zero_based = None
        return records


# -----------------------------------------------------------------------------
# Generic convergence recovery from histories, summaries and checkpoints.
# -----------------------------------------------------------------------------
EPOCH_ALIASES = (
    "epoch",
    "epoch_idx",
    "epoch_index",
    "current_epoch",
)
BEST_EPOCH_ALIASES = (
    "best_epoch",
    "epoch_best",
    "selected_epoch",
    "checkpoint_epoch",
)
STOP_EPOCH_ALIASES = (
    "epochs_until_stopping",
    "epochs_completed",
    "epochs_ran",
    "stopped_epoch",
    "stop_epoch",
    "last_epoch",
    "final_epoch",
    "num_epochs_trained",
)
TRAIN_IMAGE_ALIASES = (
    "unique_training_images",
    "training_images",
    "train_images",
    "n_train_images",
    "num_train_samples",
    "train_dataset_size",
    "samples_per_epoch",
)
EFFECTIVE_IMAGE_ALIASES = (
    "effective_training_images_per_epoch",
    "effective_images_per_epoch",
    "images_per_epoch",
)
REPLAY_IMAGE_ALIASES = (
    "replay_images",
    "n_replay_images",
    "memory_images",
)
EPOCH_TIME_ALIASES = (
    "epoch_time_s",
    "epoch_seconds",
    "train_epoch_time_s",
    "mean_epoch_time_s",
)
THROUGHPUT_ALIASES = (
    "training_throughput_images_per_s",
    "throughput_images_per_s",
    "images_per_second",
    "samples_per_second",
)
PEAK_MEMORY_ALIASES = (
    "peak_gpu_memory_allocated_gb",
    "peak_gpu_memory_gb",
    "max_gpu_memory_gb",
)


def _normalized_key(value: object) -> str:
    return re.sub(r"[^a-z0-9]+", "_", str(value).strip().lower()).strip("_")


def _first_finite(mapping: Mapping[str, object], aliases: Sequence[str]) -> float:
    normalized = {_normalized_key(key): value for key, value in mapping.items()}
    for alias in aliases:
        value = finite_float(normalized.get(_normalized_key(alias)))
        if math.isfinite(value):
            return value
    return float("nan")


def _flatten_metadata(
        value: object,
        prefix: str = "",
        depth: int = 0,
        max_depth: int = 4,
) -> Dict[str, object]:
    output: Dict[str, object] = {}
    if depth > max_depth:
        return output
    if isinstance(value, Mapping):
        for key, item in value.items():
            name = f"{prefix}.{key}" if prefix else str(key)
            if isinstance(item, Mapping):
                output.update(_flatten_metadata(item, name, depth + 1, max_depth))
            elif isinstance(item, (list, tuple)) and len(item) <= 20:
                output.update(_flatten_metadata(item, name, depth + 1, max_depth))
            elif isinstance(item, (str, int, float, bool, type(None), np.number)):
                output[name] = item
    elif isinstance(value, (list, tuple)):
        for index, item in enumerate(value[:20]):
            output.update(
                _flatten_metadata(item, f"{prefix}[{index}]", depth + 1, max_depth)
            )
    return output


def _metadata_alias_value(
        metadata: Mapping[str, object],
        aliases: Sequence[str],
) -> float:
    aliases_normalized = tuple(_normalized_key(alias) for alias in aliases)
    # Exact leaf-name match first, then suffix match.
    for strict in (True, False):
        for key, value in metadata.items():
            normalized = _normalized_key(str(key).split(".")[-1])
            for alias in aliases_normalized:
                matches = normalized == alias if strict else normalized.endswith(alias)
                if matches:
                    number = finite_float(value)
                    if math.isfinite(number):
                        return number
    return float("nan")


def _metadata_alias_text(
        metadata: Mapping[str, object],
        aliases: Sequence[str],
) -> str:
    aliases_normalized = tuple(_normalized_key(alias) for alias in aliases)
    for strict in (True, False):
        for key, value in metadata.items():
            normalized = _normalized_key(str(key).split(".")[-1])
            for alias in aliases_normalized:
                matches = normalized == alias if strict else normalized.endswith(alias)
                if matches and value not in (None, ""):
                    return str(value)
    return ""


def _safe_torch_metadata(path: Path) -> Dict[str, object]:
    if not path.is_file():
        return {}
    try:
        try:
            payload = torch.load(path, map_location="cpu", weights_only=False)
        except TypeError:
            payload = torch.load(path, map_location="cpu")
        metadata = _flatten_metadata(payload)
        del payload
        return metadata
    except Exception as exc:
        print(f"[TELEMETRY WARNING] Could not read checkpoint metadata {path}: {exc}")
        return {}


def _read_json_metadata(path: Path) -> Dict[str, object]:
    try:
        if path.stat().st_size > 10 * 1024 * 1024:
            return {}
        with path.open("r", encoding="utf-8") as handle:
            return _flatten_metadata(json.load(handle))
    except Exception:
        return {}


def _candidate_history_rows(fold_dir: Path) -> Tuple[List[Dict[str, str]], str]:
    scored: List[Tuple[int, Path]] = []
    for path in fold_dir.rglob("*.csv"):
        lower = path.name.lower()
        score = 0
        if "history" in lower:
            score += 5
        if "epoch" in lower:
            score += 4
        if "train" in lower:
            score += 3
        if "metric" in lower:
            score += 2
        if "aggregate" in lower or "session" in lower or "prediction" in lower:
            score -= 5
        scored.append((score, path))
    for _, path in sorted(scored, key=lambda item: (-item[0], len(str(item[1])))):
        rows = read_csv_rows(path)
        if not rows:
            continue
        fieldnames = {_normalized_key(key) for key in rows[0]}
        if any(_normalized_key(alias) in fieldnames for alias in EPOCH_ALIASES):
            return rows, str(path)
    return [], ""


def _selection_metric_column(
        row: Mapping[str, object],
        selection_metric: str,
) -> Optional[str]:
    normalized = {_normalized_key(key): key for key in row}
    requested = _normalized_key(selection_metric)
    candidates = (
        requested,
        f"val_{requested}",
        f"validation_{requested}",
        f"best_{requested}",
        f"pooled_{requested}",
    )
    for candidate in candidates:
        if candidate in normalized:
            return normalized[candidate]
    # Flexible suffix fallback for names such as val_pooled_image_mapr.
    for normalized_name, original in normalized.items():
        if normalized_name.endswith(requested) and (
                "val" in normalized_name or "validation" in normalized_name
        ):
            return original
    return None


def _history_summary(
        rows: Sequence[Mapping[str, object]],
        selection_metric: str,
) -> Dict[str, object]:
    if not rows:
        return {}
    epoch_values: List[Tuple[float, Mapping[str, object]]] = []
    for row in rows:
        epoch = _first_finite(row, EPOCH_ALIASES)
        if math.isfinite(epoch):
            epoch_values.append((epoch, row))
    if not epoch_values:
        return {}

    stop_epoch = max(value for value, _ in epoch_values)
    metric_column = _selection_metric_column(epoch_values[0][1], selection_metric)
    best_epoch = float("nan")
    best_metric = float("nan")
    selected_rows = [
        (epoch, row)
        for epoch, row in epoch_values
        if finite_float(row.get("is_best"), 0.0) > 0
    ]
    selected_row: Optional[Mapping[str, object]] = None
    if selected_rows:
        best_epoch, selected_row = selected_rows[-1]
        best_metric = finite_float(selected_row.get("selection_score"))
        if not math.isfinite(best_metric) and metric_column is not None:
            best_metric = finite_float(selected_row.get(metric_column))
    elif metric_column is not None:
        # Backward-compatible fallback for histories without is_best flags.
        pairs = [
            (epoch, finite_float(row.get(metric_column)))
            for epoch, row in epoch_values
        ]
        pairs = [(epoch, value) for epoch, value in pairs if math.isfinite(value)]
        if pairs:
            lower_is_better = "loss" in _normalized_key(metric_column)
            best_epoch, best_metric = (
                min(pairs, key=lambda pair: pair[1])
                if lower_is_better
                else max(pairs, key=lambda pair: pair[1])
            )

    selected_row = selected_row or {}

    epoch_times = [
        _first_finite(row, EPOCH_TIME_ALIASES) for _, row in epoch_values
    ]
    epoch_times = [value for value in epoch_times if math.isfinite(value)]
    return {
        "best_epoch": best_epoch,
        "epochs_until_stopping": stop_epoch,
        "best_selection_metric": best_metric,
        "best_alignment": finite_float(selected_row.get("val_alignment")),
        "best_uniformity": finite_float(selected_row.get("val_uniformity")),
        "best_alignment_uniformity_score": finite_float(
            selected_row.get("val_alignment_uniformity_score")
        ),
        "best_rankme": finite_float(selected_row.get("val_rankme")),
        "selection_reason": str(selected_row.get("selection_reason", "")),
        "mean_epoch_time_s": float(np.mean(epoch_times)) if epoch_times else float("nan"),
    }


def _fold_number(path: Path) -> Optional[int]:
    match = re.search(r"fold[_-]?(\d+)", path.name.lower())
    return int(match.group(1)) if match else None


def discover_fold_dirs(variant_dir: Path) -> Dict[int, Path]:
    output: Dict[int, Path] = {}
    candidates = [path for path in variant_dir.rglob("*") if path.is_dir()]
    for path in sorted(candidates, key=lambda value: (len(value.parts), str(value))):
        fold = _fold_number(path)
        if fold is not None and fold not in output:
            output[fold] = path
    return output


def _best_checkpoint(fold_dir: Path) -> Optional[Path]:
    preferred = (
        "best_checkpoint.pt",
        "best.pt",
        "model_best.pt",
        "checkpoint_best.pt",
    )
    for name in preferred:
        matches = list(fold_dir.rglob(name))
        if matches:
            return matches[0]
    matches = [
        path for path in fold_dir.rglob("*.pt")
        if "best" in path.name.lower()
    ]
    return sorted(matches)[0] if matches else None


def _last_checkpoint(fold_dir: Path) -> Optional[Path]:
    preferred = (
        "last_checkpoint.pt",
        "checkpoint_last.pt",
        "last.pt",
        "final_checkpoint.pt",
    )
    for name in preferred:
        matches = list(fold_dir.rglob(name))
        if matches:
            return matches[0]
    return None


def _mean_finite(rows: Sequence[Mapping[str, object]], key: str) -> float:
    values = [finite_float(row.get(key)) for row in rows]
    values = [value for value in values if math.isfinite(value)]
    return float(np.mean(values)) if values else float("nan")


def _max_finite(rows: Sequence[Mapping[str, object]], key: str) -> float:
    values = [finite_float(row.get(key)) for row in rows]
    values = [value for value in values if math.isfinite(value)]
    return max(values) if values else float("nan")


def collect_fold_training_telemetry(
        variant_dir: Path,
        plan: UpdatePlan,
        variant: Variant,
        args,
        runtime_records: Sequence[Mapping[str, object]],
        variant_wall_time_s: float,
) -> List[Dict[str, object]]:
    records_by_fold: Dict[int, List[Mapping[str, object]]] = {}
    for row in runtime_records:
        fold = int(finite_float(row.get("fold"), -1))
        if fold >= 0:
            records_by_fold.setdefault(fold, []).append(row)

    fold_dirs = discover_fold_dirs(variant_dir)
    requested_folds = tuple(args.folds_to_run) or tuple(range(1, args.num_folds + 1))
    folds = sorted(set(requested_folds) | set(records_by_fold) | set(fold_dirs))
    output: List[Dict[str, object]] = []

    for fold in folds:
        epoch_rows = records_by_fold.get(fold, [])
        fold_dir = fold_dirs.get(fold)
        history_rows: List[Dict[str, str]] = []
        history_path = ""
        history = {}
        if fold_dir is not None:
            history_rows, history_path = _candidate_history_rows(fold_dir)
            history = _history_summary(history_rows, args.selection_metric)

        best_metadata: Dict[str, object] = {}
        last_metadata: Dict[str, object] = {}
        json_metadata: Dict[str, object] = {}
        best_path = _best_checkpoint(fold_dir) if fold_dir is not None else None
        last_path = _last_checkpoint(fold_dir) if fold_dir is not None else None
        if best_path is not None:
            best_metadata = _safe_torch_metadata(best_path)
        if last_path is not None:
            last_metadata = _safe_torch_metadata(last_path)
        if fold_dir is not None:
            for json_path in fold_dir.rglob("*.json"):
                json_metadata.update(_read_json_metadata(json_path))

        best_epoch = _metadata_alias_value(best_metadata, BEST_EPOCH_ALIASES)
        best_epoch_source = "best_checkpoint.best_epoch"
        if not math.isfinite(best_epoch):
            best_epoch = _metadata_alias_value(best_metadata, EPOCH_ALIASES)
            best_epoch_source = "best_checkpoint.epoch"
        if not math.isfinite(best_epoch):
            best_epoch = _metadata_alias_value(json_metadata, BEST_EPOCH_ALIASES)
            best_epoch_source = "json_summary"
        if not math.isfinite(best_epoch):
            best_epoch = finite_float(history.get("best_epoch"))
            best_epoch_source = "history_is_best_or_metric_fallback"

        stop_epoch = _metadata_alias_value(last_metadata, STOP_EPOCH_ALIASES)
        stop_epoch_source = "last_checkpoint.stop_epoch"
        if not math.isfinite(stop_epoch):
            stop_epoch = _metadata_alias_value(last_metadata, EPOCH_ALIASES)
            stop_epoch_source = "last_checkpoint.epoch"
        if not math.isfinite(stop_epoch):
            stop_epoch = _metadata_alias_value(json_metadata, STOP_EPOCH_ALIASES)
            stop_epoch_source = "json_summary"
        if not math.isfinite(stop_epoch):
            stop_epoch = finite_float(history.get("epochs_until_stopping"))
            stop_epoch_source = "history_max_epoch"
        if not math.isfinite(stop_epoch) and epoch_rows:
            stop_epoch = _max_finite(epoch_rows, "epoch")
            stop_epoch_source = "runtime_epoch_hook"

        observed_epoch_indices: List[float] = [
            finite_float(row.get("epoch")) for row in epoch_rows
        ]
        for history_row in history_rows:
            observed_epoch_indices.append(_first_finite(history_row, EPOCH_ALIASES))
        observed_epoch_indices = [
            value for value in observed_epoch_indices if math.isfinite(value)
        ]
        zero_based_epochs = bool(observed_epoch_indices) and min(observed_epoch_indices) == 0
        if zero_based_epochs:
            if math.isfinite(best_epoch):
                best_epoch += 1.0
                best_epoch_source += "+zero_based_to_count"
            if math.isfinite(stop_epoch) and stop_epoch_source in {
                "last_checkpoint.epoch",
                "history_max_epoch",
                "runtime_epoch_hook",
            }:
                stop_epoch += 1.0
                stop_epoch_source += "+zero_based_to_count"

        best_metric = finite_float(history.get("best_selection_metric"))
        if not math.isfinite(best_metric):
            metric_aliases = (
                f"best_{args.selection_metric}",
                args.selection_metric,
                "best_metric",
                "best_score",
            )
            best_metric = _metadata_alias_value(best_metadata, metric_aliases)

        best_alignment = finite_float(history.get("best_alignment"))
        if not math.isfinite(best_alignment):
            best_alignment = _metadata_alias_value(
                best_metadata, ("alignment", "best_alignment")
            )
        best_uniformity = finite_float(history.get("best_uniformity"))
        if not math.isfinite(best_uniformity):
            best_uniformity = _metadata_alias_value(
                best_metadata, ("uniformity", "best_uniformity")
            )
        best_geometry = finite_float(
            history.get("best_alignment_uniformity_score")
        )
        if not math.isfinite(best_geometry):
            best_geometry = _metadata_alias_value(
                best_metadata,
                (
                    "alignment_uniformity_score",
                    "best_alignment_uniformity_score",
                ),
            )
        best_rankme = finite_float(history.get("best_rankme"))
        if not math.isfinite(best_rankme):
            best_rankme = _metadata_alias_value(
                best_metadata, ("rankme", "best_rankme")
            )
        selection_reason = str(history.get("selection_reason", ""))
        if not selection_reason:
            selection_reason = _metadata_alias_text(
                best_metadata, ("selection_reason",)
            )

        mean_epoch_time = _mean_finite(epoch_rows, "epoch_time_s")
        epoch_time_source = "runtime_epoch_hook"
        if not math.isfinite(mean_epoch_time):
            mean_epoch_time = finite_float(history.get("mean_epoch_time_s"))
            epoch_time_source = "saved_history"

        unique_images = _mean_finite(epoch_rows, "unique_training_images")
        unique_images_source = "runtime_train_loader_dataset"
        effective_images = _mean_finite(
            epoch_rows, "effective_training_images_per_epoch"
        )
        effective_images_source = "runtime_train_loader_batches"
        replay_images = _mean_finite(epoch_rows, "replay_images_per_epoch")

        # Explicit overrides are useful when the base script encapsulates its
        # loader in a class method and therefore cannot be wrapped dynamically.
        if not math.isfinite(unique_images) and args.training_images_per_update_override:
            unique_images = float(args.training_images_per_update_override)
            unique_images_source = "command_line_override"
        if not math.isfinite(effective_images) and args.training_images_per_update_override:
            effective_images = float(args.training_images_per_update_override)
            effective_images_source = "command_line_override"
        if args.replay_images_per_update_override is not None:
            replay_images = float(args.replay_images_per_update_override)

        total_training_time_s = sum(
            finite_float(row.get("epoch_time_s"), 0.0) for row in epoch_rows
        )
        training_time_source = "runtime_epoch_hook"
        if total_training_time_s <= 0 and math.isfinite(mean_epoch_time) and math.isfinite(stop_epoch):
            total_training_time_s = mean_epoch_time * stop_epoch
            training_time_source = "mean_epoch_time_x_stop_epoch"
        if total_training_time_s <= 0 and math.isfinite(variant_wall_time_s) and folds:
            total_training_time_s = variant_wall_time_s / len(folds)
            training_time_source = "runner_wall_clock_equal_fold_allocation"

        processed_images = sum(
            finite_float(row.get("effective_training_images_per_epoch"), 0.0)
            for row in epoch_rows
        )
        throughput = (
            processed_images / total_training_time_s
            if processed_images > 0 and total_training_time_s > 0
            else _mean_finite(epoch_rows, "training_throughput_images_per_s")
        )
        peak_memory = _max_finite(epoch_rows, "peak_gpu_memory_allocated_gb")
        if not math.isfinite(peak_memory):
            peak_memory = _metadata_alias_value(json_metadata, PEAK_MEMORY_ALIASES)

        early_stop_saving = (
            float(args.epochs) - stop_epoch
            if math.isfinite(stop_epoch)
            else float("nan")
        )
        best_fraction = (
            best_epoch / stop_epoch
            if math.isfinite(best_epoch) and math.isfinite(stop_epoch) and stop_epoch > 0
            else float("nan")
        )

        output.append(
            {
                "update_id": plan.update_id,
                "update_order": plan.order,
                "source_session": plan.source_session,
                "validation_session": plan.validation_session,
                "test_sessions": ",".join(plan.test_sessions),
                "variant_id": variant.variant_id,
                "variant": variant.table_name,
                "fold": fold,
                "best_epoch": round(best_epoch, 4) if math.isfinite(best_epoch) else "",
                "best_epoch_source": best_epoch_source if math.isfinite(best_epoch) else "unavailable",
                "epochs_until_stopping": (
                    round(stop_epoch, 4) if math.isfinite(stop_epoch) else ""
                ),
                "stop_epoch_source": (
                    stop_epoch_source if math.isfinite(stop_epoch) else "unavailable"
                ),
                "epoch_indexing_detected": (
                    "zero_based" if zero_based_epochs else "one_based_or_unknown"
                ),
                "best_selection_metric": (
                    round(best_metric, 8) if math.isfinite(best_metric) else ""
                ),
                "selection_metric": args.selection_metric,
                "selection_reason": selection_reason or "unavailable",
                "best_alignment": (
                    round(best_alignment, 8) if math.isfinite(best_alignment) else ""
                ),
                "best_uniformity": (
                    round(best_uniformity, 8) if math.isfinite(best_uniformity) else ""
                ),
                "best_alignment_uniformity_score": (
                    round(best_geometry, 8) if math.isfinite(best_geometry) else ""
                ),
                "best_rankme": (
                    round(best_rankme, 8) if math.isfinite(best_rankme) else ""
                ),
                "mean_epoch_time_s": (
                    round(mean_epoch_time, 6) if math.isfinite(mean_epoch_time) else ""
                ),
                "epoch_time_source": (
                    epoch_time_source if math.isfinite(mean_epoch_time) else "unavailable"
                ),
                "fold_training_time_s": round(total_training_time_s, 6),
                "training_time_source": training_time_source,
                "unique_training_images_per_update": (
                    round(unique_images, 4) if math.isfinite(unique_images) else ""
                ),
                "unique_training_images_source": (
                    unique_images_source if math.isfinite(unique_images) else "unavailable"
                ),
                "effective_training_images_per_epoch": (
                    round(effective_images, 4) if math.isfinite(effective_images) else ""
                ),
                "effective_training_images_source": (
                    effective_images_source if math.isfinite(effective_images) else "unavailable"
                ),
                "replay_images_per_update": (
                    round(replay_images, 4) if math.isfinite(replay_images) else "N/A"
                ),
                "processed_training_images": (
                    round(processed_images, 4) if processed_images > 0 else ""
                ),
                "training_throughput_images_per_s": (
                    round(throughput, 6) if math.isfinite(throughput) else ""
                ),
                "peak_gpu_memory_during_training_gb": (
                    round(peak_memory, 6) if math.isfinite(peak_memory) else ""
                ),
                "early_stop_epochs_saved": (
                    round(early_stop_saving, 4)
                    if math.isfinite(early_stop_saving)
                    else ""
                ),
                "best_epoch_fraction_of_training": (
                    round(best_fraction, 6) if math.isfinite(best_fraction) else ""
                ),
                "runtime_epoch_records": len(epoch_rows),
                "history_path": history_path,
                "best_checkpoint_path": str(best_path) if best_path else "",
                "last_checkpoint_path": str(last_path) if last_path else "",
                "fold_dir": str(fold_dir) if fold_dir else "",
            }
        )
    return output


def aggregate_update_training_rows(
        fold_rows: Sequence[Mapping[str, object]],
        plan: UpdatePlan,
        variant: Variant,
        variant_wall_time_s: float,
        run_status: str,
) -> Dict[str, object]:
    total_time = sum(finite_float(row.get("fold_training_time_s"), 0.0) for row in fold_rows)
    processed_images = sum(
        finite_float(row.get("processed_training_images"), 0.0) for row in fold_rows
    )
    weighted_throughput = (
        processed_images / total_time if processed_images > 0 and total_time > 0 else float("nan")
    )
    return {
        "update_id": plan.update_id,
        "update_order": plan.order,
        "source_session": plan.source_session,
        "validation_session": plan.validation_session,
        "test_sessions": ",".join(plan.test_sessions),
        "variant_id": variant.variant_id,
        "variant": variant.table_name,
        "n_folds": len(fold_rows),
        # This is the effective number of sampled training images in one
        # adaptation epoch. It matches the convention used by the requested
        # PST efficiency table (throughput = sampled images / epoch time).
        "training_adaptation_images_per_update": round(
            _mean_finite(fold_rows, "effective_training_images_per_epoch"), 4
        ) if math.isfinite(_mean_finite(fold_rows, "effective_training_images_per_epoch")) else "",
        "unique_training_images_per_update": round(
            _mean_finite(fold_rows, "unique_training_images_per_update"), 4
        ) if math.isfinite(_mean_finite(fold_rows, "unique_training_images_per_update")) else "",
        "effective_training_images_per_epoch": round(
            _mean_finite(fold_rows, "effective_training_images_per_epoch"), 4
        ) if math.isfinite(_mean_finite(fold_rows, "effective_training_images_per_epoch")) else "",
        "replay_images_per_update": "N/A",
        "mean_epochs_to_best_checkpoint": round(
            _mean_finite(fold_rows, "best_epoch"), 4
        ) if math.isfinite(_mean_finite(fold_rows, "best_epoch")) else "",
        "std_epochs_to_best_checkpoint": round(
            std_of_rows(fold_rows, "best_epoch"), 4
        ) if math.isfinite(std_of_rows(fold_rows, "best_epoch")) else "",
        "mean_epochs_until_stopping": round(
            _mean_finite(fold_rows, "epochs_until_stopping"), 4
        ) if math.isfinite(_mean_finite(fold_rows, "epochs_until_stopping")) else "",
        "std_epochs_until_stopping": round(
            std_of_rows(fold_rows, "epochs_until_stopping"), 4
        ) if math.isfinite(std_of_rows(fold_rows, "epochs_until_stopping")) else "",
        "mean_epoch_time_s": round(
            _mean_finite(fold_rows, "mean_epoch_time_s"), 6
        ) if math.isfinite(_mean_finite(fold_rows, "mean_epoch_time_s")) else "",
        "mean_fold_update_time_min": round(
            _mean_finite(fold_rows, "fold_training_time_s") / 60.0, 6
        ) if math.isfinite(_mean_finite(fold_rows, "fold_training_time_s")) else "",
        "total_fold_training_time_min": round(total_time / 60.0, 6),
        "experimental_cv_wall_time_min": (
            round(variant_wall_time_s / 60.0, 6)
            if math.isfinite(variant_wall_time_s)
            else ""
        ),
        "training_throughput_images_per_s": (
            round(weighted_throughput, 6)
            if math.isfinite(weighted_throughput)
            else ""
        ),
        "peak_gpu_memory_during_training_gb": round(
            _max_finite(fold_rows, "peak_gpu_memory_during_training_gb"), 6
        ) if math.isfinite(_max_finite(fold_rows, "peak_gpu_memory_during_training_gb")) else "",
        "mean_early_stop_epochs_saved": round(
            _mean_finite(fold_rows, "early_stop_epochs_saved"), 4
        ) if math.isfinite(_mean_finite(fold_rows, "early_stop_epochs_saved")) else "",
        "mean_best_epoch_fraction_of_training": round(
            _mean_finite(fold_rows, "best_epoch_fraction_of_training"), 6
        ) if math.isfinite(_mean_finite(fold_rows, "best_epoch_fraction_of_training")) else "",
        "run_status": run_status,
    }


# -----------------------------------------------------------------------------
# Test-result summaries.
# -----------------------------------------------------------------------------
SESSION_METRICS = (
    "pooled_image_mapr",
    "pooled_image_map5",
    "pooled_image_rank1",
    "pooled_proto_rank1",
    "pooled_vote_rank1",
    "pooled_mean_score_rank1",
    "pooled_trajectory_rank1",
    "pooled_trajectory_hit5",
    "pooled_trajectory_mrr5",
)


def load_variant_session_results(
        variant: Variant,
        variant_dir: Path,
        plan: UpdatePlan,
        session_sequence: Sequence[str],
) -> List[Dict[str, object]]:
    path = variant_dir / "aggregate_session_metrics.csv"
    rows = read_csv_rows(path)
    if not rows:
        raise FileNotFoundError(
            f"No aggregate results found for {variant.variant_id}: {path}"
        )

    session_index = {session: index for index, session in enumerate(session_sequence)}
    output: List[Dict[str, object]] = []
    for raw in rows:
        query_session = str(raw.get("query_session", ""))
        gap_steps = ""
        if plan.source_session in session_index and query_session in session_index:
            gap_steps = session_index[query_session] - session_index[plan.source_session]
        enriched: Dict[str, object] = dict(raw)
        enriched.update(
            {
                "update_id": plan.update_id,
                "update_order": plan.order,
                "source_session": plan.source_session,
                "validation_session": plan.validation_session,
                "configured_test_sessions": ",".join(plan.test_sessions),
                "temporal_gap_steps": gap_steps,
                "variant_id": variant.variant_id,
                "block": variant.block,
                "variant": variant.table_name,
                "variant_dir": str(variant_dir),
            }
        )
        output.append(enriched)
    return output


def mean_of_rows(rows: Sequence[Mapping[str, object]], key: str) -> float:
    values = [finite_float(row.get(key)) for row in rows]
    values = [value for value in values if math.isfinite(value)]
    return float(np.mean(values)) if values else float("nan")


def std_of_rows(rows: Sequence[Mapping[str, object]], key: str) -> float:
    values = [finite_float(row.get(key)) for row in rows]
    values = [value for value in values if math.isfinite(value)]
    if len(values) <= 1:
        return 0.0 if values else float("nan")
    return float(np.std(values, ddof=1))


def make_summary_rows(
        all_rows: Sequence[Mapping[str, object]],
        variants: Sequence[Variant],
        reference_variant: str,
        test_sessions: Sequence[str],
) -> List[Dict[str, object]]:
    by_variant: Dict[str, List[Mapping[str, object]]] = {
        variant.variant_id: [] for variant in variants
    }
    for row in all_rows:
        by_variant.setdefault(str(row["variant_id"]), []).append(row)

    means: Dict[str, Dict[str, float]] = {}
    for variant_id, rows in by_variant.items():
        if rows:
            means[variant_id] = {
                metric: mean_of_rows(rows, metric) for metric in SESSION_METRICS
            }

    reference = means.get(reference_variant, {})
    reference_trajectory = reference.get("pooled_trajectory_rank1", float("nan"))
    reference_mapr = reference.get("pooled_image_mapr", float("nan"))

    summary: List[Dict[str, object]] = []
    for variant in variants:
        rows = by_variant.get(variant.variant_id, [])
        if not rows:
            continue
        rows_by_session = {str(row["query_session"]): row for row in rows}
        mean_values = means[variant.variant_id]
        row: Dict[str, object] = {
            "block": variant.block,
            "variant_id": variant.variant_id,
            "variant": variant.table_name,
            "n_test_sessions": len(rows),
            "mean_image_mapr_percent": round(100.0 * mean_values["pooled_image_mapr"], 4),
            "std_image_mapr_across_sessions_percent": round(
                100.0 * std_of_rows(rows, "pooled_image_mapr"), 4
            ),
            "mean_image_rank1_percent": round(
                100.0 * mean_values["pooled_image_rank1"], 4
            ),
            "mean_proto_rank1_percent": round(
                100.0 * mean_values["pooled_proto_rank1"], 4
            ),
            "mean_vote_rank1_percent": round(
                100.0 * mean_values["pooled_vote_rank1"], 4
            ),
            "mean_score_rank1_percent": round(
                100.0 * mean_values["pooled_mean_score_rank1"], 4
            ),
            "mean_trajectory_rank1_percent": round(
                100.0 * mean_values["pooled_trajectory_rank1"], 4
            ),
            "std_trajectory_across_sessions_percent": round(
                100.0 * std_of_rows(rows, "pooled_trajectory_rank1"), 4
            ),
            "mean_trajectory_hit5_percent": round(
                100.0 * mean_values["pooled_trajectory_hit5"], 4
            ),
            "mean_trajectory_mrr5_percent": round(
                100.0 * mean_values["pooled_trajectory_mrr5"], 4
            ),
            "delta_trajectory_rank1_pp": (
                round(100.0 * (mean_values["pooled_trajectory_rank1"] - reference_trajectory), 4)
                if math.isfinite(reference_trajectory)
                else ""
            ),
            "delta_image_mapr_pp": (
                round(100.0 * (mean_values["pooled_image_mapr"] - reference_mapr), 4)
                if math.isfinite(reference_mapr)
                else ""
            ),
            "delta_reference_variant": reference_variant,
        }
        for session in test_sessions:
            session_row = rows_by_session.get(session)
            row[f"{session}_trajectory_rank1_percent"] = (
                round(percent(session_row.get("pooled_trajectory_rank1")), 4)
                if session_row is not None
                else ""
            )
            row[f"{session}_image_mapr_percent"] = (
                round(percent(session_row.get("pooled_image_mapr")), 4)
                if session_row is not None
                else ""
            )
        summary.append(row)
    return summary


def make_global_summary_rows(
        all_rows: Sequence[Mapping[str, object]],
        variants: Sequence[Variant],
        reference_variant: str,
) -> List[Dict[str, object]]:
    by_variant = {
        variant.variant_id: [
            row for row in all_rows if str(row.get("variant_id")) == variant.variant_id
        ]
        for variant in variants
    }
    pair_means: Dict[str, Dict[str, float]] = {}
    update_means: Dict[str, Dict[str, float]] = {}
    for variant_id, rows in by_variant.items():
        pair_means[variant_id] = {
            metric: mean_of_rows(rows, metric) for metric in SESSION_METRICS
        }
        by_update: Dict[str, List[Mapping[str, object]]] = {}
        for row in rows:
            by_update.setdefault(str(row.get("update_id")), []).append(row)
        update_means[variant_id] = {
            metric: float(np.mean([
                mean_of_rows(update_rows, metric)
                for update_rows in by_update.values()
                if math.isfinite(mean_of_rows(update_rows, metric))
            ])) if by_update else float("nan")
            for metric in SESSION_METRICS
        }

    ref_pair = pair_means.get(reference_variant, {})
    ref_update = update_means.get(reference_variant, {})
    output: List[Dict[str, object]] = []
    for variant in variants:
        rows = by_variant.get(variant.variant_id, [])
        if not rows:
            continue
        pair = pair_means[variant.variant_id]
        update = update_means[variant.variant_id]
        output.append(
            {
                "block": variant.block,
                "variant_id": variant.variant_id,
                "variant": variant.table_name,
                "n_updates": len({str(row.get("update_id")) for row in rows}),
                "n_update_test_pairs": len(rows),
                "pair_weighted_mean_image_mapr_percent": round(
                    100.0 * pair["pooled_image_mapr"], 4
                ),
                "update_weighted_mean_image_mapr_percent": round(
                    100.0 * update["pooled_image_mapr"], 4
                ),
                "pair_weighted_mean_image_rank1_percent": round(
                    100.0 * pair["pooled_image_rank1"], 4
                ),
                "update_weighted_mean_image_rank1_percent": round(
                    100.0 * update["pooled_image_rank1"], 4
                ),
                "pair_weighted_mean_trajectory_rank1_percent": round(
                    100.0 * pair["pooled_trajectory_rank1"], 4
                ),
                "update_weighted_mean_trajectory_rank1_percent": round(
                    100.0 * update["pooled_trajectory_rank1"], 4
                ),
                "pair_weighted_mean_trajectory_hit5_percent": round(
                    100.0 * pair["pooled_trajectory_hit5"], 4
                ),
                "update_weighted_mean_trajectory_hit5_percent": round(
                    100.0 * update["pooled_trajectory_hit5"], 4
                ),
                "pair_weighted_mean_trajectory_mrr5_percent": round(
                    100.0 * pair["pooled_trajectory_mrr5"], 4
                ),
                "update_weighted_mean_trajectory_mrr5_percent": round(
                    100.0 * update["pooled_trajectory_mrr5"], 4
                ),
                "std_trajectory_across_all_update_test_pairs_percent": round(
                    100.0 * std_of_rows(rows, "pooled_trajectory_rank1"), 4
                ),
                "worst_trajectory_rank1_percent": round(
                    100.0 * min(
                        finite_float(row.get("pooled_trajectory_rank1")) for row in rows
                    ), 4
                ),
                "worst_image_mapr_percent": round(
                    100.0 * min(finite_float(row.get("pooled_image_mapr")) for row in rows), 4
                ),
                "delta_pair_weighted_trajectory_rank1_pp": (
                    round(
                        100.0 * (
                                pair["pooled_trajectory_rank1"]
                                - ref_pair.get("pooled_trajectory_rank1", float("nan"))
                        ),
                        4,
                    )
                    if math.isfinite(ref_pair.get("pooled_trajectory_rank1", float("nan")))
                    else ""
                ),
                "delta_update_weighted_trajectory_rank1_pp": (
                    round(
                        100.0 * (
                                update["pooled_trajectory_rank1"]
                                - ref_update.get("pooled_trajectory_rank1", float("nan"))
                        ),
                        4,
                    )
                    if math.isfinite(ref_update.get("pooled_trajectory_rank1", float("nan")))
                    else ""
                ),
                "delta_pair_weighted_image_mapr_pp": (
                    round(
                        100.0 * (
                                pair["pooled_image_mapr"]
                                - ref_pair.get("pooled_image_mapr", float("nan"))
                        ),
                        4,
                    )
                    if math.isfinite(ref_pair.get("pooled_image_mapr", float("nan")))
                    else ""
                ),
                "delta_reference_variant": reference_variant,
            }
        )
    return output


def make_gap_summary_rows(
        all_rows: Sequence[Mapping[str, object]],
        variants: Sequence[Variant],
) -> List[Dict[str, object]]:
    output: List[Dict[str, object]] = []
    gaps = sorted({
        int(finite_float(row.get("temporal_gap_steps")))
        for row in all_rows
        if math.isfinite(finite_float(row.get("temporal_gap_steps")))
    })
    for variant in variants:
        variant_rows = [
            row for row in all_rows if str(row.get("variant_id")) == variant.variant_id
        ]
        for gap in gaps:
            rows = [
                row for row in variant_rows
                if int(finite_float(row.get("temporal_gap_steps"), -1)) == gap
            ]
            if not rows:
                continue
            output.append(
                {
                    "variant_id": variant.variant_id,
                    "variant": variant.table_name,
                    "temporal_gap_steps": gap,
                    "n_update_test_pairs": len(rows),
                    "mean_image_mapr_percent": round(
                        100.0 * mean_of_rows(rows, "pooled_image_mapr"), 4
                    ),
                    "std_image_mapr_percent": round(
                        100.0 * std_of_rows(rows, "pooled_image_mapr"), 4
                    ),
                    "mean_trajectory_rank1_percent": round(
                        100.0 * mean_of_rows(rows, "pooled_trajectory_rank1"), 4
                    ),
                    "std_trajectory_rank1_percent": round(
                        100.0 * std_of_rows(rows, "pooled_trajectory_rank1"), 4
                    ),
                }
            )
    return output


def make_update_wide_rows(
        all_rows: Sequence[Mapping[str, object]],
        variants: Sequence[Variant],
        plans: Sequence[UpdatePlan],
        metric: str,
) -> List[Dict[str, object]]:
    lookup = {
        (
            str(row.get("variant_id")),
            str(row.get("update_id")),
            str(row.get("query_session")),
        ): row
        for row in all_rows
    }
    output: List[Dict[str, object]] = []
    for variant in variants:
        row: Dict[str, object] = {
            "block": variant.block,
            "variant_id": variant.variant_id,
            "variant": variant.table_name,
        }
        for plan in plans:
            for session in plan.test_sessions:
                source = lookup.get((variant.variant_id, plan.update_id, session))
                column = f"{plan.update_id}__test_{session}_percent"
                row[column] = (
                    round(100.0 * finite_float(source.get(metric)), 4)
                    if source is not None
                    else ""
                )
        output.append(row)
    return output


def write_latex_rows(
        path: Path,
        summary_rows: Sequence[Mapping[str, object]],
) -> None:
    lines: List[str] = []
    previous_block: Optional[str] = None
    for row in summary_rows:
        block = str(row["block"])
        if previous_block is not None and block != previous_block:
            lines.append(r"\midrule")
        name = str(row["variant"])
        trajectory = finite_float(row["mean_trajectory_rank1_percent"])
        mapr = finite_float(row["mean_image_mapr_percent"])
        delta = row.get("delta_trajectory_rank1_pp", "")
        delta_text = "--" if delta == "" else f"{finite_float(delta):+.2f}"
        if str(row["variant_id"]) == "fishencoder_full":
            name = rf"\textbf{{{name}}}"
            trajectory_text = rf"\textbf{{{trajectory:.2f}}}"
            mapr_text = rf"\textbf{{{mapr:.2f}}}"
            delta_text = rf"\textbf{{{delta_text}}}"
        else:
            trajectory_text = f"{trajectory:.2f}"
            mapr_text = f"{mapr:.2f}"
        lines.append(
            f"& {name} & {trajectory_text} & {mapr_text} & {delta_text} " + r"\\"
        )
        previous_block = block
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


# -----------------------------------------------------------------------------
# Inference efficiency and model complexity.
# -----------------------------------------------------------------------------
def parameter_count_m(model: nn.Module) -> float:
    return sum(parameter.numel() for parameter in model.parameters()) / 1e6


def trainable_parameter_count_m(model: nn.Module) -> float:
    return sum(
        parameter.numel() for parameter in model.parameters() if parameter.requires_grad
    ) / 1e6


def checkpoint_size_mb(search_root: Path, variant_id: str) -> float:
    checkpoints = sorted(
        path for path in search_root.rglob("best_checkpoint.pt")
        if variant_id in path.parts
    )
    if not checkpoints:
        return float("nan")
    return float(np.mean([path.stat().st_size for path in checkpoints])) / (1024.0 ** 2)


def estimate_flops_g(model: nn.Module, img_size: int) -> float:
    try:
        from thop import profile
    except Exception:
        return float("nan")
    device = next(model.parameters()).device
    dummy = torch.randn(1, 3, img_size, img_size, device=device)
    model.eval()
    try:
        flops, _ = profile(model, inputs=(dummy,), verbose=False)
        return float(flops) / 1e9
    except Exception:
        return float("nan")


@torch.no_grad()
def measure_latency(
        model: nn.Module,
        img_size: int,
        warmup: int,
        iterations: int,
        repeats: int,
) -> Tuple[float, float, float, float]:
    device = next(model.parameters()).device
    x = torch.randn(1, 3, img_size, img_size, device=device)
    model.eval()
    latencies: List[float] = []
    peak_memory = float("nan")

    if device.type == "cuda":
        for _ in range(max(0, warmup)):
            model(x)
        torch.cuda.synchronize()
        torch.cuda.reset_peak_memory_stats()
        for _ in range(max(1, repeats)):
            started = time.perf_counter()
            for _ in range(max(1, iterations)):
                model(x)
            torch.cuda.synchronize()
            latencies.append(
                1000.0 * (time.perf_counter() - started) / max(1, iterations)
            )
        peak_memory = torch.cuda.max_memory_allocated() / (1024.0 ** 3)
    else:
        iterations = max(1, min(iterations, 20))
        for _ in range(min(max(0, warmup), 5)):
            model(x)
        for _ in range(max(1, repeats)):
            started = time.perf_counter()
            for _ in range(iterations):
                model(x)
            latencies.append(1000.0 * (time.perf_counter() - started) / iterations)

    mean_latency = float(np.mean(latencies))
    std_latency = float(np.std(latencies, ddof=1)) if len(latencies) > 1 else 0.0
    throughput = 1000.0 / mean_latency if mean_latency > 0 else float("nan")
    return mean_latency, std_latency, throughput, peak_memory


def write_efficiency_results(
        args,
        variants: Sequence[Variant],
        out_root: Path,
) -> List[Dict[str, object]]:
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    rows: List[Dict[str, object]] = []
    for variant in variants:
        model = AblationFishEncoder(
            num_classes=args.efficiency_num_classes,
            out_dim=args.emb_dim,
            model_name=args.model_name,
            pretrained=False,
            mixstyle_p=args.mixstyle_p,
            mixstyle_alpha=args.mixstyle_alpha,
            **dict(variant.encoder_kwargs),
        ).to(device)
        params = parameter_count_m(model)
        trainable_params = trainable_parameter_count_m(model)
        flops = estimate_flops_g(model, args.img_size)
        latency_ms, latency_std, throughput, inference_peak = measure_latency(
            model,
            img_size=args.img_size,
            warmup=args.latency_warmup,
            iterations=args.latency_iters,
            repeats=args.latency_repeats,
        )
        checkpoint_size = checkpoint_size_mb(out_root, variant.variant_id)
        rows.append(
            {
                "variant_id": variant.variant_id,
                "variant": variant.table_name,
                "input_resolution": f"{args.img_size} x {args.img_size}",
                "embedding_dimension": args.emb_dim,
                "parameters_m": round(params, 4),
                "trainable_parameters_m": round(trainable_params, 4),
                "flops_g_per_image": round(flops, 4) if math.isfinite(flops) else "",
                "mean_checkpoint_size_mb": (
                    round(checkpoint_size, 4) if math.isfinite(checkpoint_size) else ""
                ),
                "latency_batch1_mean_ms": round(latency_ms, 4),
                "latency_batch1_std_ms": round(latency_std, 4),
                "throughput_batch1_images_per_s": round(throughput, 4),
                "inference_peak_gpu_memory_gb": (
                    round(inference_peak, 6) if math.isfinite(inference_peak) else ""
                ),
                "latency_warmup_iterations": args.latency_warmup,
                "latency_timed_iterations_per_repeat": args.latency_iters,
                "latency_repeats": args.latency_repeats,
                "device": (
                    torch.cuda.get_device_name(0)
                    if torch.cuda.is_available()
                    else "CPU"
                ),
            }
        )
        del model
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
    write_csv_rows(out_root / "efficiency_encoder_ablation.csv", rows)
    return rows


# -----------------------------------------------------------------------------
# Global training summary and report tables.
# -----------------------------------------------------------------------------
def make_training_summary_rows(
        update_rows: Sequence[Mapping[str, object]],
        variants: Sequence[Variant],
) -> List[Dict[str, object]]:
    output: List[Dict[str, object]] = []
    for variant in variants:
        rows = [
            row for row in update_rows if str(row.get("variant_id")) == variant.variant_id
        ]
        if not rows:
            continue
        total_deployment_update_time = sum(
            finite_float(row.get("mean_fold_update_time_min"), 0.0) for row in rows
        )
        total_experiment_wall_time = sum(
            finite_float(row.get("experimental_cv_wall_time_min"), 0.0) for row in rows
        )
        total_fold_time_s = sum(
            finite_float(row.get("total_fold_training_time_min"), 0.0) * 60.0
            for row in rows
        )
        processed_images = 0.0
        for row in rows:
            throughput = finite_float(row.get("training_throughput_images_per_s"))
            fold_time = finite_float(row.get("total_fold_training_time_min")) * 60.0
            if math.isfinite(throughput) and math.isfinite(fold_time):
                processed_images += throughput * fold_time
        weighted_throughput = (
            processed_images / total_fold_time_s
            if processed_images > 0 and total_fold_time_s > 0
            else float("nan")
        )
        required_telemetry_fields = (
            "training_adaptation_images_per_update",
            "mean_epochs_to_best_checkpoint",
            "mean_epochs_until_stopping",
            "mean_epoch_time_s",
            "mean_fold_update_time_min",
            "training_throughput_images_per_s",
            "peak_gpu_memory_during_training_gb",
        )
        missing_telemetry_fields = [
            field_name
            for field_name in required_telemetry_fields
            if any(
                not math.isfinite(finite_float(row.get(field_name)))
                for row in rows
            )
        ]
        output.append(
            {
                "variant_id": variant.variant_id,
                "variant": variant.table_name,
                "n_temporal_updates": len(rows),
                "training_adaptation_images_per_update": (
                    round(_mean_finite(rows, "training_adaptation_images_per_update"), 4)
                    if math.isfinite(_mean_finite(rows, "training_adaptation_images_per_update"))
                    else ""
                ),
                "replay_images_per_update": "N/A",
                "mean_epochs_to_best_checkpoint": (
                    round(_mean_finite(rows, "mean_epochs_to_best_checkpoint"), 4)
                    if math.isfinite(_mean_finite(rows, "mean_epochs_to_best_checkpoint"))
                    else ""
                ),
                "mean_epochs_until_stopping": (
                    round(_mean_finite(rows, "mean_epochs_until_stopping"), 4)
                    if math.isfinite(_mean_finite(rows, "mean_epochs_until_stopping"))
                    else ""
                ),
                "mean_epoch_time_s": (
                    round(_mean_finite(rows, "mean_epoch_time_s"), 6)
                    if math.isfinite(_mean_finite(rows, "mean_epoch_time_s"))
                    else ""
                ),
                "mean_update_time_min": (
                    round(_mean_finite(rows, "mean_fold_update_time_min"), 6)
                    if math.isfinite(_mean_finite(rows, "mean_fold_update_time_min"))
                    else ""
                ),
                "total_update_time_min": round(total_deployment_update_time, 6),
                "total_experimental_cv_wall_time_min": round(
                    total_experiment_wall_time, 6
                ),
                "training_throughput_images_per_s": (
                    round(weighted_throughput, 6)
                    if math.isfinite(weighted_throughput)
                    else ""
                ),
                "peak_gpu_memory_during_training_gb": (
                    round(_max_finite(rows, "peak_gpu_memory_during_training_gb"), 6)
                    if math.isfinite(_max_finite(rows, "peak_gpu_memory_during_training_gb"))
                    else ""
                ),
                "mean_early_stop_epochs_saved": (
                    round(_mean_finite(rows, "mean_early_stop_epochs_saved"), 4)
                    if math.isfinite(_mean_finite(rows, "mean_early_stop_epochs_saved"))
                    else ""
                ),
                "mean_best_epoch_fraction_of_training": (
                    round(_mean_finite(rows, "mean_best_epoch_fraction_of_training"), 6)
                    if math.isfinite(_mean_finite(rows, "mean_best_epoch_fraction_of_training"))
                    else ""
                ),
                "training_telemetry_complete": (
                    "yes" if not missing_telemetry_fields else "no"
                ),
                "missing_training_telemetry_fields": ",".join(
                    missing_telemetry_fields
                ),
            }
        )
    return output


def merge_full_report(
        global_metric_rows: Sequence[Mapping[str, object]],
        training_rows: Sequence[Mapping[str, object]],
        efficiency_rows: Sequence[Mapping[str, object]],
        variants: Sequence[Variant],
) -> List[Dict[str, object]]:
    metric_lookup = {str(row["variant_id"]): row for row in global_metric_rows}
    training_lookup = {str(row["variant_id"]): row for row in training_rows}
    efficiency_lookup = {str(row["variant_id"]): row for row in efficiency_rows}
    output: List[Dict[str, object]] = []
    for variant in variants:
        row: Dict[str, object] = {
            "block": variant.block,
            "variant_id": variant.variant_id,
            "variant": variant.table_name,
        }
        for source in (
                metric_lookup.get(variant.variant_id, {}),
                training_lookup.get(variant.variant_id, {}),
                efficiency_lookup.get(variant.variant_id, {}),
        ):
            for key, value in source.items():
                if key not in {"block", "variant_id", "variant"}:
                    row[key] = value
        output.append(row)
    return output


def write_pst_table(
        csv_path: Path,
        tex_path: Path,
        training_rows: Sequence[Mapping[str, object]],
) -> None:
    rows: List[Dict[str, object]] = []
    for source in training_rows:
        rows.append(
            {
                "variant_id": source.get("variant_id", ""),
                "variant": source.get("variant", ""),
                "Training/adaptation images per update": source.get(
                    "training_adaptation_images_per_update", ""
                ),
                "Replay images per update": "N/A",
                "Mean epochs to best checkpoint": source.get(
                    "mean_epochs_to_best_checkpoint", ""
                ),
                "Mean epochs until stopping": source.get(
                    "mean_epochs_until_stopping", ""
                ),
                "Mean epoch time (s)": source.get("mean_epoch_time_s", ""),
                "Mean update time (min)": source.get("mean_update_time_min", ""),
                "Total update time (min)": source.get("total_update_time_min", ""),
                "Training throughput (images/s)": source.get(
                    "training_throughput_images_per_s", ""
                ),
                "Peak GPU memory during training (GB)": source.get(
                    "peak_gpu_memory_during_training_gb", ""
                ),
                "Total experimental CV wall time (min)": source.get(
                    "total_experimental_cv_wall_time_min", ""
                ),
            }
        )
    write_csv_rows(csv_path, rows)

    lines = []
    for row in rows:
        values = [
            str(row["variant"]),
            str(row["Training/adaptation images per update"]),
            str(row["Replay images per update"]),
            str(row["Mean epochs to best checkpoint"]),
            str(row["Mean epochs until stopping"]),
            str(row["Mean epoch time (s)"]),
            str(row["Mean update time (min)"]),
            str(row["Total update time (min)"]),
            str(row["Training throughput (images/s)"]),
            str(row["Peak GPU memory during training (GB)"]),
        ]
        lines.append(" & ".join(values) + r" \\")
    tex_path.write_text("\n".join(lines) + "\n", encoding="utf-8")


# -----------------------------------------------------------------------------
# Publication-style plots.
# -----------------------------------------------------------------------------
def plot_summary(
        summary_rows: Sequence[Mapping[str, object]],
        out_root: Path,
) -> None:
    if not summary_rows:
        return
    labels = [str(row["variant_id"]) for row in summary_rows]
    trajectory = [
        finite_float(row["mean_trajectory_rank1_percent"]) for row in summary_rows
    ]
    mapr = [finite_float(row["mean_image_mapr_percent"]) for row in summary_rows]
    x = np.arange(len(labels), dtype=float)
    width = 0.36
    fig, axis = plt.subplots(figsize=(10.5, 5.6))
    axis.bar(x - width / 2, trajectory, width=width, label="Trajectory Rank-1")
    axis.bar(x + width / 2, mapr, width=width, label="Image mAP@R")
    axis.set_ylabel("Mean across evaluated query sessions (%)")
    axis.set_xlabel("Encoder variant")
    axis.set_xticks(x)
    axis.set_xticklabels(labels, rotation=25, ha="right")
    axis.set_ylim(0.0, 100.0)
    axis.grid(axis="y", alpha=0.25)
    axis.legend(frameon=False, ncol=2, loc="upper left")
    axis.spines["top"].set_visible(False)
    axis.spines["right"].set_visible(False)
    fig.tight_layout()
    fig.savefig(out_root / "encoder_ablation_mean_metrics.png", dpi=600)
    fig.savefig(out_root / "encoder_ablation_mean_metrics.pdf")
    plt.close(fig)


def plot_trajectory_by_update_test_pair(
        all_rows: Sequence[Mapping[str, object]],
        variants: Sequence[Variant],
        plans: Sequence[UpdatePlan],
        out_root: Path,
) -> None:
    pairs = [
        (plan.update_id, session)
        for plan in plans
        for session in plan.test_sessions
    ]
    lookup = {
        (
            str(row.get("variant_id")),
            str(row.get("update_id")),
            str(row.get("query_session")),
        ): row
        for row in all_rows
    }
    fig, axis = plt.subplots(figsize=(13.0, 6.0))
    x = np.arange(len(pairs), dtype=float)
    for variant in variants:
        values = []
        for update_id, session in pairs:
            row = lookup.get((variant.variant_id, update_id, session))
            values.append(
                100.0 * finite_float(row.get("pooled_trajectory_rank1"))
                if row is not None
                else float("nan")
            )
        axis.plot(x, values, marker="o", linewidth=1.5, label=variant.variant_id)
    axis.set_xticks(x)
    axis.set_xticklabels(
        [f"{update_id}\n->{session}" for update_id, session in pairs],
        rotation=35,
        ha="right",
    )
    axis.set_xlabel("Training update and query session")
    axis.set_ylabel("Pooled trajectory Rank-1 (%)")
    axis.set_ylim(0.0, 100.0)
    axis.grid(axis="y", alpha=0.25)
    axis.legend(frameon=False, ncol=2, fontsize=8.5)
    axis.spines["top"].set_visible(False)
    axis.spines["right"].set_visible(False)
    fig.tight_layout()
    fig.savefig(out_root / "encoder_ablation_trajectory_all_updates.png", dpi=600)
    fig.savefig(out_root / "encoder_ablation_trajectory_all_updates.pdf")
    plt.close(fig)


# -----------------------------------------------------------------------------
# Per-update execution.
# -----------------------------------------------------------------------------
def run_one_update(
        cv_module,
        telemetry_hook: EpochTelemetryHook,
        args,
        variants: Sequence[Variant],
        plan: UpdatePlan,
        update_dir: Path,
) -> Tuple[List[Dict[str, object]], List[Dict[str, object]], List[Dict[str, object]]]:
    update_dir.mkdir(parents=True, exist_ok=True)
    all_session_rows: List[Dict[str, object]] = []
    all_fold_rows: List[Dict[str, object]] = []
    update_training_rows: List[Dict[str, object]] = []

    for variant_index, variant in enumerate(variants, start=1):
        variant_dir = update_dir / variant.variant_id
        aggregate_path = variant_dir / "aggregate_session_metrics.csv"
        runtime_path = variant_dir / "runner_update_runtime.json"
        epoch_telemetry_path = variant_dir / "epoch_telemetry_runtime.csv"

        print("\n" + "=" * 96)
        print(
            f"[UPDATE {plan.order}] {plan.update_id} | "
            f"[VARIANT {variant_index}/{len(variants)}] {variant.variant_id}"
        )
        print(
            f"Train={plan.source_session}, validation={plan.validation_session}, "
            f"tests={plan.test_sessions}"
        )
        print("=" * 96)

        install_variant(
            cv_module=cv_module,
            variant=variant,
            model_name=args.model_name,
            pretrained=not args.no_pretrained,
            mixstyle_p=args.mixstyle_p,
            mixstyle_alpha=args.mixstyle_alpha,
        )

        variant_metadata = {
            "update_id": plan.update_id,
            "source_session": plan.source_session,
            "validation_session": plan.validation_session,
            "test_sessions": list(plan.test_sessions),
            "variant_id": variant.variant_id,
            "block": variant.block,
            "table_name": variant.table_name,
            "encoder_kwargs": dict(variant.encoder_kwargs),
            "model_name": args.model_name,
            "pretrained": not args.no_pretrained,
            "mixstyle_p": args.mixstyle_p,
            "mixstyle_alpha": args.mixstyle_alpha,
        }
        write_json(variant_dir / "encoder_variant.json", variant_metadata)

        run_status = "trained"
        variant_wall_time_s = float("nan")
        runtime_records: List[Dict[str, object]] = []
        if args.skip_completed_variants and aggregate_path.is_file():
            run_status = "skipped_existing"
            print(f"[SKIP COMPLETE] Existing result: {aggregate_path}")
            runtime_records = read_csv_rows(epoch_telemetry_path)
            if runtime_path.is_file():
                try:
                    runtime_payload = json.loads(runtime_path.read_text(encoding="utf-8"))
                    variant_wall_time_s = finite_float(runtime_payload.get("wall_time_s"))
                except Exception:
                    pass
        else:
            config = make_cv_config(cv_module, args, variant_dir, plan)
            telemetry_hook.set_context(epoch_telemetry_path, plan, variant)
            started = time.perf_counter()
            success = False
            error_text = ""
            try:
                cv_module.run(config)
                success = True
            except Exception as exc:
                error_text = f"{type(exc).__name__}: {exc}"
                raise
            finally:
                variant_wall_time_s = time.perf_counter() - started
                runtime_records = telemetry_hook.finish_context()
                write_json(
                    runtime_path,
                    {
                        **variant_metadata,
                        "run_status": "completed" if success else "failed",
                        "wall_time_s": variant_wall_time_s,
                        "wall_time_min": variant_wall_time_s / 60.0,
                        "epoch_hook_installed": telemetry_hook.installed,
                        "epoch_hook_function": telemetry_hook.function_name,
                        "epoch_records": len(runtime_records),
                        "error": error_text,
                    },
                )

        # Write again because some base runners remove output_root when overwrite=True.
        write_json(variant_dir / "encoder_variant.json", variant_metadata)

        session_rows = load_variant_session_results(
            variant=variant,
            variant_dir=variant_dir,
            plan=plan,
            session_sequence=args.session_sequence,
        )
        all_session_rows.extend(session_rows)

        fold_rows = collect_fold_training_telemetry(
            variant_dir=variant_dir,
            plan=plan,
            variant=variant,
            args=args,
            runtime_records=runtime_records,
            variant_wall_time_s=variant_wall_time_s,
        )
        write_csv_rows(variant_dir / "training_convergence_by_fold.csv", fold_rows)
        all_fold_rows.extend(fold_rows)
        update_training_rows.append(
            aggregate_update_training_rows(
                fold_rows=fold_rows,
                plan=plan,
                variant=variant,
                variant_wall_time_s=variant_wall_time_s,
                run_status=run_status,
            )
        )
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    # Preserve the original summary set inside every update folder.
    write_csv_rows(
        update_dir / "all_encoder_ablation_session_results.csv",
        all_session_rows,
    )
    summary_rows = make_summary_rows(
        all_rows=all_session_rows,
        variants=variants,
        reference_variant=args.reference_variant,
        test_sessions=plan.test_sessions,
    )
    for row in summary_rows:
        row.update(
            {
                "update_id": plan.update_id,
                "source_session": plan.source_session,
                "validation_session": plan.validation_session,
            }
        )
    write_csv_rows(update_dir / "summary_encoder_ablation.csv", summary_rows)
    write_csv_rows(
        update_dir / "trajectory_rank1_by_session.csv",
        make_update_wide_rows(
            all_rows=all_session_rows,
            variants=variants,
            plans=[plan],
            metric="pooled_trajectory_rank1",
        ),
    )
    write_csv_rows(
        update_dir / "image_mapr_by_session.csv",
        make_update_wide_rows(
            all_rows=all_session_rows,
            variants=variants,
            plans=[plan],
            metric="pooled_image_mapr",
        ),
    )
    write_latex_rows(
        update_dir / "summary_encoder_ablation_latex_rows.tex",
        summary_rows,
    )
    write_csv_rows(update_dir / "training_convergence_by_fold.csv", all_fold_rows)
    write_csv_rows(
        update_dir / "training_efficiency_by_variant.csv",
        update_training_rows,
    )
    plot_summary(summary_rows, update_dir)
    return all_session_rows, all_fold_rows, update_training_rows


# -----------------------------------------------------------------------------
# CLI and plan display.
# -----------------------------------------------------------------------------
def build_argparser() -> argparse.ArgumentParser:
    available_variants = sorted(variant_map())
    parser = argparse.ArgumentParser(
        description=(
            "Run encoder ablations over all progressive temporal updates with "
            "five-fold identity-disjoint full-gallery evaluation."
        )
    )
    parser.add_argument("--project_root", default=str(DEFAULT_PROJECT_ROOT))
    parser.add_argument("--cv_script", default=None)
    parser.add_argument("--data_root", default=str(DEFAULT_DATA_ROOT))
    parser.add_argument("--out_root", default=str(DEFAULT_OUT_ROOT))
    parser.add_argument(
        "--variants",
        nargs="+",
        default=list(DEFAULT_VARIANTS),
        choices=available_variants,
    )

    # Causal protocol. With no explicit arguments, each source session is also
    # its checkpoint-selection session and all later sessions are blind tests.
    parser.add_argument(
        "--session_sequence",
        nargs="+",
        default=list(DEFAULT_SESSION_SEQUENCE),
    )
    parser.add_argument(
        "--first_source_session",
        default=DEFAULT_FIRST_SOURCE_SESSION,
    )
    parser.add_argument(
        "--last_source_session",
        default=DEFAULT_LAST_SOURCE_SESSION,
    )
    parser.add_argument(
        "--updates_to_run",
        nargs="*",
        default=[],
        help=(
            "Optional source sessions to run, e.g. --updates_to_run S03 S04. "
            "Same-session validation and future test sessions are derived "
            "automatically."
        ),
    )
    parser.add_argument(
        "--source_session",
        default=None,
        help="Optional explicit source for single-update compatibility mode.",
    )
    parser.add_argument(
        "--validation_session",
        default=None,
        help=(
            "Optional explicit validation session for single-update mode; "
            "must equal --source_session in the causal protocol."
        ),
    )
    parser.add_argument(
        "--test_sessions",
        nargs="+",
        default=None,
        help="Optional explicit test sessions for single-update mode.",
    )
    parser.add_argument(
        "--train_splits",
        nargs="+",
        default=["pool", "support"],
        choices=["pool", "support"],
    )
    parser.add_argument("--gallery_split", default="pool")
    parser.add_argument("--query_split", default="support")
    parser.add_argument("--gallery_images_per_identity", type=int, default=5)
    parser.add_argument("--num_folds", type=int, default=5)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--expected_images_per_split", type=int, default=5)
    parser.add_argument("--non_strict_dataset", action="store_true")
    parser.add_argument("--strict_image_count", action="store_true")

    # Model.
    parser.add_argument(
        "--model_name",
        default="convnext_small.fb_in22k_ft_in1k",
    )
    parser.add_argument("--no_pretrained", action="store_true")
    parser.add_argument("--mixstyle_p", type=float, default=0.5)
    parser.add_argument("--mixstyle_alpha", type=float, default=0.3)

    # Training.
    parser.add_argument("--epochs", type=int, default=300)
    parser.add_argument("--batch_size", type=int, default=128)
    parser.add_argument("--pk_P", type=int, default=32)
    parser.add_argument("--pk_K", type=int, default=2)
    parser.add_argument("--emb_dim", type=int, default=512)
    parser.add_argument("--img_size", type=int, default=128)
    parser.add_argument("--lr", type=float, default=3e-4)
    parser.add_argument("--lr_min", type=float, default=1e-6)
    parser.add_argument("--weight_decay", type=float, default=5e-4)
    parser.add_argument("--warmup_epochs", type=int, default=10)
    parser.add_argument("--accum_steps", type=int, default=1)
    parser.add_argument("--grad_clip", type=float, default=5.0)
    parser.add_argument("--proto_tri_w", type=float, default=1.0)
    parser.add_argument("--proto_tri_margin", type=float, default=1.0)
    parser.add_argument("--tri_w", type=float, default=0.0)
    parser.add_argument("--tri_margin", type=float, default=0.3)
    parser.add_argument("--ce_w", type=float, default=0.0)
    parser.add_argument("--label_smoothing", type=float, default=0.01)
    parser.add_argument("--soft_triplet_epochs", type=int, default=10)
    parser.add_argument("--early_stop_patience", type=int, default=50)
    parser.add_argument("--early_stop_min_delta", type=float, default=1e-4)
    parser.add_argument("--min_epochs", type=int, default=30)
    parser.add_argument("--selection_metric", default="image_mapr")
    parser.add_argument(
        "--selection_map_tolerance",
        type=float,
        default=1e-4,
        help=(
            "Primary-metric tolerance for saturation-aware geometry "
            "tie-breaking. Keep fixed across every encoder variant."
        ),
    )
    parser.add_argument("--geometry_min_delta", type=float, default=1e-5)
    parser.add_argument("--rankme_min_delta", type=float, default=1e-3)
    parser.add_argument("--alignment_weight", type=float, default=1.0)
    parser.add_argument("--uniformity_weight", type=float, default=1.0)

    # Trajectory and runtime.
    parser.add_argument("--trajectory_remove_outliers", type=int, default=1)
    parser.add_argument(
        "--trajectory_min_frames_for_removal",
        type=int,
        default=4,
    )
    parser.add_argument("--top_k", type=int, default=5)
    parser.add_argument(
        "--test_every",
        type=int,
        default=0,
        help=(
            "Reserved for compatibility. Strict causal ablations require 0; "
            "positive values are rejected."
        ),
    )
    parser.add_argument("--plot_every", type=int, default=5)
    parser.add_argument("--no_plot_pdf", action="store_true")
    parser.add_argument("--num_workers_train", type=int, default=16)
    parser.add_argument("--num_workers_eval", type=int, default=16)
    parser.add_argument("--style_dir", default=None)
    parser.add_argument("--no_amp", action="store_true")
    parser.add_argument(
        "--folds_to_run",
        nargs="*",
        type=int,
        default=[],
        help="Optional 1-based folds for a smoke test, e.g. --folds_to_run 1.",
    )

    # Telemetry fallbacks. Normally leave these unset; the runtime hook records
    # the actual train-loader values.
    parser.add_argument(
        "--training_images_per_update_override",
        type=int,
        default=None,
    )
    parser.add_argument(
        "--replay_images_per_update_override",
        type=int,
        default=None,
    )

    # Runner behavior.
    parser.add_argument(
        "--reference_variant",
        default="s8_gem_bn",
        choices=available_variants,
    )
    # parser.add_argument(
    #     "--skip_completed_variants",
    #     action="store_true",
    #     help=(
    #         "Skip one update/variant when its aggregate_session_metrics.csv "
    #         "already exists, while still rebuilding global summaries."
    #     ),
    # )

    parser.add_argument(
        "--skip_completed_variants",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Skip completed variants when aggregate_session_metrics.csv exists.",
    )
    parser.add_argument(
        "--overwrite_variant_outputs",
        action="store_true",
        help="Ask the base CV runner to overwrite each selected variant folder.",
    )
    parser.add_argument("--dry_run", action="store_true")

    # Inference complexity table.
    parser.add_argument("--no_efficiency", action="store_true")
    parser.add_argument("--efficiency_num_classes", type=int, default=311)
    parser.add_argument("--latency_warmup", type=int, default=30)
    parser.add_argument("--latency_iters", type=int, default=100)
    parser.add_argument("--latency_repeats", type=int, default=5)
    return parser


def print_plan(
        variants: Sequence[Variant],
        plans: Sequence[UpdatePlan],
        args,
        cv_script: Path,
        out_root: Path,
) -> None:
    folds = args.folds_to_run if args.folds_to_run else list(range(1, args.num_folds + 1))
    total_trainings = len(variants) * len(plans) * len(folds)
    print("\n[PROGRESSIVE ENCODER ABLATION PLAN]")
    print(f"Base CV script: {cv_script}")
    print(f"Dataset:        {Path(args.data_root)}")
    print(f"Output:         {out_root}")
    print(f"Folds:          {folds}")
    print(f"Total fold trainings: {total_trainings}")
    print(f"Gallery:        full gallery, {args.gallery_images_per_identity} images/ID")
    print(
        "Trajectory:     remove "
        f"{args.trajectory_remove_outliers} least-consistent frame(s)"
    )
    print("Updates:")
    for plan in plans:
        print(
            f"  - {plan.update_id}: train {plan.source_session}, "
            f"validate {plan.validation_session}, test {list(plan.test_sessions)}"
        )
    print("Variants:")
    for variant in variants:
        print(f"  - {variant.variant_id}: {variant.table_name}")
    print("")


# -----------------------------------------------------------------------------
# Report definitions.
# -----------------------------------------------------------------------------
def write_report_definitions(out_root: Path) -> None:
    text = """Progressive encoder ablation report definitions
================================================

Scope
-----
Every source-session encoder is trained independently. These results evaluate
PST-style per-source models and must not be described as CST or continual
learning unless a separate replay/teacher adaptation implementation is used.

Update folders
--------------
train_S03_val_S03: train/validate on S03, test on S04-S07.
train_S04_val_S04: train/validate on S04, test on S05-S07.
train_S05_val_S05: train/validate on S05, test on S06-S07.
train_S06_val_S06: train/validate on S06, test on S07.

Validation uses identity-disjoint validation fish from the source session.
No future session is loaded for checkpoint selection.

Checkpoint selection
--------------------
The primary criterion is source-session image mAP@R. A checkpoint within
selection_map_tolerance of the best observed primary score may replace the
current selection when it has lower weighted alignment + uniformity. RankMe is
used only when both the primary score and geometry are effectively tied. The
same tolerances and weights are fixed for every encoder variant and fold.

Performance averages
--------------------
Pair-weighted mean: every source-to-query evaluation pair receives equal weight.
Update-weighted mean: metrics are first averaged inside each temporal update and
then the update means are averaged, so train_S03_val_S03 does not receive more weight
simply because it has more subsequent test sessions.

Training table definitions
--------------------------
Training/adaptation images per update: effective number of sampled training
images in one epoch, taken from len(train_loader.sampler) whenever available.
This is the quantity used for training throughput.

Mean epochs to best checkpoint: mean selected checkpoint epoch across CV folds
and temporal updates.

Mean epochs until stopping: mean final trained epoch across folds and updates.

Mean epoch time: wall time of the wrapped single-epoch training function.

Mean update time: mean per-fold training time for one temporal update, computed
as the sum of epoch times. It excludes the extra cost of running all final test
sessions after training.

Total update time: sum of the mean per-fold update times over all temporal
updates. This is the deployment-equivalent progressive training cost.

Total experimental CV wall time: actual end-to-end wall time for all requested
folds, variants and final evaluations. It is reported separately because it is
not the cost of one deployed model update.

Training throughput: total effective sampled images divided by total measured
epoch-training time.

Peak GPU memory during training: maximum allocated CUDA memory observed in any
measured training epoch.

Telemetry sources
-----------------
The fold-level CSV records a source for best epoch, stop epoch, epoch duration,
and image count. If the imported CV script does not expose a single-epoch
training function, the runner attempts recovery from history CSVs, JSON files,
and checkpoint metadata. Use --training_images_per_update_override only when the
base script hides its loader and does not save the image count.
"""
    (out_root / "REPORT_DEFINITIONS.txt").write_text(text, encoding="utf-8")


# -----------------------------------------------------------------------------
# Main.
# -----------------------------------------------------------------------------
def main() -> None:
    args = build_argparser().parse_args()
    if args.test_every != 0:
        raise ValueError("Strict causal ablations require --test_every 0.")
    if args.selection_map_tolerance < 0:
        raise ValueError("--selection_map_tolerance must be non-negative.")
    if args.geometry_min_delta < 0 or args.rankme_min_delta < 0:
        raise ValueError("Geometry and RankMe deltas must be non-negative.")
    if args.alignment_weight < 0 or args.uniformity_weight < 0:
        raise ValueError("Alignment and uniformity weights must be non-negative.")
    if args.alignment_weight == 0 and args.uniformity_weight == 0:
        raise ValueError("At least one geometry weight must be positive.")
    project_root = Path(args.project_root).expanduser().resolve()
    if str(project_root) not in sys.path:
        sys.path.insert(0, str(project_root))

    out_root = Path(args.out_root).expanduser().resolve()
    out_root.mkdir(parents=True, exist_ok=True)
    write_report_definitions(out_root)
    variants = selected_variants(args.variants)
    plans = build_update_plans(args)
    cv_script = discover_cv_script(project_root, args.cv_script)
    cv_module = load_cv_module(cv_script)

    encoder_signature = inspect.signature(AblationFishEncoder.__init__)
    required_switches = {
        "feature_level",
        "use_highres_fusion",
        "use_mixstyle_high",
        "use_mixstyle_s8",
        "use_gem",
        "use_bnneck",
    }
    missing_switches = sorted(required_switches - set(encoder_signature.parameters))
    if missing_switches:
        raise RuntimeError(
            f"AblationFishEncoder is missing required switches: {missing_switches}"
        )

    print_plan(variants, plans, args, cv_script, out_root)
    write_json(
        out_root / "ablation_runner_config.json",
        {
            "arguments": vars(args),
            "cv_script": str(cv_script),
            "updates": [asdict(plan) for plan in plans],
            "variants": [
                {
                    "variant_id": variant.variant_id,
                    "block": variant.block,
                    "table_name": variant.table_name,
                    "encoder_kwargs": dict(variant.encoder_kwargs),
                }
                for variant in variants
            ],
        },
    )
    if args.dry_run:
        print("[DRY RUN] No training or evaluation executed.")
        return

    telemetry_hook = EpochTelemetryHook(
        cv_module=cv_module,
        folds_to_run=args.folds_to_run,
        num_folds=args.num_folds,
    )

    global_session_rows: List[Dict[str, object]] = []
    global_fold_rows: List[Dict[str, object]] = []
    global_update_training_rows: List[Dict[str, object]] = []
    all_update_summary_rows: List[Dict[str, object]] = []

    for plan in plans:
        update_dir = out_root / plan.update_id
        session_rows, fold_rows, update_training_rows = run_one_update(
            cv_module=cv_module,
            telemetry_hook=telemetry_hook,
            args=args,
            variants=variants,
            plan=plan,
            update_dir=update_dir,
        )
        global_session_rows.extend(session_rows)
        global_fold_rows.extend(fold_rows)
        global_update_training_rows.extend(update_training_rows)
        update_summary_path = update_dir / "summary_encoder_ablation.csv"
        all_update_summary_rows.extend(read_csv_rows(update_summary_path))

        # Incremental top-level snapshots make a long 120-run experiment robust
        # to interruption and allow partial analysis at any time.
        write_csv_rows(
            out_root / "all_updates_encoder_ablation_session_results.csv",
            global_session_rows,
        )
        write_csv_rows(
            out_root / "summary_encoder_ablation_by_update.csv",
            all_update_summary_rows,
        )
        write_csv_rows(
            out_root / "training_convergence_all_folds.csv",
            global_fold_rows,
        )
        write_csv_rows(
            out_root / "training_efficiency_by_update.csv",
            global_update_training_rows,
        )

    global_metric_rows = make_global_summary_rows(
        all_rows=global_session_rows,
        variants=variants,
        reference_variant=args.reference_variant,
    )
    gap_rows = make_gap_summary_rows(global_session_rows, variants)
    training_summary_rows = make_training_summary_rows(
        global_update_training_rows,
        variants,
    )

    write_csv_rows(
        out_root / "summary_encoder_ablation_all_updates.csv",
        global_metric_rows,
    )
    write_csv_rows(
        out_root / "summary_encoder_ablation_by_temporal_gap.csv",
        gap_rows,
    )
    write_csv_rows(
        out_root / "training_efficiency_summary_all_updates.csv",
        training_summary_rows,
    )
    write_csv_rows(
        out_root / "trajectory_rank1_all_updates_matrix.csv",
        make_update_wide_rows(
            global_session_rows,
            variants,
            plans,
            metric="pooled_trajectory_rank1",
        ),
    )
    write_csv_rows(
        out_root / "image_mapr_all_updates_matrix.csv",
        make_update_wide_rows(
            global_session_rows,
            variants,
            plans,
            metric="pooled_image_mapr",
        ),
    )

    efficiency_rows: List[Dict[str, object]] = []
    if not args.no_efficiency:
        efficiency_rows = write_efficiency_results(args, variants, out_root)

    full_report = merge_full_report(
        global_metric_rows=global_metric_rows,
        training_rows=training_summary_rows,
        efficiency_rows=efficiency_rows,
        variants=variants,
    )
    write_csv_rows(out_root / "full_encoder_ablation_report.csv", full_report)
    write_pst_table(
        out_root / "PST_training_efficiency_table.csv",
        out_root / "PST_training_efficiency_table_latex_rows.tex",
        training_summary_rows,
    )
    plot_trajectory_by_update_test_pair(
        global_session_rows,
        variants,
        plans,
        out_root,
    )

    print("\n[DONE] Progressive encoder ablation completed.")
    print(
        "Global performance summary: "
        f"{out_root / 'summary_encoder_ablation_all_updates.csv'}"
    )
    print(
        "Full performance + convergence + complexity report: "
        f"{out_root / 'full_encoder_ablation_report.csv'}"
    )
    print(
        "PST computational table: "
        f"{out_root / 'PST_training_efficiency_table.csv'}"
    )
    print(
        "Fold-level convergence: "
        f"{out_root / 'training_convergence_all_folds.csv'}"
    )


if __name__ == "__main__":
    main()
