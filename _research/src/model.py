"""
Slow-stem final-full FishEncoder for fish re-identification.

Architecture:
  Slow ConvNeXt stem + ConvNeXt stride-8 features
  + HighResFusion(stride-4 -> stride-8)
  + MixStyle(high + s8)
  + GeM
  + BNNeck
  + AdaCos classifier

This file is intended to replace/update src/model.py so src.train_baseline can keep using:
    from .model import FishEncoder
    model = FishEncoder(num_classes=num_classes, out_dim=emb_dim).cuda()

Compared with the previous final_full model:
  - The final_full module names are kept the same:
      backbone, fuse_block, ms_s8, reduce, gem, bnneck, classifier
  - A new optional slow ConvNeXt stem is added.
  - use_slow_stem=True by default in FishEncoder.

Important:
  Old normal-stem checkpoints are only partially compatible with the slow-stem model.
  The new slow stem has different parameter names/shapes, so train/fine-tune this model
  before judging retrieval performance.

This version supports two common timm structures:
  1. Normal ConvNeXt:
       backbone.stem = Sequential(Conv2d, LayerNorm2d)

  2. timm features_only=True flattened FeatureListNet:
       backbone._modules["stem_0"] = Conv2d
       backbone._modules["stem_1"] = LayerNorm2d
"""

from __future__ import annotations

import math
from typing import List, Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F
import timm

try:
    from .augmentations import MixStyle
except Exception:
    class MixStyle(nn.Module):
        """Safe fallback when MixStyle is not available."""

        def __init__(self, *args, **kwargs):
            super().__init__()

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            return x


FINAL_FULL_CONFIG = {
    "feature_level": "s8",
    "use_highres_fusion": True,
    "use_mixstyle_high": True,
    "use_mixstyle_s8": True,
    "use_gem": True,
    "use_bnneck": True,
    "use_slow_stem": True,
}


class GeM(nn.Module):
    def __init__(self, in_dim: int, p: float = 3.0, eps: float = 1e-6):
        super().__init__()
        self.p = nn.Parameter(torch.ones(in_dim) * p)
        self.eps = eps
        self.D = in_dim

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        p_vector = self.p.clamp(1.0, 6.0).view(1, self.D, 1, 1)
        x = x.clamp(min=self.eps).pow(p_vector)
        x = F.avg_pool2d(x, (x.size(-2), x.size(-1)))
        return x.pow(1.0 / p_vector)


class AvgPoolWithFakeP(nn.Module):
    """
    Average pooling replacement for GeM.

    It exposes a fake p parameter so warmup_gem_p(model, ...) does not crash
    if use_gem=False in a future ablation.
    """

    def __init__(self, in_dim: int):
        super().__init__()
        self.p = nn.Parameter(torch.ones(in_dim), requires_grad=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return F.adaptive_avg_pool2d(x, output_size=(1, 1))


class AdaCos(nn.Module):
    """
    Metric classifier compatible with the existing trainer.

    The trainer calls classifier.set_margin(...), classifier.set_scale(...), and also
    reads classifier.weight to build classifier prototypes, so these APIs are kept.
    """

    def __init__(self, in_dim: int, n_classes: int, m: float = 0.2, init_s: float = 30.0):
        super().__init__()
        self.weight = nn.Parameter(torch.empty(n_classes, in_dim))
        nn.init.xavier_normal_(self.weight)
        self.s = float(init_s)
        self.m = float(m)

    @torch.no_grad()
    def set_scale(self, s: float) -> None:
        self.s = float(s)

    @torch.no_grad()
    def set_margin(self, m: float) -> None:
        self.m = float(m)

    def forward(self, x: torch.Tensor, labels: Optional[torch.Tensor] = None) -> torch.Tensor:
        x = F.normalize(x, dim=1)
        w = F.normalize(self.weight, dim=1)
        logits = x @ w.t()

        if labels is not None:
            one_hot = torch.zeros_like(logits)
            one_hot.scatter_(1, labels.view(-1, 1), 1.0)
            logits = logits - one_hot * self.m

        with torch.no_grad():
            batch_size = x.size(0)
            theta_med = torch.median(
                torch.acos(logits.clamp(-1 + 1e-7, 1 - 1e-7))
            ).item()
            self.s = math.log(max(batch_size - 1, 2)) / math.cos(min(math.pi / 4, theta_med))

        return self.s * logits


class GlobalContext(nn.Module):
    def __init__(self, ch: int, r: int = 4):
        super().__init__()
        hidden = max(ch // r, 16)
        self.fc1 = nn.Conv2d(ch, hidden, kernel_size=1, bias=False)
        self.act = nn.SiLU(inplace=True)
        self.fc2 = nn.Conv2d(hidden, ch, kernel_size=1, bias=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        g = x.mean(dim=(2, 3), keepdim=True)
        w = self.fc2(self.act(self.fc1(g)))
        return x * torch.sigmoid(w)


class SlowConvNeXtStem(nn.Module):
    """
    Replace ConvNeXt's aggressive patch stem:

        Conv2d(3 -> C, kernel=4, stride=4)

    with a slower two-step stem:

        Conv2d(3 -> C/2, kernel=3, stride=2)
        GroupNorm + GELU
        Conv2d(C/2 -> C, kernel=3, stride=2)
        original ConvNeXt post-stem norm

    Output stride is still 4, so ConvNeXt feature_info and the later S4/S8 fusion
    stay compatible.
    """

    def __init__(
        self,
        old_stem: nn.Module,
        mid_ch: Optional[int] = None,
        min_mid_ch: int = 32,
    ):
        super().__init__()

        old_conv, post_modules = self._split_old_stem(old_stem)

        in_ch = int(old_conv.in_channels)
        out_ch = int(old_conv.out_channels)

        if mid_ch is None:
            mid_ch = max(min_mid_ch, out_ch // 2)

        self.conv1 = nn.Conv2d(
            in_channels=in_ch,
            out_channels=mid_ch,
            kernel_size=3,
            stride=2,
            padding=1,
            bias=False,
        )
        self.norm1 = self._make_group_norm(mid_ch)
        self.act1 = nn.GELU()

        self.conv2 = nn.Conv2d(
            in_channels=mid_ch,
            out_channels=out_ch,
            kernel_size=3,
            stride=2,
            padding=1,
            bias=(old_conv.bias is not None),
        )

        # Usually this is ConvNeXt LayerNorm2d(C). Reusing it keeps the output
        # format compatible with the rest of timm ConvNeXt.
        self.post = nn.Sequential(*post_modules) if post_modules else nn.Identity()

        self._init_weights()

        print(
            f"[SlowConvNeXtStem] replaced ConvNeXt stem: "
            f"{in_ch} -> {mid_ch} -> {out_ch}, total stride=4"
        )

    @staticmethod
    def _make_group_norm(ch: int) -> nn.GroupNorm:
        """
        Stable normalization for small fish-ID batches.
        Picks the largest common group count up to 32.
        """
        for g in (32, 16, 8, 4, 2, 1):
            if ch % g == 0:
                return nn.GroupNorm(num_groups=g, num_channels=ch)
        return nn.GroupNorm(num_groups=1, num_channels=ch)

    @staticmethod
    def _split_old_stem(old_stem: nn.Module) -> Tuple[nn.Conv2d, List[nn.Module]]:
        """
        Extract the first Conv2d from the original ConvNeXt stem and keep all
        modules after it, usually the ConvNeXt LayerNorm2d.

        old_stem may be:
          - Conv2d
          - Sequential(Conv2d, Norm)
          - Sequential/Module containing Conv2d followed by post modules
        """
        if isinstance(old_stem, nn.Conv2d):
            return old_stem, []

        children = list(old_stem.children())

        old_conv = None
        post_modules: List[nn.Module] = []
        found_conv = False

        for module in children:
            if not found_conv and isinstance(module, nn.Conv2d):
                old_conv = module
                found_conv = True
                continue

            if found_conv:
                post_modules.append(module)

        if old_conv is None:
            raise RuntimeError(
                "Could not find Conv2d inside ConvNeXt stem. "
                f"Stem type was: {type(old_stem)}. "
                "Print the model and check the stem structure."
            )

        return old_conv, post_modules

    def _init_weights(self) -> None:
        nn.init.kaiming_normal_(self.conv1.weight, mode="fan_out", nonlinearity="relu")
        nn.init.kaiming_normal_(self.conv2.weight, mode="fan_out", nonlinearity="relu")

        if self.conv2.bias is not None:
            nn.init.zeros_(self.conv2.bias)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.conv1(x)
        x = self.norm1(x)
        x = self.act1(x)
        x = self.conv2(x)
        x = self.post(x)
        return x


def _top_level_module_names(module: nn.Module) -> List[str]:
    return list(module._modules.keys())


def replace_convnext_stem_with_slow_stem(backbone: nn.Module) -> None:
    """
    In-place replacement of timm ConvNeXt stem.

    Supports:
      1. backbone.stem = Sequential(Conv2d, LayerNorm2d)
      2. backbone.model.stem = Sequential(Conv2d, LayerNorm2d)
      3. features_only=True FeatureListNet:
           backbone._modules["stem_0"] = Conv2d
           backbone._modules["stem_1"] = LayerNorm2d

    Case 3 is likely the one that caused:
      RuntimeError: Could not find ConvNeXt stem at backbone.stem or backbone.model.stem
    """

    # Case 1: normal timm ConvNeXt object.
    if hasattr(backbone, "stem"):
        old_stem = backbone.stem
        backbone.stem = SlowConvNeXtStem(old_stem)
        return

    # Case 2: some wrappers expose the real model under .model.
    if hasattr(backbone, "model") and hasattr(backbone.model, "stem"):
        old_stem = backbone.model.stem
        backbone.model.stem = SlowConvNeXtStem(old_stem)
        return

    # Case 3: timm FeatureListNet can flatten the stem into stem_0 and stem_1.
    module_names = _top_level_module_names(backbone)
    if "stem_0" in backbone._modules:
        stem_modules: List[nn.Module] = [backbone._modules["stem_0"]]

        # Keep stem_1 if it exists, usually LayerNorm2d.
        # After moving it inside SlowConvNeXtStem, replace top-level stem_1 with Identity
        # so the FeatureListNet forward order still works.
        moved_top_level_names: List[str] = []
        if "stem_1" in backbone._modules:
            stem_modules.append(backbone._modules["stem_1"])
            moved_top_level_names.append("stem_1")

        old_stem = nn.Sequential(*stem_modules)
        backbone._modules["stem_0"] = SlowConvNeXtStem(old_stem)

        for name in moved_top_level_names:
            backbone._modules[name] = nn.Identity()

        print(
            "[SlowConvNeXtStem] detected timm FeatureListNet flattened stem "
            f"with top-level modules: {module_names[:8]}"
        )
        return

    # More defensive fallback: find a top-level Conv2d whose name starts with "stem".
    # This catches variants like "stem_conv" plus maybe "stem_norm".
    stem_like = [name for name in module_names if name.startswith("stem")]
    conv_name = None
    for name in stem_like:
        if isinstance(backbone._modules[name], nn.Conv2d):
            conv_name = name
            break

    if conv_name is not None:
        conv_idx = module_names.index(conv_name)
        post_names = []
        for name in module_names[conv_idx + 1:]:
            if name.startswith("stem") and not isinstance(backbone._modules[name], nn.Conv2d):
                post_names.append(name)
            else:
                break

        stem_modules = [backbone._modules[conv_name]] + [backbone._modules[name] for name in post_names]
        backbone._modules[conv_name] = SlowConvNeXtStem(nn.Sequential(*stem_modules))
        for name in post_names:
            backbone._modules[name] = nn.Identity()

        print(
            "[SlowConvNeXtStem] detected generic flattened stem "
            f"conv={conv_name}, post={post_names}"
        )
        return

    raise RuntimeError(
        "Could not find ConvNeXt stem. "
        f"Backbone type: {type(backbone)}. "
        f"Top-level modules: {module_names[:30]}. "
        "Expected backbone.stem, backbone.model.stem, or flattened stem_0/stem_1."
    )


class HighResFusion(nn.Module):
    """
    Final-full high-resolution fusion block:
      stride-4 align -> MixStyle -> learnable downsample -> concat with S8 -> fuse -> GC -> residual
    """

    def __init__(
        self,
        ch_high: int,
        ch_tgt: int,
        out_ch: int,
        mixstyle: Optional[nn.Module] = None,
    ):
        super().__init__()

        self.align = nn.Sequential(
            nn.Conv2d(ch_high, ch_high, kernel_size=1, bias=False),
            nn.BatchNorm2d(ch_high),
            nn.SiLU(inplace=True),
        )

        self.ms_high = mixstyle if mixstyle is not None else nn.Identity()

        self.down = nn.Sequential(
            nn.Conv2d(
                ch_high,
                ch_high,
                kernel_size=3,
                stride=2,
                padding=1,
                groups=ch_high,
                bias=False,
            ),
            nn.BatchNorm2d(ch_high),
            nn.SiLU(inplace=True),
            nn.Conv2d(ch_high, ch_high, kernel_size=1, bias=False),
            nn.BatchNorm2d(ch_high),
            nn.SiLU(inplace=True),
        )

        self.fuse = nn.Sequential(
            nn.Conv2d(ch_tgt + ch_high, out_ch, kernel_size=1, bias=False),
            nn.BatchNorm2d(out_ch),
            nn.SiLU(inplace=True),
        )

        self.gc = GlobalContext(out_ch, r=4)

        self.proj_res = (
            nn.Conv2d(ch_tgt, out_ch, kernel_size=1, bias=False)
            if out_ch != ch_tgt else nn.Identity()
        )

    def forward(self, x_high: torch.Tensor, x_tgt: torch.Tensor) -> torch.Tensor:
        xh = self.align(x_high)
        xh = self.ms_high(xh)
        xh = self.down(xh)

        if xh.shape[-2:] != x_tgt.shape[-2:]:
            xh = F.interpolate(
                xh,
                size=x_tgt.shape[-2:],
                mode="bilinear",
                align_corners=False,
            )

        fused = torch.cat([x_tgt, xh], dim=1)
        fused = self.fuse(fused)
        fused = self.gc(fused)
        return fused + self.proj_res(x_tgt)


class FishEncoder(nn.Module):
    """
    Default FishEncoder = final_full + optional slow stem.

    Backward-compatible constructor for the existing trainer:
        FishEncoder(num_classes=num_classes, out_dim=emb_dim)

    New option:
        use_slow_stem=True

    For old baseline behavior, call:
        FishEncoder(..., use_slow_stem=False)
    """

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
        use_slow_stem: bool = True,
        mixstyle_p: float = 0.5,
        mixstyle_alpha: float = 0.3,
    ):
        super().__init__()

        self.model_name = model_name
        self.feature_level = feature_level
        self.use_highres_fusion = use_highres_fusion
        self.use_mixstyle_high = use_mixstyle_high
        self.use_mixstyle_s8 = use_mixstyle_s8
        self.use_gem = use_gem
        self.use_bnneck = use_bnneck
        self.use_slow_stem = use_slow_stem

        # Need stride-4 and stride-8 features for final_full.
        self.backbone = timm.create_model(
            model_name,
            pretrained=pretrained,
            features_only=True,
            out_indices=(0, 1, 2),
        )

        if use_slow_stem:
            replace_convnext_stem_with_slow_stem(self.backbone)

        reductions = self.backbone.feature_info.reduction()
        channels = self.backbone.feature_info.channels()

        if feature_level == "final":
            self.tgt_idx = len(reductions) - 1
        elif feature_level == "s8":
            self.tgt_idx = reductions.index(8) if 8 in reductions else min(
                range(len(reductions)),
                key=lambda i: abs(reductions[i] - 8),
            )
        else:
            raise ValueError(f"Unknown feature_level: {feature_level}")

        in_ch_tgt = channels[self.tgt_idx]

        can_fuse_highres = self.tgt_idx > 0 and feature_level == "s8"
        self.fuse = bool(use_highres_fusion and can_fuse_highres)

        self.fuse_block: Optional[HighResFusion] = None
        if self.fuse:
            in_ch_high = channels[self.tgt_idx - 1]
            ms_high = MixStyle(p=mixstyle_p, alpha=mixstyle_alpha) if use_mixstyle_high else nn.Identity()
            self.fuse_block = HighResFusion(
                ch_high=in_ch_high,
                ch_tgt=in_ch_tgt,
                out_ch=in_ch_tgt,
                mixstyle=ms_high,
            )

        self.ms_s8 = MixStyle(p=mixstyle_p, alpha=mixstyle_alpha) if use_mixstyle_s8 else nn.Identity()

        self.reduce = nn.Conv2d(in_ch_tgt, out_dim, kernel_size=1, bias=False)
        self.gem = GeM(in_dim=out_dim) if use_gem else AvgPoolWithFakeP(in_dim=out_dim)
        self.bnneck = nn.BatchNorm1d(out_dim) if use_bnneck else nn.Identity()
        self.classifier = AdaCos(out_dim, num_classes, m=0.2, init_s=30.0)

    def _pre_bn_feat(self, x: torch.Tensor) -> torch.Tensor:
        feats = self.backbone(x)
        x_tgt = feats[self.tgt_idx]

        if self.fuse and self.fuse_block is not None:
            x_high = feats[self.tgt_idx - 1]
            x_tgt = self.fuse_block(x_high, x_tgt)

        x_tgt = self.ms_s8(x_tgt)
        x = self.reduce(x_tgt)
        x = self.gem(x).flatten(1)
        return x

    def _post_bn_feat(self, feat: torch.Tensor) -> torch.Tensor:
        return self.bnneck(feat)

    def forward_feat_bn_and_emb(self, x: torch.Tensor):
        feat = self._pre_bn_feat(x)
        feat_bn = self._post_bn_feat(feat)
        emb = F.normalize(feat_bn, dim=-1)
        return feat_bn, emb

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        feat = self._pre_bn_feat(x)
        feat_bn = self._post_bn_feat(feat)
        return F.normalize(feat_bn, dim=-1)

    def forward_embed_bn(self, x: torch.Tensor) -> torch.Tensor:
        return self.forward(x)

    def forward_embed_prebn(self, x: torch.Tensor) -> torch.Tensor:
        feat = self._pre_bn_feat(x)
        return F.normalize(feat, dim=-1)

    def forward_with_logits(self, x: torch.Tensor, labels: Optional[torch.Tensor] = None):
        feat = self._pre_bn_feat(x)
        feat_bn = self._post_bn_feat(feat)
        emb = F.normalize(feat_bn, dim=-1)
        logits = self.classifier(feat_bn, labels)
        return emb, logits

    def forward_all(self, x: torch.Tensor, labels: Optional[torch.Tensor] = None):
        feat = self._pre_bn_feat(x)
        feat_bn = self._post_bn_feat(feat)
        emb = F.normalize(feat_bn, dim=-1)
        logits = self.classifier(feat_bn, labels)
        return feat, feat_bn, emb, logits
