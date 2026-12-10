"""Dataset + dataloader utilities for fish re-identification.

Expected session layout:
  Sxx/pool/<class>/*.jpg
  Sxx/support/<class>/*.jpg

Final validation protocol:
  - Train/adapt on latest-session pool.
  - Select the best checkpoint using latest-session support as query and
    latest-session pool as gallery.
  - Evaluate forward generalization using future-session support as query and
    latest-session pool as gallery.

The old public functions (`get_dataloader`, `get_dataloader_with_replay`) are kept
for compatibility.
"""

from __future__ import annotations

import os
import random
import warnings
from collections import defaultdict
from typing import Dict, List, Optional, Tuple

import torch
from torch.utils.data import DataLoader, Dataset
from torchvision import transforms
from torchvision.datasets import ImageFolder
from PIL import Image

from .augmentations import (
    AddGaussianNoise,
    RandomChoiceApply,
    RandomCLAHE,
    RandomFDA,
    RandomGamma,
    RandomIlluminationGradient,
    RandomJPEGCompression,
    RandomMotionBlur,
    RandomDownUpScale,
    RandomSpecularHighlights,
    UnsharpPIL,
    RandomUpperBodyBend,
    PolygonSoftROI,
)
from .samplers import PKBatchSampler


# -----------------------------
# Transforms (new baseline)
# -----------------------------
def build_train_transform(img_size: int = 112, style_dir: Optional[str] = None):
    """Build the training transform for fish re-identification.

    CLAHE is applied deterministically to every original-resolution ROI before
    the first resize/downsampling operation and before tensor normalization.

    The remainder of the existing augmentation pipeline is preserved.
    """
    I = transforms.InterpolationMode

    # Fixed parameters keep preprocessing consistent across all data splits.
    clahe_all_images = RandomCLAHE(
        p=0.5,
        clip_limit=(1.5, 1.5),
        tile_grid_sizes=(8,),
    )

    return transforms.Compose(
        [
            # CLAHE is applied to every image before resizing and normalization.
            clahe_all_images,

            transforms.Resize(
                (img_size + 16, img_size + 16),
                interpolation=I.BICUBIC,
            ),
            transforms.RandomResizedCrop(
                img_size,
                scale=(0.95, 1.0),
                ratio=(0.95, 1.05),
                interpolation=I.BICUBIC,
            ),
            RandomUpperBodyBend(
                p=0.15,
                max_disp_frac=(0.015, 0.03),
            ),

            # Session/style shift.
            RandomFDA(
                p=0.5,
                L_min=0.02,
                L_max=0.06,
                alpha_min=0.5,
                alpha_max=0.8,
                style_dir=style_dir,
            ),

            # Smaller, softly blended glare regions.
            RandomSpecularHighlights(
                p=0.25,
                n_min=1,
                n_max=2,
                radius=(4, 20),
                strength=(0.5, 0.9),
            ),

            # Mild geometry.
            transforms.RandomApply(
                [
                    transforms.RandomAffine(
                        degrees=5,
                        translate=(0.06, 0.06),
                        scale=(0.92, 1.08),
                        shear=(-3, 3),
                        interpolation=I.BILINEAR,
                        fill=0,
                    )
                ],
                p=0.9,
            ),
            transforms.RandomPerspective(
                distortion_scale=0.03,
                p=0.25,
                interpolation=I.BILINEAR,
                fill=0,
            ),

            # Retained for compatibility with your current baseline.
            PolygonSoftROI(
                p=1.0,
                alpha_min=0.3,
                alpha_max=0.6,
                blur_ksize=21,
            ),

            # Illumination and tone variation.
            RandomIlluminationGradient(
                p=0.15,
                strength=(0.8, 1.2),
            ),
            RandomGamma(
                gamma_min=0.4,
                gamma_max=1.5,
                gain_min=0.9,
                gain_max=1.1,
                p=0.5,
            ),

            # Resampling, color, blur, and compression variation.
            RandomDownUpScale(
                p=0.15,
                min_scale=0.85,
                max_scale=0.95,
            ),
            # RandomMotionBlur(p=0.15, kernel_size=(3, 3)),
            transforms.ColorJitter(
                brightness=0.25,
                contrast=0.25,
                saturation=0.15,
                hue=0.04,
            ),
            transforms.RandomApply(
                [transforms.GaussianBlur(kernel_size=3)],
                p=0.05,
            ),
            RandomJPEGCompression(
                min_quality=70,
                max_quality=100,
                p=0.30,
            ),

            transforms.ToTensor(),
            AddGaussianNoise(
                sigma_min=0.0,
                sigma_max=0.02,
                p=0.15,
            ),
            transforms.Normalize(
                (0.485, 0.456, 0.406),
                (0.229, 0.224, 0.225),
            ),

            # NOTE: RandomErasing is appended after a few epochs in the trainer.
        ]
    )


def build_eval_transform(img_size: int = 384):
    """Build deterministic gallery, validation, and test preprocessing."""
    return transforms.Compose(
        [
            # Use the same CLAHE configuration as the training pipeline.
            RandomCLAHE(
                p=1.0,
                clip_limit=(1.5, 1.5),
                tile_grid_sizes=(8,),
            ),
            transforms.Resize(
                (img_size, img_size),
                interpolation=transforms.InterpolationMode.BICUBIC,
            ),
            transforms.ToTensor(),
            transforms.Normalize(
                (0.485, 0.456, 0.406),
                (0.229, 0.224, 0.225),
            ),
        ]
    )


# --------------------------
# Session folder helpers
# --------------------------
# --------------------------
# Session folder helpers
# --------------------------

def load_split_samples(session_root: str, split: str):
    """
    Load one explicit split from a session.

    Expected layout:
      Sxx/pool/<class>/*.jpg
      Sxx/support/<class>/*.jpg

    Args:
        session_root: path to one session, e.g. data/S05
        split: usually "pool" or "support"
    """
    split_root = os.path.join(session_root, split)

    if not os.path.isdir(split_root):
        raise FileNotFoundError(
            f"Expected folder does not exist: {split_root}"
        )

    ds = ImageFolder(split_root)
    return ds.samples, list(ds.targets), ds.classes


def load_all_session_samples(session_root: str):
    """
    Backward-compatible loader for older code paths.

    If a session contains a `pool` split, this returns that split because the
    final protocol treats `pool` as the labelled reference/training set.
    Otherwise, it falls back to treating `session_root` as a plain ImageFolder.
    """
    pool_root = os.path.join(session_root, "pool")

    if os.path.isdir(pool_root):
        return load_split_samples(session_root, "pool")

    ds = ImageFolder(session_root)
    return ds.samples, list(ds.targets), ds.classes


def assert_same_classes(
    train_classes: List[str],
    other_classes: List[str],
    split_name: str,
):
    """
    Ensure class mapping is identical across sessions.

    This is important because ImageFolder assigns integer labels by sorted
    class folder names. If one session misses a class, labels can silently
    become wrong.
    """
    if train_classes != other_classes:
        missing_from_other = sorted(set(train_classes) - set(other_classes))
        extra_in_other = sorted(set(other_classes) - set(train_classes))

        raise ValueError(
            f"Class mismatch between training classes and {split_name} classes.\n"
            f"Missing from {split_name}: {missing_from_other}\n"
            f"Extra in {split_name}: {extra_in_other}\n\n"
            f"All sessions/splits must contain the same class folders, or you need "
            f"a remapping loader that maps class names to the training class_to_idx."
        )


# --------------------------
# Datasets
# --------------------------

class FrameDataset(Dataset):
    """Dataset backed by a (path, label) list.

    Keeps `targets`, `classes`, and `class_to_idx` so PK sampling and prototype
    evaluation work the same as ImageFolder.
    """

    def __init__(self, samples, targets, classes: List[str], transform=None):
        self.samples = list(samples)  # list[(path, class_idx)]
        self.targets = list(targets)  # list[int]
        self.classes = list(classes)
        self.class_to_idx = {c: i for i, c in enumerate(self.classes)}
        self.transform = transform

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx: int):
        path, _ = self.samples[idx]
        label = int(self.targets[idx])
        img = Image.open(path).convert("RGB")
        if self.transform is not None:
            img = self.transform(img)
        return img, label


def per_class_split_indices(targets: List[int], n_train: int = 8, n_val: int = 2, seed: int = 42):
    """Per-class split helper (kept for experiments).

    This is not used by the new baseline default, which expects explicit
    train/val folders for `val_mode="same_session"`.
    """

    rng = random.Random(seed)
    idx_by_label: Dict[int, List[int]] = defaultdict(list)
    for idx, y in enumerate(targets):
        idx_by_label[int(y)].append(idx)

    train_idx: List[int] = []
    val_idx: List[int] = []
    for y, idxs in idx_by_label.items():
        idxs = sorted(idxs)
        rng.shuffle(idxs)
        n_t = min(n_train, len(idxs))
        n_v = min(n_val, max(0, len(idxs) - n_t))
        train_idx.extend(idxs[:n_t])
        val_idx.extend(idxs[n_t : n_t + n_v])
    return train_idx, val_idx


# --------------------------
# New baseline: flexible dataloaders
# --------------------------

# --------------------------
# New baseline: flexible dataloaders
# --------------------------
def build_dataloaders_flex(
    data_root: str,
    session_train: str = "S05",
    session_val: str = "S06",   # kept only for backward compatibility
    session_test: str = "S07",
    batch_size: int = 128,
    pk_P: int = 64,
    pk_K: int = 3,
    img_size: int = 128,
    style_dir: Optional[str] = None,
    num_workers_train: int = 32,
    num_workers_eval: int = 8,
    defer_test: bool = False,
):
    """
    Build dataloaders for final forward-generalization protocol.

    Final protocol:
      - Train/adapt:       session_train/pool
      - Best checkpoint:   query=session_train/support, gallery=session_train/pool
      - Future evaluation: query=session_test/support, gallery=session_train/pool

    Note:
      session_val is kept only so older calls do not crash. It is not used for
      checkpoint selection. When defer_test=True, no future-session folder is
      inspected until the selected checkpoint is frozen.
    """

    if session_val != session_train:
        warnings.warn(
            f"session_val={session_val!r} is ignored; causal checkpoint "
            f"selection uses {session_train!r}/pool -> "
            f"{session_train!r}/support.",
            RuntimeWarning,
            stacklevel=2,
        )

    # --------------------
    # Train: latest labelled session pool
    # --------------------
    train_session_root = os.path.join(data_root, session_train)

    train_samples, train_targets, classes = load_split_samples(
        train_session_root,
        split="pool",
    )

    train_ds = FrameDataset(
        train_samples,
        train_targets,
        classes,
        transform=build_train_transform(img_size, style_dir=style_dir),
    )

    train_batch_sampler = PKBatchSampler(
        labels=train_ds.targets,
        P=pk_P,
        K=pk_K,
    )

    train_loader = DataLoader(
        train_ds,
        batch_sampler=train_batch_sampler,
        num_workers=num_workers_train,
        pin_memory=True,
    )

    # Clean gallery/reference loader: latest session pool
    train_proto_ds = FrameDataset(
        train_samples,
        train_targets,
        classes,
        transform=build_eval_transform(img_size),
    )

    train_proto_loader = DataLoader(
        train_proto_ds,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers_eval,
        pin_memory=True,
    )

    # --------------------
    # Validation: latest labelled session support
    # --------------------
    # Used only for best checkpoint selection.
    # Future sessions are not used for model selection.
    val_samples, val_targets, val_classes = load_split_samples(
        train_session_root,
        split="support",
    )

    assert_same_classes(
        classes,
        val_classes,
        split_name=f"{session_train}/support",
    )

    val_clean_ds = FrameDataset(
        val_samples,
        val_targets,
        classes,
        transform=build_eval_transform(img_size),
    )

    val_aug_ds = FrameDataset(
        val_samples,
        val_targets,
        classes,
        transform=build_train_transform(img_size, style_dir=style_dir),
    )

    val_loader_clean = DataLoader(
        val_clean_ds,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers_eval,
        pin_memory=True,
    )

    val_loader_aug = DataLoader(
        val_aug_ds,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers_eval,
        pin_memory=True,
    )

    test_loader = None
    if not defer_test:
        test_loader = build_future_test_loader(
            data_root=data_root,
            session_test=session_test,
            reference_classes=classes,
            batch_size=batch_size,
            img_size=img_size,
            num_workers_eval=num_workers_eval,
        )

    print(
        f"[DATA] train={session_train}/pool: {len(train_ds)} images | "
        f"val={session_train}/support: {len(val_clean_ds)} images | "
        f"test={'deferred' if defer_test else session_test + '/support'} | "
        f"classes={len(classes)}"
    )

    return (
        train_loader,
        train_proto_loader,
        val_loader_clean,
        val_loader_aug,
        test_loader,
        classes,
    )


def build_future_test_loader(
    data_root: str,
    session_test: str,
    reference_classes: List[str],
    batch_size: int = 128,
    img_size: int = 128,
    num_workers_eval: int = 8,
):
    """Build a future-session loader only after checkpoint selection."""
    test_session_root = os.path.join(data_root, session_test)
    test_samples, test_targets, test_classes = load_split_samples(
        test_session_root,
        split="support",
    )
    assert_same_classes(
        reference_classes,
        test_classes,
        split_name=f"{session_test}/support",
    )
    test_ds = FrameDataset(
        test_samples,
        test_targets,
        reference_classes,
        transform=build_eval_transform(img_size),
    )
    return DataLoader(
        test_ds,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers_eval,
        pin_memory=True,
    )

# --------------------------
# Backwards compatible loaders
# --------------------------

def get_dataloader(
    session_path: str,
    batch_size: int = 32,
    shuffle: bool = True,
    is_train: bool = False,
    use_pk: bool = False,
    pk_P: int = 32,
    pk_K: int = 4,
    img_size: int = 384,
):
    """Legacy entry point used throughout the repo.

    It now supports both the old and the new on-disk session layouts.
    """
    transform = build_train_transform(img_size) if is_train else build_eval_transform(img_size)
    samples, targets, classes = load_all_session_samples(session_path)
    dataset = FrameDataset(samples, targets, classes, transform=transform)

    if is_train and use_pk:
        batch_sampler = PKBatchSampler(dataset.targets, P=pk_P, K=pk_K)
        loader = DataLoader(dataset, batch_sampler=batch_sampler, num_workers=4, pin_memory=True)
        return loader, dataset.classes

    loader = DataLoader(dataset, batch_size=batch_size, shuffle=shuffle, num_workers=4, pin_memory=True)
    return loader, dataset.classes


class PathsDataset(Dataset):
    """A dataset from explicit image paths.

    replay_items are expected as: [(path, class_name), ...]
    """

    def __init__(self, items, class_to_idx: Dict[str, int], transform=None):
        self.items = []
        self.transform = transform
        self.class_to_idx = dict(class_to_idx)
        for p, cname in items:
            if cname in self.class_to_idx:
                self.items.append((p, self.class_to_idx[cname]))
        self.targets = [y for _, y in self.items]

    def __len__(self):
        return len(self.items)

    def __getitem__(self, i):
        p, y = self.items[i]
        img = Image.open(p).convert("RGB")
        if self.transform:
            img = self.transform(img)
        return img, y


class MergedDataset(Dataset):
    def __init__(self, base_ds: Dataset, extra_ds: Optional[Dataset] = None):
        self.base = base_ds
        self.extra = extra_ds
        self.base_len = len(base_ds)
        self.extra_len = len(extra_ds) if extra_ds is not None else 0

        self.targets = list(getattr(base_ds, "targets", [])) + list(getattr(extra_ds, "targets", []))
        self.classes = list(getattr(base_ds, "classes", []))
        self.class_to_idx = getattr(base_ds, "class_to_idx", {c: i for i, c in enumerate(self.classes)})

    def __len__(self):
        return self.base_len + self.extra_len

    def __getitem__(self, i):
        if i < self.base_len:
            return self.base[i]
        j = i - self.base_len
        return self.extra[j]


def get_dataloader_with_replay(
    session_path: str,
    replay_items=None,
    batch_size: int = 32,
    use_pk: bool = True,
    pk_P: int = 32,
    pk_K: int = 4,
    img_size: int = 384,
    style_dir: Optional[str] = None,
):
    transform = build_train_transform(img_size, style_dir=style_dir)
    samples, targets, classes = load_all_session_samples(session_path)
    base_ds = FrameDataset(samples, targets, classes, transform=transform)
    extra_ds = PathsDataset(replay_items, base_ds.class_to_idx, transform=transform) if replay_items else None
    merged = MergedDataset(base_ds, extra_ds)
    if use_pk:
        batch_sampler = PKBatchSampler(merged.targets, P=pk_P, K=pk_K)
        loader = DataLoader(merged, batch_sampler=batch_sampler, num_workers=4, pin_memory=True)
    else:
        loader = DataLoader(merged, batch_size=batch_size, shuffle=True, num_workers=4, pin_memory=True)
    return loader, merged.classes, merged.class_to_idx
