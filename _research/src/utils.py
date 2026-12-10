import os
import json
import math
import random
import time

import numpy as np
import torch
from dataclasses import dataclass

def seed_everything(seed=42):
    random.seed(seed); np.random.seed(seed); torch.manual_seed(seed)
    if torch.cuda.is_available(): torch.cuda.manual_seed_all(seed)

class AvgMeter:
    def __init__(self): self.reset()
    def reset(self):
        self.sum=0.0; self.cnt=0; self.avg=0.0; self.max=float('-inf')
    def update(self, val, n=1):
        if val is None: return
        self.sum += float(val) * n
        self.cnt += n
        self.avg = self.sum / max(1, self.cnt)
        if val > self.max: self.max = float(val)

def current_lr(optimizer):
    lrs = [pg.get('lr', 0.0) for pg in optimizer.param_groups]
    return sum(lrs) / max(1, len(lrs))

# def warmup_gem_p(model, epoch, warmup=15, p_max=4.5):
#     p_now = 1.0 + (p_max - 1.0) * min(1.0, (epoch + 1) / warmup)
#     with torch.no_grad():
#         if hasattr(model, "gem") and hasattr(model.gem, "p"):
#             model.gem.p.fill_(p_now)
def warmup_gem_p(model, epoch, warmup=25, p_min=1.0, p_max=4.5):
    """
    Linearly anneals the GeM power parameter `p` from p_min to p_max
    over the first `warmup` epochs.

    Args:
        model: The FishEncoder model containing the .gem layer
        epoch: Current epoch number
        warmup: Number of epochs to warm up
        p_min: Starting value (default 1.0 = AvgPool)
        p_max: Target value (default 4.5 closer to MaxPool)
    """
    # Handle DataParallel or DistributedDataParallel wrappers if present
    if hasattr(model, 'module'):
        model = model.module

    # Locate the GeM layer
    if not hasattr(model, 'gem'):
        return

    # Phase 1: Warmup (Linear Schedule)
    if epoch < warmup:
        # Calculate current p value: Linear interpolation
        p_curr = p_min + (p_max - p_min) * (epoch / warmup)

        # Manually override the parameter (ignoring gradients for now)
        with torch.no_grad():
            model.gem.p.fill_(p_curr)

    # Phase 2: After Warmup
    # We typically stop interfering and let the model learn `p` via backprop,
    # or we clamp it to p_max depending on your training strategy.

def ensure_dir(p):
    os.makedirs(p, exist_ok=True)
    return p

def save_json(obj, path):
    with open(path, "w") as f: json.dump(obj, f, indent=2)

def load_json(path, default=None):
    try:
        with open(path, "r") as f: return json.load(f)
    except Exception:
        return default
