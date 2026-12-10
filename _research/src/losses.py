import torch, math
import torch.nn.functional as F

import torch
import torch.nn.functional as F


def optimized_proxy_triplet_loss(
        emb: torch.Tensor,
        labels: torch.Tensor,
        proxies: torch.Tensor,
        margin: float = 0.3,
        scale: float = 10.0
) -> torch.Tensor:
    """
    Optimized Proxy-Anchor Triplet Loss for Low-Shot Re-ID.

    Args:
        emb: Normalized anchor embeddings [Batch, Dim]
        labels: Ground truth class indices [Batch]
        proxies: The normalized classifier weights (AdaCos weight matrix) [Num_Classes, Dim]
        margin: Minimum distance margin between positive and negative proxies.
        scale: Temperature scale to sharpen the Softplus gradients.
    """
    # 1. Compute Cosine Similarity between all batch embeddings and all class proxies
    # Shape: [Batch, Num_Classes]
    sim_matrix = emb @ proxies.t()

    # Convert similarities to cosine distances (0 = identical, 2 = opposite)
    dist_matrix = 1.0 - sim_matrix

    batch_size = emb.size(0)
    batch_indices = torch.arange(batch_size, device=emb.device)

    # 2. Extract Positive Proxy Distances (Anchor to correct class prototype)
    pos_dist = dist_matrix[batch_indices, labels]

    # 3. Hard-Negative Proxy Mining
    # We must ignore the correct class to find the hardest incorrect class.
    # Add a massive penalty to the correct class distances so they are never picked as a minimum.
    mask = torch.zeros_like(dist_matrix)
    mask[batch_indices, labels] = 1e4

    # The hardest negative prototype is the incorrect class with the minimum distance to the anchor
    hardest_neg_dist, _ = torch.min(dist_matrix + mask, dim=1)

    # 4. Soft-Margin Triplet Calculation
    # Instead of ReLU max(0, pos - neg + margin), we use Softplus for continuous gradient flow.
    # Formula: log(1 + exp(scale * (pos_dist - neg_dist + margin)))
    loss = F.softplus(scale * (pos_dist - hardest_neg_dist + margin))

    return loss.mean()


def prototypical_triplet_loss(embeddings: torch.Tensor, labels: torch.Tensor, margin: float = 0.3) -> torch.Tensor:
    """Prototypical triplet loss (per-batch).

    1) Build a prototype (mean embedding) for each class present in the batch.
    2) For each anchor:
         d_pos = distance(anchor, its prototype)
         d_neg = distance(anchor, closest *other* prototype)
       loss = relu(d_pos - d_neg + margin)

    Args:
        embeddings: [B, D] (will be L2-normalized internally)
        labels:     [B]
        margin:     triplet margin
    """
    device = embeddings.device
    labels = labels.to(device)

    emb = F.normalize(embeddings, dim=1)
    unique_labels = labels.unique()

    proto_list = []
    proto_label_list = []
    for c in unique_labels:
        m = labels == c
        if m.sum() == 0:
            continue
        proto_list.append(emb[m].mean(dim=0))
        proto_label_list.append(c)

    if len(proto_list) < 2:
        # Not enough distinct classes in the batch.
        return torch.tensor(0.0, device=device, requires_grad=True)

    protos = F.normalize(torch.stack(proto_list, dim=0), dim=1)  # [C_b, D]
    proto_labels = torch.stack(proto_label_list)                 # [C_b]

    dists = torch.cdist(emb, protos, p=2)                        # [B, C_b]
    pos_mask = labels.unsqueeze(1) == proto_labels.unsqueeze(0)  # [B, C_b]
    pos_dists = (dists * pos_mask.float()).sum(dim=1)            # [B]

    neg_dists = dists.clone()
    neg_dists[pos_mask] = 1e9
    hardest_neg, _ = neg_dists.min(dim=1)
    loss = F.relu(pos_dists - hardest_neg + margin)
    return loss.mean()


class LabelSmoothingCrossEntropy(torch.nn.Module):
    """Label-smoothing cross entropy (kept for older experiments)."""

    def __init__(self, smoothing: float = 0.1):
        super().__init__()
        self.smoothing = float(smoothing)

    def forward(self, logits: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
        log_probs = F.log_softmax(logits, dim=-1)
        n_classes = logits.size(-1)
        with torch.no_grad():
            true_dist = torch.full_like(log_probs, self.smoothing / (n_classes - 1))
            true_dist.scatter_(1, target.unsqueeze(1), 1.0 - self.smoothing)
        return torch.mean(torch.sum(-true_dist * log_probs, dim=-1))

def batch_hard_triplet_loss(embeddings, labels, margin=0.3):
    dist = torch.cdist(embeddings, embeddings, p=2)
    device = embeddings.device
    labels_eq = labels.unsqueeze(0) == labels.unsqueeze(1)
    eye = torch.eye(len(labels), dtype=torch.bool, device=device)
    pos_mask = labels_eq & ~eye; neg_mask = ~labels_eq
    pos_dist = dist.clone(); pos_dist[~pos_mask] = -1e9
    hardest_pos, _ = pos_dist.max(dim=1)
    neg_dist = dist.clone(); neg_dist[~neg_mask] = 1e9
    hardest_neg, _ = neg_dist.min(dim=1)
    loss = F.relu(hardest_pos - hardest_neg + margin)
    valid = (pos_mask.sum(dim=1) > 0) & (neg_mask.sum(dim=1) > 0)
    return loss[valid].mean() if valid.any() else loss.mean()

def soft_batch_hard_triplet_loss(embeddings, labels, tau=0.5):
    d = torch.cdist(embeddings, embeddings, p=2)
    same = labels[:, None] == labels[None, :]
    eye  = torch.eye(len(labels), dtype=torch.bool, device=embeddings.device)
    pos = d.clone(); pos[~(same & ~eye)] = 1e9
    neg = d.clone(); neg[same] = 1e9
    sp = -torch.logsumexp(-pos / tau, dim=1)
    sn = -tau * torch.logsumexp(-neg / tau, dim=1)
    loss = F.relu(sp - sn)
    return loss.mean()

def prototype_loss(embeddings, labels, prototypes):
    loss = 0.0; count = 0
    for i, y in enumerate(labels):
        cls_name = prototypes["classes"][y.item()]
        proto_vec = prototypes["embs"][cls_name].to(embeddings.device)
        loss += 1 - F.cosine_similarity(embeddings[i].unsqueeze(0), proto_vec.unsqueeze(0))
        count += 1
    return loss / max(1, count)

@torch.no_grad()
def triplet_mining_stats(embeddings: torch.Tensor, labels: torch.Tensor, margin: float):
    if embeddings.ndim != 2: return None, None, None
    dists = torch.cdist(embeddings, embeddings, p=2)
    device = embeddings.device; B = embeddings.shape[0]
    eye = torch.eye(B, dtype=torch.bool, device=device)
    same = (labels[None, :] == labels[:, None])
    pos_mask = same & ~eye; neg_mask = ~same
    pos_d = dists.clone(); pos_d[~pos_mask] = -1e9
    hard_pos, _ = pos_d.max(dim=1); mean_pos = dists[pos_mask].mean().item() if pos_mask.any() else float('nan')
    neg_d = dists.clone(); neg_d[~neg_mask] = 1e9
    hard_neg, _ = neg_d.min(dim=1); mean_neg = dists[neg_mask].mean().item() if neg_mask.any() else float('nan')
    viol = torch.relu(hard_pos - hard_neg + margin); viol_frac = (viol > 0).float().mean().item()
    return float(mean_pos), float(mean_neg), float(viol_frac)
