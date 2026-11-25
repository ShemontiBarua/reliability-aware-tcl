"""[AML project] Modification 3.3 - Confidence-based negative-pair weighting (owner: see README_AML.md).

TCL's instance contrastive loss (SimCLR-style InfoNCE, negatives = the other images of the batch)
pushes apart ALL other images, including images of the same class. Here a negative pair (i, j)
gets weight r < 1 when both images are confidently predicted as the same class:

    L_i = -log( exp(s_pos/T) / ( exp(s_pos/T) + sum_j r_ij exp(s_ij/T) ) )
    r_ij = r  if conf_i > tau and conf_j > tau and pred_i == pred_j,   else 1

Implementation: r_ij * exp(s_ij/T) = exp(s_ij/T + log r_ij), so log r_ij is added to the negative
logits; with r = 1 the added term is exactly 0.0 and the loss equals utils/infonce.InstanceLoss.

  * Predictions: average of the softmax of both augmented views, detached (no gradient).
    Both views of one image share that prediction. They come from the same forward pass
    (no queue, no stale predictions).
  * Positive pair keeps weight 1; self-pairs stay excluded (same mask as InstanceLoss).
  * Soft weighting only (PLReMix removes these pairs; we keep them with weight r).

This file does not import any other modification file.
"""
import math
import torch
import torch.nn as nn


def mask_correlated_samples(batch_size, device):
    """Identical to InstanceLoss.mask_correlated_samples: excludes self and the positive partner."""
    N = 2 * batch_size
    mask = torch.ones((N, N), device=device)
    mask = mask.fill_diagonal_(0)
    for i in range(batch_size):
        mask[i, batch_size + i] = 0
        mask[batch_size + i, i] = 0
    return mask.bool()


@torch.no_grad()
def same_class_confident_pairs(probs, tau):
    """probs: (B, C) per-image class probabilities. Returns (2B, 2B) bool matrix of confident
    same-predicted-class pairs over the concatenated views [view1; view2]."""
    conf, pred = probs.max(dim=1)
    conf = torch.cat([conf, conf])
    pred = torch.cat([pred, pred])
    confident = conf > tau
    return confident[:, None] & confident[None, :] & (pred[:, None] == pred[None, :])


class WeightedInstanceLoss(nn.Module):

    def __init__(self, temperature, tau, r):
        super().__init__()
        assert 0.0 < r <= 1.0, 'neg_r must be in (0, 1]'
        self.temperature = temperature
        self.tau = float(tau)
        self.r = float(r)
        self.mask = None
        self.criterion = nn.CrossEntropyLoss(reduction="sum")
        self.last_stats = {}

    def forward(self, z_i, z_j, probs, clean_labels=None):
        """z_i, z_j: (B, D) normalized features of the two views (already gathered over GPUs).
        probs: (B, C) detached class probabilities per image (same order as z_i).
        clean_labels: optional (B,) TRUE labels, used ONLY for the diagnostic precision below."""
        batch_size = z_i.size(0)
        if self.mask is None or self.mask.size(0) != 2 * batch_size:
            self.mask = mask_correlated_samples(batch_size, z_i.device)
        N = 2 * batch_size
        z = torch.cat((z_i, z_j), dim=0)

        sim = torch.matmul(z, z.T) / self.temperature
        sim_i_j = torch.diag(sim, batch_size)
        sim_j_i = torch.diag(sim, -batch_size)

        with torch.no_grad():
            hit = same_class_confident_pairs(probs.detach(), self.tau)          # (N, N)
            log_r = torch.zeros_like(sim)
            if self.r < 1.0:
                log_r = log_r.masked_fill(hit, math.log(self.r))

        positive_samples = torch.cat((sim_i_j, sim_j_i), dim=0).reshape(N, 1)
        negative_samples = (sim + log_r)[self.mask].reshape(N, -1)

        labels = torch.zeros(N).to(positive_samples.device).long()
        logits = torch.cat((positive_samples, negative_samples), dim=1)
        loss = self.criterion(logits, labels)
        loss /= N

        with torch.no_grad():
            hit_neg = hit & self.mask
            n_hit = int(hit_neg.sum())
            maxp = probs.max(1)[0]
            stats = {'neg_frac_downweighted': n_hit / float(self.mask.sum()),
                     'neg_frac_confident_images': float((maxp > self.tau).float().mean()),
                     # confidence distribution (to see whether tau is ever reached)
                     'neg_conf_mean': float(maxp.mean()),
                     'neg_conf_p90': float(torch.quantile(maxp.float(), 0.9)),
                     'neg_frac_conf_gt_0.5': float((maxp > 0.5).float().mean()),
                     'neg_frac_conf_gt_0.8': float((maxp > 0.8).float().mean()),
                     'neg_frac_conf_gt_0.9': float((maxp > 0.9).float().mean())}
            if clean_labels is not None and n_hit > 0:
                cl = torch.cat([clean_labels, clean_labels])
                true_same = (cl[:, None] == cl[None, :]) & self.mask
                # of the down-weighted pairs, how many really are the same class (true false-negatives)
                stats['neg_precision_true_same_class'] = float((hit_neg & true_same).sum()) / n_hit
                # of all truly same-class negative pairs, how many were down-weighted
                stats['neg_recall_true_same_class'] = float((hit_neg & true_same).sum()) / max(1, int(true_same.sum()))
            self.last_stats = stats
        return loss
