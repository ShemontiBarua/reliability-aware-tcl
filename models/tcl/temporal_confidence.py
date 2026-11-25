"""[AML project] Modification 3.1 - Temporal confidence smoothing (owner: see README_AML.md).

TCL replaces the clean-label probability w_i completely at every detector refresh
(once per epoch). Here the new value is mixed with its history (exponential moving average):

    w_i(t) = beta * w_i(t-1) + (1 - beta) * w_i_raw(t)

Rules (from the project plan):
  * Smoothing starts with the first refresh whose w_i is used for target correction
    (the refresh after warm-up); that first value is the raw value itself.
  * One update per detector refresh, never per batch.
  * beta = 0 reproduces original TCL exactly.
  * The history is a registered buffer, so it is saved/restored with checkpoints.

This file does not import any other modification file.
"""
import torch
import torch.nn as nn


class TemporalConfidenceSmoother(nn.Module):

    def __init__(self, num_samples, beta):
        super().__init__()
        assert 0.0 <= beta < 1.0, 'beta must be in [0, 1)'
        self.beta = float(beta)
        self.register_buffer('history', torch.zeros(num_samples))
        self.register_buffer('initialized', torch.zeros((), dtype=torch.bool))
        self.register_buffer('num_updates', torch.zeros((), dtype=torch.long))
        self.last_stats = {}

    @torch.no_grad()
    def forward(self, raw, active):
        """raw: (N,) raw w_i from the TCL detector.
        active: True if this refresh's w_i will be used for target correction.
        Returns the w_i that TCL should use."""
        raw = raw.float()
        if not active:
            # warm-up: TCL does not use w_i yet, so nothing is smoothed or stored
            self.last_stats = {'temporal_active': 0}
            return raw
        if not bool(self.initialized):
            smoothed = raw.clone()                    # first update: raw value directly
            self.initialized.fill_(True)
        else:
            old = self.history.to(raw.device)
            smoothed = self.beta * old + (1.0 - self.beta) * raw
        prev = self.history.to(raw.device).clone() if self.num_updates > 0 else None
        self.history.copy_(smoothed)
        self.num_updates += 1

        stats = {
            'temporal_active': 1,
            'temporal_num_updates': int(self.num_updates),
            # how far smoothing moved w_i away from the raw detector output
            'temporal_mean_abs_smoothed_minus_raw': (smoothed - raw).abs().mean().item(),
            'temporal_max_abs_smoothed_minus_raw': (smoothed - raw).abs().max().item(),
            # average change of the w_i actually used, refresh to refresh
            'temporal_mean_abs_change_used': (smoothed - prev).abs().mean().item() if prev is not None else None,
        }
        self.last_stats = stats
        return smoothed


def smoothing_active(epochs_done, warmup_epochs):
    """The w_i produced after `epochs_done` finished epochs is used in epoch epochs_done + 1.
    TCL trains epoch e with corrected targets when e >= warmup_epochs (see TCL.train)."""
    return (epochs_done + 1) >= warmup_epochs
