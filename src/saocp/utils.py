#
# Copyright (c) 2023 salesforce.com, inc.
# All rights reserved.
# SPDX-License-Identifier: Apache-2.0
# For full license text, see the LICENSE file in the repo root or https://opensource.org/licenses/Apache-2.0
#
import numpy as np
import pandas as pd


def quantile(arr, q, weights=None):
    """Compute quantile using inverted CDF method."""
    q = np.clip(q, 0, 1)
    if len(arr) == 0:
        return np.zeros(len(q)) if hasattr(q, "__len__") else 0
    if weights is None:
        return np.quantile(arr, q, method="inverted_cdf")
    assert len(weights) == len(arr)
    idx = np.argsort(arr)
    weights = np.cumsum(weights[idx])
    q_idx = np.searchsorted(weights / weights[-1], q)
    return np.asarray(arr)[idx[q_idx]]


def pinball_loss(y, yhat, q: float):
    """Pinball loss for quantile regression."""
    return np.maximum(q * (y - yhat), (1 - q) * (yhat - y))


def pinball_loss_grad(y, yhat, q: float):
    """Gradient of pinball loss."""
    return -q * (y > yhat) + (1 - q) * (y < yhat)


def robust_pinball_loss(noise_score, tau, scores, q, noise_rate, K):
    """
    Robust pinball loss that accounts for label noise.
    
    Args:
        noise_score: Score for the noisy label
        tau: Threshold
        scores: Scores for all classes
        q: Quantile level
        noise_rate: Estimated noise rate
        K: Number of classes
    """
    n1 = (1 / (1 - noise_rate))
    n2 = (noise_rate / (K * (1 - noise_rate)))
    l1 = n1 * pinball_loss(noise_score, tau, q)
    l2 = n2 * np.array([pinball_loss(scores[i], tau, q) for i in range(K)]).sum()
    return l1 + l2


def robust_pinball_loss_grad(tau, noise_score, scores, q, noise_rate, K):
    """Gradient of robust pinball loss."""
    n1 = (1 / (1 - noise_rate))
    n2 = (noise_rate / (K * (1 - noise_rate)))
    err = (noise_score > tau).astype(int) - q
    errs = (scores > tau).sum() - q
    return n1 * err + n2 * errs


class Residuals:
    """Container for residuals at different horizons."""
    
    def __init__(self, horizon):
        assert isinstance(horizon, int) and horizon > 0
        self.horizon = horizon
        self.horizon2residuals = {h + 1: [] for h in range(self.horizon)}

    def __len__(self):
        return max(len(r) for r in self.horizon2residuals.values())

    def get(self, horizon):
        assert isinstance(horizon, int) and 1 <= horizon <= self.horizon
        max_h = max(h for h, v in self.horizon2residuals.items() if 3 * len(v) >= len(self))
        return self.horizon2residuals[min(horizon, max_h)]

    def extend(self, horizon, vals):
        assert isinstance(horizon, int) and 1 <= horizon <= self.horizon
        self.horizon2residuals[horizon] += [v for v in (vals if isinstance(vals, list) else [vals]) if not np.isnan(v)]

    def remove_outliers(self):
        """Remove outliers using z-score filtering."""
        for h, resid in self.horizon2residuals.items():
            resid = np.asarray(resid)
            resid = resid[~np.isnan(resid)]
            if len(resid) > 0 and np.std(resid) > 0:
                z_score = np.abs(resid - np.mean(resid)) / np.std(resid)
                self.horizon2residuals[h] = resid[z_score < 5].tolist()
