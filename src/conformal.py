import torch
import numpy as np
import pandas as pd
from tqdm import tqdm

from src.saocp import SAOCP, rSAOCP


# ============================================================
# Non-conformity Score Functions
# ============================================================

class THR(object):
    """Threshold score: 1 - softmax probability of the true/predicted label."""
    
    def __call__(self, logits, label=None):
        assert len(logits.shape) <= 2, "The dimension of logits must be less than 2."
        if len(logits.shape) == 1:
            logits = logits.unsqueeze(0)
        probs = torch.softmax(logits, dim=-1)
        if label is None:
            return self._calculate_all_label(probs)
        else:
            return self._calculate_single_label(probs, label)
    
    def _calculate_single_label(self, temp_values, label):
        return 1 - temp_values[torch.arange(label.shape[0], device=temp_values.device), label]

    def _calculate_all_label(self, temp_values):
        return 1 - temp_values


class APS(object):
    """Adaptive Prediction Sets score."""
    
    def __call__(self, logits, label=None):
        assert len(logits.shape) <= 2, "The dimension of logits must be less than 2."
        if len(logits.shape) == 1:
            logits = logits.unsqueeze(0)
        probs = torch.softmax(logits, dim=-1)
        if label is None:
            return self._calculate_all_label(probs)
        else:
            return self._calculate_single_label(probs, label)

    def _calculate_all_label(self, probs):
        indices, ordered, cumsum = self._sort_sum(probs)
        U = torch.rand(probs.shape, device=probs.device)
        ordered_scores = cumsum - ordered * U
        _, sorted_indices = torch.sort(indices, descending=False, dim=-1)
        scores = ordered_scores.gather(dim=-1, index=sorted_indices)
        return scores

    def _sort_sum(self, probs):
        ordered, indices = torch.sort(probs, dim=-1, descending=True)
        cumsum = torch.cumsum(ordered, dim=-1)
        return indices, ordered, cumsum

    def _calculate_single_label(self, probs, label):
        indices, ordered, cumsum = self._sort_sum(probs)
        U = torch.rand(indices.shape[0], device=probs.device)
        idx = torch.where(indices == label.view(-1, 1))
        scores_first_rank = U * cumsum[idx]
        idx_minus_one = (idx[0], idx[1] - 1)
        scores_usual = U * ordered[idx] + cumsum[idx_minus_one]
        return torch.where(idx[1] == 0, scores_first_rank, scores_usual)


class RAPS(APS):
    """Regularized Adaptive Prediction Sets."""
    
    def __init__(self, penalty=0.05, kreg=1):
        super(RAPS, self).__init__()
        self._penalty = penalty
        self._kreg = kreg

    def _calculate_all_label(self, probs):
        indices, ordered, cumsum = self._sort_sum(probs)
        U = torch.rand(probs.shape, device=probs.device)
        reg = torch.maximum(
            self._penalty * (torch.arange(1, probs.shape[-1] + 1, device=probs.device) - self._kreg),
            torch.tensor(0, device=probs.device)
        )
        ordered_scores = cumsum - ordered * U + reg
        _, sorted_indices = torch.sort(indices, descending=False, dim=-1)
        scores = ordered_scores.gather(dim=-1, index=sorted_indices)
        return scores

    def _calculate_single_label(self, probs, label):
        indices, ordered, cumsum = self._sort_sum(probs)
        U = torch.rand(indices.shape[0], device=probs.device)
        idx = torch.where(indices == label.view(-1, 1))
        reg = torch.maximum(
            self._penalty * (idx[1] + 1 - self._kreg),
            torch.tensor(0, device=probs.device)
        )
        scores_first_rank = U * ordered[idx] + reg
        idx_minus_one = (idx[0], idx[1] - 1)
        scores_usual = U * ordered[idx] + cumsum[idx_minus_one] + reg
        return torch.where(idx[1] == 0, scores_first_rank, scores_usual)


class SAPS(APS):
    """Sorted Adaptive Prediction Sets (Huang et al., 2023)."""
    
    def __init__(self, weight=0.2):
        super(SAPS, self).__init__()
        if weight <= 0:
            raise ValueError("The parameter 'weight' must be a positive value.")
        self._weight = weight

    def _calculate_all_label(self, probs):
        indices, ordered, cumsum = self._sort_sum(probs)
        ordered[:, 1:] = self._weight
        cumsum = torch.cumsum(ordered, dim=-1)
        U = torch.rand(probs.shape, device=probs.device)
        ordered_scores = cumsum - ordered * U
        _, sorted_indices = torch.sort(indices, descending=False, dim=-1)
        scores = ordered_scores.gather(dim=-1, index=sorted_indices)
        return scores

    def _calculate_single_label(self, probs, label):
        indices, ordered, cumsum = self._sort_sum(probs)
        U = torch.rand(indices.shape[0], device=probs.device)
        idx = torch.where(indices == label.view(-1, 1))
        scores_first_rank = U * cumsum[idx]
        scores_usual = self._weight * (idx[1] - U) + ordered[:, 0]
        return torch.where(idx[1] == 0, scores_first_rank, scores_usual)


# ============================================================
# Quantile Functions: ACI, rACI, SAOCP, rSAOCP
# ============================================================

def compute_threshold_aci(scores, q_1, etas, alpha):
    """
    Adaptive threshold computation using Adaptive Conformal Inference (ACI).
    
    Args:
        scores: Non-conformity scores, shape (T,)
        q_1: Initial threshold value
        etas: Learning rates, shape (T,)
        alpha: Target miscoverage rate (e.g., 0.1 for 90% coverage)
    
    Returns:
        Threshold values at each timestep, shape (T,)
    """
    T = scores.shape[0]
    q = np.zeros(T)
    q[0] = q_1
    for t in range(T):
        err_t = (scores[t] > q[t]).astype(int)
        if t < T - 1:
            q[t + 1] = q[t] - etas[t] * (alpha - err_t)
    return q


def compute_threshold_raci(scores, scores_all, q_1, etas, alpha, noise_rate):
    """
    Robust adaptive threshold computation using Robust Adaptive Conformal Inference (rACI).
    Handles label noise by incorporating all-class scores for correction.
    
    Args:
        scores: Non-conformity scores for observed (potentially noisy) labels, shape (T,)
        scores_all: Non-conformity scores for all classes, shape (T, K)
        q_1: Initial threshold value
        etas: Learning rates, shape (T,)
        alpha: Target miscoverage rate
        noise_rate: Estimated label noise rate (epsilon)
    
    Returns:
        Threshold values at each timestep, shape (T,)
    """
    T = scores.shape[0]
    K = scores_all.shape[1]
    q = np.zeros(T)
    q[0] = q_1
    
    for t in range(T):
        err_t = (scores[t] > q[t]).astype(int)
        errs_t = (scores_all[t, :] > q[t]).sum()
        if t < T - 1:
            n1 = (1 / (1 - noise_rate))
            n2 = (noise_rate / (K * (1 - noise_rate)))
            q[t + 1] = q[t] - etas[t] * n1 * (alpha - err_t) + etas[t] * n2 * (K * alpha - errs_t)
    
    return q


# Aliases for backward compatibility
ACI = compute_threshold_aci
rACI = compute_threshold_raci
get_online_quantile = compute_threshold_aci
get_online_quantile_robustly = compute_threshold_raci


def compute_threshold_saocp(scores, scores_all, alpha):
    """
    Adaptive threshold computation using Strongly Adaptive Online Conformal Prediction (SAOCP).
    
    Args:
        scores: Non-conformity scores for observed labels, shape (T,)
        scores_all: Non-conformity scores for all classes, shape (T, K)
        alpha: Target miscoverage rate (e.g., 0.1 for 90% coverage)
    
    Returns:
        Threshold values at each timestep, shape (T,)
    """
    predictor = SAOCP(None, None, max_scale=1, lifetime=32, coverage=1-alpha+0.02)
    T = scores_all.shape[0]
    q = np.zeros(T)
    q[0] = scores[0]

    for t in tqdm(range(T)):
        _, q_ = predictor.predict(horizon=1)
        if t < T - 1:
            q[t + 1] = q_
            predictor.update(ground_truth=pd.Series([scores[t]]), forecast=pd.Series([0]), horizon=1)
    
    return q


def compute_threshold_rsaocp(scores, scores_all, alpha, noise_rate):
    """
    Robust adaptive threshold computation using Robust Strongly Adaptive Online Conformal Prediction (rSAOCP).
    Handles label noise using robust pinball loss.
    
    Args:
        scores: Non-conformity scores for observed (potentially noisy) labels, shape (T,)
        scores_all: Non-conformity scores for all classes, shape (T, K)
        alpha: Target miscoverage rate
        noise_rate: Estimated label noise rate (epsilon)
    
    Returns:
        Threshold values at each timestep, shape (T,)
    """
    K = scores_all.shape[1]
    predictor = rSAOCP(None, None, max_scale=1, lifetime=32, coverage=1-alpha+0.02, noise_rate=noise_rate, K=K)
    T = scores_all.shape[0]
    q = np.zeros(T)
    q[0] = scores[0]

    for t in tqdm(range(T)):
        _, q_ = predictor.predict(horizon=1)
        if t < T - 1:
            q[t + 1] = q_
            predictor.update(ground_truth=pd.Series([scores[t]]), scores=pd.Series(scores_all[t,:]), forecast=pd.Series([0]), horizon=1)
    
    return q


# Backward compatibility aliases
get_online_quantile_saocp = compute_threshold_saocp
get_online_quantile_saocp_robustly = compute_threshold_rsaocp
