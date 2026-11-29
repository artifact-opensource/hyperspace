"""
Capacity-limited top-k routing, NumPy reference.

The torch MoE (moe.py) implements exactly this algorithm with torch ops; tests
check both against a brute-force per-token loop.

Policy: assignments (token, slot) are queued per expert in token-major order;
each expert keeps its first `capacity` assignments and drops the rest (a dropped
assignment contributes zero, so the residual connection passes the token through).
"""
from __future__ import annotations

import math
from typing import Dict, Tuple

import numpy as np


def expert_capacity(num_tokens: int, top_k: int, num_experts: int, capacity_factor: float) -> int:
    return max(1, math.ceil(capacity_factor * num_tokens * top_k / num_experts))


def route_assignments(topi: np.ndarray, num_experts: int, capacity: int
                      ) -> Tuple[Dict[int, Tuple[np.ndarray, np.ndarray]], np.ndarray]:
    """
    topi: (T, k) expert ids chosen for each token.
    Returns ({expert: (token_ids, slot_ids)}, counts_before_dropping).
    """
    T, k = topi.shape
    flat_e = topi.reshape(-1)
    flat_t = np.repeat(np.arange(T), k)
    order = np.argsort(flat_e, kind="stable")           # stable: keeps token-major order per expert
    counts = np.bincount(flat_e, minlength=num_experts)
    starts = np.cumsum(counts) - counts
    out = {}
    for e in range(num_experts):
        idx = order[starts[e]: starts[e] + min(int(counts[e]), capacity)]
        out[e] = (flat_t[idx], idx % k)
    return out, counts


def load_balance_loss(probs: np.ndarray, topi: np.ndarray, num_experts: int) -> float:
    """Switch-Transformer auxiliary loss: E * sum_e f_e * P_e (1.0 when perfectly balanced)."""
    T, k = topi.shape
    f = np.bincount(topi.reshape(-1), minlength=num_experts) / (T * k)
    P = probs.mean(axis=0)
    return float(num_experts * np.sum(f * P))
