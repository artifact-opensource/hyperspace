"""
Mixture-of-Experts layer: top-k routing with capacity limits and a load-balancing loss.

Compared with the first prototype this version
  * dispatches tokens in per-expert batches (a loop over experts, not over tokens;
    the old code made one tiny forward call per token per slot),
  * actually enforces the capacity factor (it was computed but never used),
  * returns the Switch-style auxiliary load-balancing loss,
  * renormalises the gate weights over the chosen experts.

Known limitation (shared with other capacity-limited MoEs): which tokens get dropped
depends on the other tokens in the batch, so routing is not strictly causal. Use a
large capacity_factor if you need exact per-token determinism.
"""
import torch
import torch.nn as nn
import torch.nn.functional as F

from .moe_routing import expert_capacity


class MoE(nn.Module):
    def __init__(self, d_model, num_experts, expert_dim, top_k=2, capacity_factor=1.25):
        super().__init__()
        if top_k > num_experts:
            raise ValueError("top_k cannot exceed num_experts")
        self.num_experts, self.top_k, self.capacity_factor = num_experts, top_k, capacity_factor
        self.experts = nn.ModuleList([
            nn.Sequential(nn.Linear(d_model, expert_dim), nn.GELU(), nn.Linear(expert_dim, d_model))
            for _ in range(num_experts)
        ])
        self.gate = nn.Linear(d_model, num_experts)
        self.last_dropped_fraction = 0.0   # diagnostics

    def forward(self, x):
        """x: (B, S, D) -> (output (B, S, D), aux_loss scalar)."""
        B, S, D = x.shape
        T, E, k = B * S, self.num_experts, self.top_k
        flat = x.reshape(T, D)
        probs = F.softmax(self.gate(flat).float(), dim=-1)                    # (T, E)
        topv, topi = probs.topk(k, dim=-1)                                    # (T, k)
        gate_w = topv / topv.sum(dim=-1, keepdim=True).clamp_min(1e-9)

        capacity = expert_capacity(T, k, E, self.capacity_factor)
        flat_e = topi.reshape(-1)                                             # (T*k,) token-major
        flat_t = torch.arange(T, device=x.device).repeat_interleave(k)
        flat_w = gate_w.reshape(-1)
        order = torch.argsort(flat_e, stable=True)
        counts = torch.bincount(flat_e, minlength=E)
        starts = torch.cumsum(counts, 0) - counts
        counts_l, starts_l = counts.tolist(), starts.tolist()

        out = torch.zeros_like(flat)
        kept = 0
        for e in range(E):
            c = min(counts_l[e], capacity)
            if c == 0:
                continue
            idx = order[starts_l[e]: starts_l[e] + c]
            tok = flat_t[idx]
            y = self.experts[e](flat[tok])
            out.index_add_(0, tok, (y * flat_w[idx].unsqueeze(-1)).to(out.dtype))
            kept += c
        self.last_dropped_fraction = 1.0 - kept / (T * k)

        f = counts.float() / (T * k)                                          # routed fraction (no grad)
        aux = E * torch.sum(f * probs.mean(dim=0))                            # grads flow through probs
        return out.reshape(B, S, D), aux
