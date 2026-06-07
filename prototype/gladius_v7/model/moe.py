import torch
import torch.nn as nn

class MoE(nn.Module):
    """Very small Mixture‑of‑Experts implementation.
    It follows the classic top‑k routing with capacity factor.
    """
    def __init__(self, d_model, num_experts, expert_dim, top_k=2, capacity_factor=1.25):
        super().__init__()
        self.num_experts = num_experts
        self.top_k = top_k
        self.capacity_factor = capacity_factor
        self.experts = nn.ModuleList([
            nn.Sequential(
                nn.Linear(d_model, expert_dim),
                nn.GELU(),
                nn.Linear(expert_dim, d_model),
            ) for _ in range(num_experts)
        ])
        # gating network – simple linear projection
        self.gate = nn.Linear(d_model, num_experts)

    def forward(self, x):
        # x: (B, S, D)
        B, S, D = x.shape
        flat = x.view(-1, D)               # (B*S, D)
        logits = self.gate(flat)            # (B*S, num_experts)
        topk = torch.topk(logits, self.top_k, dim=-1)
        indices = topk.indices               # (B*S, top_k)
        scores = torch.softmax(topk.values, dim=-1)  # routing probs

        # allocate capacity per expert
        capacity = int(self.capacity_factor * (B * S) / self.num_experts)
        # buffer for expert outputs
        out = torch.zeros_like(flat)
        for i in range(self.top_k):
            idx = indices[:, i]
            prob = scores[:, i].unsqueeze(-1)
            # gather expert modules
            expert_outputs = torch.stack([self.experts[e](flat[j:j+1])
                                          for j, e in enumerate(idx)], dim=0).squeeze(1)
            out += prob * expert_outputs
        return out.view(B, S, D)
