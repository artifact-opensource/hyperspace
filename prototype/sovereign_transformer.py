"""
Hyperspace transformer block with quantum-kernel attention.

QuantumKernelAttention replaces dot-product scores with the state-fidelity
kernel of a rotation-encoded qubit register,
        K_ij = prod_q cos^2((q_iq - k_jq) / 2),
normalised with a softmax over log K (i.e. attention_ij ~ K_ij^(1/T)).
It is differentiable end-to-end (closed form) and causal by default.

Earlier versions of this file called a Mini-QPU whose state was never modified
and multiplied the input by its (constant 1.0) expectation value. That was a
no-op and has been removed. See prototype/quantum_features.py for how the
kernel is validated against the MPS simulator, and for its limits.

Run from the repo root:  python -m prototype.sovereign_transformer
"""
import torch
import torch.nn as nn


class QuantumKernelAttention(nn.Module):
    def __init__(self, d_model: int = 64, n_heads: int = 4, n_qubits: int = 4,
                 causal: bool = True, temperature: float = 1.0):
        super().__init__()
        if d_model % n_heads:
            raise ValueError("d_model must be divisible by n_heads")
        self.d_model, self.n_heads, self.n_qubits = d_model, n_heads, n_qubits
        self.head_dim = d_model // n_heads
        self.causal = causal
        self.temperature = temperature
        self.q_proj = nn.Linear(d_model, n_heads * n_qubits)
        self.k_proj = nn.Linear(d_model, n_heads * n_qubits)
        self.v_proj = nn.Linear(d_model, d_model)
        self.o_proj = nn.Linear(d_model, d_model)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        B, S, _ = x.shape
        H, Q = self.n_heads, self.n_qubits
        q = self.q_proj(x).view(B, S, H, Q).transpose(1, 2)          # (B,H,S,Q) angles
        k = self.k_proj(x).view(B, S, H, Q).transpose(1, 2)
        v = self.v_proj(x).view(B, S, H, self.head_dim).transpose(1, 2)
        diff = q.unsqueeze(3) - k.unsqueeze(2)                       # (B,H,S,S,Q)
        kernel = torch.cos(diff / 2.0) ** 2                          # per-qubit overlap
        log_k = torch.log(kernel.clamp_min(1e-12)).sum(-1)           # (B,H,S,S)
        logits = log_k / self.temperature
        if self.causal:
            mask = torch.ones(S, S, dtype=torch.bool, device=x.device).tril()
            logits = logits.masked_fill(~mask, float("-inf"))
        attn = torch.softmax(logits, dim=-1)
        out = (attn @ v).transpose(1, 2).reshape(B, S, self.d_model)
        return self.o_proj(out)


class HyperspaceTransformerBlock(nn.Module):
    """Pre-norm block: x + Attn(LN(x)); x + FFN(LN(x))."""

    def __init__(self, d_model: int = 64, n_heads: int = 4, n_qubits: int = 4, causal: bool = True):
        super().__init__()
        self.norm1 = nn.LayerNorm(d_model)
        self.norm2 = nn.LayerNorm(d_model)
        self.attn = QuantumKernelAttention(d_model, n_heads, n_qubits, causal)
        self.ffn = nn.Sequential(nn.Linear(d_model, 4 * d_model), nn.GELU(), nn.Linear(4 * d_model, d_model))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = x + self.attn(self.norm1(x))
        x = x + self.ffn(self.norm2(x))
        return x


if __name__ == "__main__":
    torch.manual_seed(0)
    block = HyperspaceTransformerBlock(d_model=64)
    x = torch.randn(2, 10, 64, requires_grad=True)
    y = block(x)
    assert y.shape == x.shape and torch.isfinite(y).all()
    y.sum().backward()
    assert block.attn.q_proj.weight.grad is not None and block.attn.q_proj.weight.grad.abs().sum() > 0
    x2 = x.detach().clone(); x2[:, -1] += 1.0                      # perturb the LAST token
    assert torch.allclose(block(x2)[:, :-1], block(x.detach())[:, :-1], atol=1e-5), "causality violated"
    print("OK: shape", tuple(y.shape), "| gradients flow to the quantum-angle projections | causal")
