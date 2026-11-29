"""
GLADIUS v7: decoder-only transformer with rotary positions, causal attention and
sparse MoE blocks.

Fixes relative to the first prototype:
  * MoE output is ADDED to the residual stream (it used to replace it),
  * pre-norm blocks (there were no norms inside layers, only a final LayerNorm),
  * causal attention (nn.MultiheadAttention was called without a mask),
  * rotary position embeddings (there was no position information at all),
  * LM head (tied to the embedding by default) and a next-token loss,
  * attention goes through a pluggable hook (`set_attention_impl`) so the GaC runtime can
    route it: GaCRuntime.wrap_model(model) patches every attention module.

Block order matches the original: attention -> [MoE] -> dense FFN, each as x + f(norm(x)).
"""
import math

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.checkpoint import checkpoint

from .moe import MoE


def build_rope_cache(max_len: int, head_dim: int, theta: float):
    inv = 1.0 / (theta ** (torch.arange(0, head_dim, 2).float() / head_dim))
    ang = torch.outer(torch.arange(max_len).float(), inv)            # (max_len, head_dim/2)
    return ang.cos(), ang.sin()


def apply_rope(x, cos, sin):
    """x: (B, H, S, hd); cos/sin: (S, hd/2). Rotates (first half, second half) pairs."""
    x1, x2 = x.chunk(2, dim=-1)
    c, s = cos[None, None], sin[None, None]
    return torch.cat([x1 * c - x2 * s, x1 * s + x2 * c], dim=-1)


class CausalSelfAttention(nn.Module):
    def __init__(self, cfg):
        super().__init__()
        self.n_heads, self.head_dim = cfg.n_heads, cfg.d_model // cfg.n_heads
        self.qkv = nn.Linear(cfg.d_model, 3 * cfg.d_model)
        self.proj = nn.Linear(cfg.d_model, cfg.d_model)
        self.attn_dropout = cfg.attention_dropout
        self.resid_dropout = nn.Dropout(cfg.dropout)
        cos, sin = build_rope_cache(cfg.max_seq_len, self.head_dim, cfg.rope_theta)
        self.register_buffer("rope_cos", cos, persistent=False)
        self.register_buffer("rope_sin", sin, persistent=False)
        self.attn_impl = None                                         # set by GaCRuntime.wrap_model

    def set_attention_impl(self, fn):
        """fn(Q, K, V, causal) -> (B, H, S, hd). Pass None to restore the default SDPA path.
        (Attention dropout is not applied on the custom path.)"""
        self.attn_impl = fn

    def forward(self, x):
        B, S, D = x.shape
        q, k, v = self.qkv(x).view(B, S, 3, self.n_heads, self.head_dim).permute(2, 0, 3, 1, 4)
        q = apply_rope(q, self.rope_cos[:S], self.rope_sin[:S])
        k = apply_rope(k, self.rope_cos[:S], self.rope_sin[:S])
        if self.attn_impl is not None:
            y = self.attn_impl(q, k, v, True)
        else:
            y = F.scaled_dot_product_attention(q, k, v, dropout_p=self.attn_dropout if self.training else 0.0,
                                               is_causal=True)
        return self.resid_dropout(self.proj(y.transpose(1, 2).reshape(B, S, D)))


class Block(nn.Module):
    def __init__(self, cfg, idx):
        super().__init__()
        self.ln1, self.attn = nn.LayerNorm(cfg.d_model), CausalSelfAttention(cfg)
        self.use_moe = cfg.is_moe_layer(idx)
        if self.use_moe:
            self.ln_moe = nn.LayerNorm(cfg.d_model)
            self.moe = MoE(cfg.d_model, cfg.moe.num_experts, cfg.moe.expert_ffn_dim,
                           cfg.moe.top_k, cfg.moe.capacity_factor)
        self.ln2 = nn.LayerNorm(cfg.d_model)
        self.ff = nn.Sequential(nn.Linear(cfg.d_model, cfg.dim_feedforward), nn.GELU(),
                                nn.Linear(cfg.dim_feedforward, cfg.d_model), nn.Dropout(cfg.dropout))

    def forward(self, x):
        x = x + self.attn(self.ln1(x))
        aux = x.new_zeros((), dtype=torch.float32)
        if self.use_moe:
            m, aux = self.moe(self.ln_moe(x))
            x = x + m                                   # residual add (was: x = moe(x))
        x = x + self.ff(self.ln2(x))
        return x, aux


class GLADIUSv7(nn.Module):
    def __init__(self, cfg):
        super().__init__()
        self.cfg = cfg
        self.emb = nn.Embedding(cfg.vocab_size, cfg.d_model)
        self.blocks = nn.ModuleList([Block(cfg, i) for i in range(cfg.n_layers)])
        self.ln_f = nn.LayerNorm(cfg.d_model)
        self.lm_head = nn.Linear(cfg.d_model, cfg.vocab_size, bias=False)
        if cfg.tie_embeddings:
            self.lm_head.weight = self.emb.weight
        self.apply(self._init)
        scale = 0.02 / math.sqrt(2 * cfg.n_layers)       # GPT-2 style depth scaling of residual projections
        for name, p in self.named_parameters():
            if name.endswith("attn.proj.weight") or name.endswith(("ff.2.weight",)):
                nn.init.normal_(p, mean=0.0, std=scale)

    @staticmethod
    def _init(m):
        if isinstance(m, (nn.Linear, nn.Embedding)):
            nn.init.normal_(m.weight, mean=0.0, std=0.02)
            if getattr(m, "bias", None) is not None:
                nn.init.zeros_(m.bias)

    def forward(self, input_ids, labels=None):
        if input_ids.shape[1] > self.cfg.max_seq_len:
            raise ValueError(f"sequence length {input_ids.shape[1]} > max_seq_len {self.cfg.max_seq_len}")
        x = self.emb(input_ids)
        aux_total = x.new_zeros((), dtype=torch.float32)
        for blk in self.blocks:
            if self.cfg.gradient_checkpointing and self.training and torch.is_grad_enabled():
                x, aux = checkpoint(blk, x, use_reentrant=False)
            else:
                x, aux = blk(x)
            aux_total = aux_total + aux
        hidden = self.ln_f(x)
        logits = self.lm_head(hidden)
        out = {"logits": logits, "hidden": hidden, "aux_loss": aux_total}
        if labels is not None:
            lm = F.cross_entropy(logits[:, :-1].reshape(-1, logits.size(-1)).float(),
                                 labels[:, 1:].reshape(-1), ignore_index=-100)
            out["lm_loss"] = lm
            out["loss"] = lm + self.cfg.moe.aux_loss_weight * aux_total
        return out
