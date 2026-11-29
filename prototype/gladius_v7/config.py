"""
GLADIUS v7 configuration, parameter counting and memory estimates.
Pure Python (no torch), so it can be tested anywhere:

    python -m prototype.gladius_v7.config prototype/gladius_v7/config/v7.yaml
"""
from __future__ import annotations

import sys
from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict

import yaml


@dataclass
class MoEConfig:
    enabled: bool = True
    every: int = 4
    num_experts: int = 8
    capacity_factor: float = 1.25
    top_k: int = 2
    expert_ffn_dim: int = 4096
    aux_loss_weight: float = 0.01


@dataclass
class ModelConfig:
    name: str = "gladius_v7"
    vocab_size: int = 32000
    d_model: int = 2048
    n_layers: int = 32
    n_heads: int = 16
    dim_feedforward: int = 8192
    max_seq_len: int = 1024
    moe: MoEConfig = field(default_factory=MoEConfig)
    dropout: float = 0.1
    attention_dropout: float = 0.1
    tie_embeddings: bool = True
    rope_theta: float = 10000.0
    gradient_checkpointing: bool = True

    def __post_init__(self):
        if self.d_model % self.n_heads:
            raise ValueError("d_model must be divisible by n_heads")
        if (self.d_model // self.n_heads) % 2:
            raise ValueError("head_dim must be even for rotary embeddings")
        if self.moe.enabled and self.moe.top_k > self.moe.num_experts:
            raise ValueError("top_k cannot exceed num_experts")

    def is_moe_layer(self, idx: int) -> bool:
        return self.moe.enabled and idx % self.moe.every == 0


def load_config(path) -> ModelConfig:
    raw = yaml.safe_load(Path(path).read_text())
    m = dict(raw["model"])
    moe = MoEConfig(**m.pop("moe", {}))
    m.setdefault("max_seq_len", raw.get("data", {}).get("seq_len", 1024))
    cfg = ModelConfig(moe=moe, gradient_checkpointing=bool(raw.get("gradient_checkpointing", True)), **m)
    return cfg


def count_parameters(cfg: ModelConfig) -> Dict[str, int]:
    """Exact parameter count of prototype.gladius_v7.model.GLADIUSv7 (verified against torch in tests)."""
    d, ff, V = cfg.d_model, cfg.dim_feedforward, cfg.vocab_size
    ln = 2 * d
    attn = (3 * d * d + 3 * d) + (d * d + d)
    dense = (d * ff + ff) + (ff * d + d)
    e, ef = cfg.moe.num_experts, cfg.moe.expert_ffn_dim
    moe = (d * e + e) + e * ((d * ef + ef) + (ef * d + d))
    n_moe = sum(cfg.is_moe_layer(i) for i in range(cfg.n_layers))
    parts = {
        "embedding": V * d,
        "lm_head": 0 if cfg.tie_embeddings else V * d,
        "attention": cfg.n_layers * attn,
        "dense_ffn": cfg.n_layers * dense,
        "moe": n_moe * moe,
        "norms": cfg.n_layers * 2 * ln + n_moe * ln + ln,
    }
    parts["total"] = sum(parts.values())
    return parts


def estimate_training_memory_gb(cfg: ModelConfig, batch_size: int, seq_len: int,
                                state_bytes_per_param: int = 16) -> Dict[str, float]:
    """
    Rough lower bound for mixed-precision AdamW training:
      16 B/param = fp16 weights (2) + fp16 grads (2) + fp32 master weights (4) + Adam m,v (8).
    Activations assume gradient checkpointing (one fp16 residual per layer plus one block of
    working memory); without checkpointing they are several times larger.
    """
    n = count_parameters(cfg)["total"]
    state = n * state_bytes_per_param
    per_layer_resid = batch_size * seq_len * cfg.d_model * 2
    block_work = batch_size * seq_len * max(cfg.dim_feedforward, 4 * cfg.d_model) * 2 * 6
    logits = batch_size * seq_len * cfg.vocab_size * 4
    act = cfg.n_layers * per_layer_resid + block_work + logits
    return {"params_B": n / 1e9, "state_GB": state / 1e9, "activations_GB": act / 1e9,
            "total_GB": (state + act) / 1e9}


if __name__ == "__main__":
    path = sys.argv[1] if len(sys.argv) > 1 else str(Path(__file__).parent / "config" / "v7.yaml")
    cfg = load_config(path)
    p = count_parameters(cfg)
    print(f"{cfg.name}: {p['total'] / 1e6:,.1f}M parameters")
    for k, v in p.items():
        if k != "total":
            print(f"  {k:10} {v / 1e6:10,.1f}M")
    raw = yaml.safe_load(Path(path).read_text())
    bs = raw.get("data", {}).get("batch_size", 1)
    m = estimate_training_memory_gb(cfg, bs, cfg.max_seq_len)
    print(f"Training memory estimate (batch {bs}, seq {cfg.max_seq_len}, checkpointing): "
          f"{m['total_GB']:.1f} GB  (state {m['state_GB']:.1f} + activations {m['activations_GB']:.1f})")
