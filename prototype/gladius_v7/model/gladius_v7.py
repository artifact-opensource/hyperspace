import torch
import torch.nn as nn
from .moe import MoE

class GLADIUSv7(nn.Module):
    def __init__(self, cfg):
        super().__init__()
        self.cfg = cfg
        self.emb = nn.Embedding(cfg.vocab_size, cfg.d_model)
        self.layers = nn.ModuleList([
            self._build_layer(i) for i in range(cfg.n_layers)
        ])
        self.ln_f = nn.LayerNorm(cfg.d_model)

    def _build_layer(self, idx):
        attn = nn.MultiheadAttention(
            embed_dim=self.cfg.d_model,
            num_heads=self.cfg.n_heads,
            dropout=self.cfg.attention_dropout,
            batch_first=True,
        )
        ff = nn.Sequential(
            nn.Linear(self.cfg.d_model, self.cfg.dim_feedforward),
            nn.GELU(),
            nn.Linear(self.cfg.dim_feedforward, self.cfg.d_model),
        )
        if self.cfg.moe.enabled and (idx % 4 == 0):
            moe = MoE(
                d_model=self.cfg.d_model,
                num_experts=self.cfg.moe.num_experts,
                expert_dim=self.cfg.moe.expert_ffn_dim,
                top_k=self.cfg.moe.top_k,
                capacity_factor=self.cfg.moe.capacity_factor,
            )
            return nn.ModuleDict({"attn": attn, "ff": ff, "moe": moe})
        else:
            return nn.ModuleDict({"attn": attn, "ff": ff})

    def forward(self, input_ids):
        x = self.emb(input_ids)
        for layer in self.layers:
            attn_out, _ = layer["attn"](x, x, x, need_weights=False)
            x = x + attn_out
            if "moe" in layer:
                x = layer["moe"](x)
            ff_out = layer["ff"](x)
            x = x + ff_out
        return self.ln_f(x)
