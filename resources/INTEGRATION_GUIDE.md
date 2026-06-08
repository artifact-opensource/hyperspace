---
title: Integration Guide
version: 0.2
category: Implementation
date: 2026-06-08
---

# Integration Guide: QuantumAttentionHead

## 1. Overview
This guide details the replacement of standard Multi-Head Attention (MHA) with the `QuantumAttentionHead` (QAH), which utilizes MPS-based state propagation instead of dot-product attention.

## 2. Technical Steps

### Step 1: Dependency Injection
Ensure the `hyperspace_kernel` core is initialized and the `CalibrationMap` is active.
```python
from hyperspace_kernel import HyperspaceCore, CalibrationMap
core = HyperspaceCore(calibration=CalibrationMap())
```

### Step 2: Module Replacement
Replace the `nn.MultiheadAttention` layer in the transformer block with the `QuantumAttentionHead`.

**Standard Implementation:**
```python
self.attn = nn.MultiheadAttention(embed_dim, num_heads)
```

**Hyperspace Implementation:**
```python
from hyperspace_kernel.layers import QuantumAttentionHead
self.attn = QuantumAttentionHead(
    embed_dim=embed_dim, 
    bond_dim=128, 
    depth=127, 
    core=core
)
```

### Step 3: Forward Pass Adjustment
The `QuantumAttentionHead` expects a state tensor in addition to the input sequence. Update the forward call:
```python
# Standard: x = self.attn(x, x, x)
# Hyperspace:
x, state = self.attn(x, state=initial_mps_state)
```

## 3. Verification
Run the following check to ensure the `CalibrationAwareRouter` is actively managing the flow:
```python
print(core.router.get_active_path()) 
# Expected: Path mapping showing non-linear tensor contraction
```
