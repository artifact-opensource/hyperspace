---
title: Integration Guide
version: 0.3
category: Implementation
---

# Integration Guide: Quantum-Kernel Attention

`QuantumKernelAttention` replaces dot-product scores with the state fidelity between rotation-
encoded qubit registers (`prototype/quantum_features.py`). It is differentiable and causal by
default. It is a *product-state* kernel: cheap and trainable, and classically simulable by
construction. Entangling encodings exist only in the (non-differentiable) MPS path.

## 1. Drop-in block
```python
from prototype.sovereign_transformer import HyperspaceTransformerBlock
block = HyperspaceTransformerBlock(d_model=256, n_heads=8, n_qubits=6, causal=True)
y = block(x)                      # x: (batch, seq, d_model)
```

## 2. Replace attention inside your own block
```python
from prototype.sovereign_transformer import QuantumKernelAttention
self.attn = QuantumKernelAttention(d_model, n_heads, n_qubits=6, causal=True, temperature=1.0)
x = x + self.attn(self.norm1(x))
```
Scores are `prod_q cos^2((q_iq - k_jq)/2)`, normalised by a softmax over their logarithm.

## 3. Validate before trusting
```bash
python -m unittest tests.test_quantum_features   # closed form vs MPS overlap; torch twin vs NumPy
python -m prototype.sovereign_transformer        # shape, gradient flow, causality (needs torch)
```

## 4. Experiment with entanglement (analysis only)
```python
from prototype.quantum_features import mps_fidelity_kernel
K = mps_fidelity_kernel(angles_a, angles_b, entangle=True)   # CZ chain between RY layers
```
This runs on the MPS simulator and has no gradient.

## 5. GaC routing for GLADIUS v7
```python
from gac.runtime import GaCRuntime
GaCRuntime(calibration="resources/gac/calibration_rtx2050.json").wrap_model(model)
```
Patches every module that exposes `set_attention_impl` (all v7 attention layers).
