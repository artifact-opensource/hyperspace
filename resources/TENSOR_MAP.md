---
title: Hyperspace Tensor Map
version: 0.2
category: Architecture
date: 2026-06-08
---

# Tensor Map: MPS Structure & Flow

## 1. MPS Tensor Structure
The Hyperspace Kernel utilizes a Matrix Product State (MPS) representation to manage high-dimensional state spaces with minimal parameter bloat.

### Tensor Dimensions
Each site $i$ in the chain is represented by a 3-rank tensor $A^{(i)}$:
- **Left Bond Dimension ($\chi_{i-1}$):** Connection to the previous site.
- **Physical Index ($d$):** The local state/feature dimension.
- **Right Bond Dimension ($\chi_i$):** Connection to the next site.

> **Note (v0.3.0):** the simulator's physical dimension is `d = 2` (qubits). The `d = 64` feature-dimension configuration below is a design target for a tensor-network attention head and is **not implemented**; PEPS is not implemented either.

**Standard Configuration:**
- $\chi_{max} = 128$ (Bond Dimension)
- $d = 64$ (Physical Dimension)

## 2. Contraction Flow
The flow of information through the kernel follows a sequential contraction of the MPS chain.

### Forward Pass Sequence
1. **Initialization:** The input vector is mapped to the first physical index $d_0$.
2. **Sequential Contraction:** The state is propagated through the chain:
   $$\psi_{out} = \sum_{a_1, a_2, \dots, a_{n-1}} A^{(0)}_{1, d_0, a_1} A^{(1)}_{a_1, d_1, a_2} \dots A^{(n)}_{a_{n-1}, d_n, 1}$$
3. **Local Projection:** At each gate, the tensor is projected onto the current input feature, updating the virtual bond state.

## 3. Bond Indexing
Indices are managed via a global coordinate system to prevent collision during parallel contractions:
- **Virtual Indices:** $\alpha, \beta$ (Bond transitions)
- **Physical Indices:** $\sigma$ (Feature mapping)
- **Auxiliary Indices:** $\gamma$ (Calibration offsets)
