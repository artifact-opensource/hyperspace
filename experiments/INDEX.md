# 🧪 HYPERSPACE EXPERIMENT INDEX
## Autonomous QPU-Tensor Optimization Log

This index tracks the autonomous search for the optimal Tensor Network (TN) configuration for the Hyperspace QPU.

| Exp ID | Hypothesis | TN Architecture | Target Metric | Status | Result |
|---------|------------|-----------------|---------------|--------|--------|
| EXP-001 | MPS Baseline | Matrix Product State | Fidelity/Latency | ⏳ | Pending |
| EXP-002 | Bond Scaling | MPS ($\chi=32, 64, 128$) | Entanglement Cap | ⏳ | Pending |
| EXP-003 | MERA-Lite | Multi-scale Entanglement | Depth Efficiency | ⏳ | Pending |
| EXP-004 | PEPS-Proto | Projected Entangled Pair | 2D Connectivity | ⏳ | Pending |
| EXP-005 | GaC-Tensors | Tiled-Fused Contractions | TFLOPS/S | ⏳ | Pending |

---
**Current Objective:** Find a TN architecture that is "Plug-and-Play" with GLADIUS Transformers, allowing the transformer to treat the TN as a native high-dimensional attention head.
