# Experiment Index

All results are measured by code in this repository. Regenerate with the listed command.

| Exp ID | Question | Command | Status |
|---|---|---|---|
| EXP-001 | MPS fidelity vs bond dimension (brickwork, Haar, GHZ) | `python -m experiments.mps_validation` | Done; see `resources/Hyperspace_Kernel_Bench.md` |
| EXP-002 | Transpilation depth expansion on a linear device | `python -m experiments.iron_validation` | Done |
| EXP-003 | Configuration sweep (chi x precision x circuit kind) | `python -m experiments.robotic_researcher` then `experiments.analyze_results` | Runnable |
| EXP-004 | MERA / PEPS | n/a | Not implemented |
| EXP-005 | GaC calibration on a GPU | `python resources/gac/calibrator.py out.json` | Done once (RTX 2050 data committed) |

Open objective: a tensor-network block that can sit inside GLADIUS as an attention mechanism.
The differentiable product-state kernel (`prototype/sovereign_transformer.py`) is the first step;
an entangling, trainable version is future work.
