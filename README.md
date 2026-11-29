# HYPERSPACE
> Quantum Kernel (MPS) + GPU as Code

Hyperspace is a research framework for simulating quantum circuits with **Matrix Product States
(MPS)** on consumer hardware, a transpiler that targets a restricted native gate set on a coupling
graph, and **GPU as Code (GaC)**, a calibration-driven layer that decides where and how tensor and
attention workloads run.

## Status (v0.3.0)
| Component | State |
|---|---|
| MPS QPU (`prototype/mini_qpu.py`) | Real: 1-/2-qubit gates, SVD truncation, canonical form, exact expectation values and sampling. Validated against an exact simulator. |
| Transpiler (`transpiler/core.py`) | Real: basis decomposition to {CX, RZ, SX, X}, SWAP routing on any coupling graph, gate folding. Verified by unitary equivalence tests. |
| Calibration router | Real routing, **simulated** noise unless you load real device data. |
| Quantum-kernel attention (`prototype/sovereign_transformer.py`) | Real, differentiable fidelity-kernel attention. Product-state kernel: classically cheap by construction. Needs torch. |
| GaC (`resources/gac`) | Real calibrator/planner/runtime. Thresholds come from measurements. Torch-dependent paths are covered by tests that run when torch is installed. |
| GLADIUS v7 (`prototype/gladius_v7`) | Corrected architecture (residual MoE, causal attention, RoPE, LM head). No training script or data included. |
| PEPS / MERA | Not implemented. |

Nothing in this repository demonstrates quantum advantage, and none of the language-model claims
in the narrative documents are reproducible from the repo. What it does provide is a tested,
measurable foundation. See `CHANGELOG.md` for what changed and why.

## Layout
- `prototype/`   MPS QPU, gate library, exact reference simulator, quantum kernels, GLADIUS v7
- `transpiler/`  decomposition, routing, optimisation
- `experiments/` measured benchmarks (fidelity vs bond dimension, depth expansion, parameter sweeps)
- `resources/`   GaC package (`gac/`), notes, papers
- `tests/`       `python -m unittest discover tests`
- `docs/`        architecture, API reference, guides

## Quick start
```bash
pip install -r requirements.txt            # numpy, pyyaml, matplotlib
python -m unittest discover tests          # torch-dependent tests skip if torch is absent
python -m prototype.mini_qpu               # 64-qubit GHZ state with bond dimension 2
python -m experiments.mps_validation       # fidelity vs bond dimension (measured)
python -m experiments.iron_validation      # transpilation depth expansion (measured)
python rigor_test.py                       # regression + worst-case scaling
python -m prototype.gladius_v7.config prototype/gladius_v7/config/v7.yaml   # size / memory estimate
```
GPU / model work: `pip install -r requirements-gpu.txt`, then
`python resources/gac/calibrator.py calibration_<machine>.json`.

---
Hyperspace Intelligence | Artifact Virtual | 2026
