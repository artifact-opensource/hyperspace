---
Title: Hyperspace User Guide
Version: 2.0.0 (matches code v0.3.0)
---

# User Guide

## 1. Install
```bash
pip install -r requirements.txt           # core
pip install -r requirements-gpu.txt       # torch: attention, GaC, GLADIUS
pip install -r requirements-quantum.txt   # optional Qiskit cross-checks
python -m unittest discover tests
```

## 2. Simulate a circuit
```python
from prototype.mini_qpu import HyperspaceQPU
from prototype import gates as G

qpu = HyperspaceQPU(64, bond_dimension=2)
qpu.apply_gate(G.H, 0)
for q in range(63):
    qpu.apply_two_qubit_gate(G.CX, q, q + 1)
print(qpu.expectation({0: G.Z, 63: G.Z}).real)   # 1.0
print(qpu.sample(5, seed=1))                      # all-0 or all-1 bitstrings
print(qpu.fidelity_estimate, qpu.max_bond_reached)
```
If `fidelity_estimate` drops, raise `bond_dimension`: truncation is discarding entanglement.

## 3. Compile for a device
```python
from transpiler.core import HyperspaceTranspiler
from prototype.calibration_router import ring_coupling

res = HyperspaceTranspiler().transpile(
    [{"gate": "CCX", "qubits": [0, 1, 4]}], n_qubits=6, coupling=ring_coupling(6))
print(res.depth_before, "->", res.depth_after, "| swaps:", res.n_swaps)
qpu = HyperspaceQPU(6, bond_dimension=8); qpu.run(res.circuit)
```
`res.final_layout` maps each logical qubit to the physical qubit that holds it at the end.

## 4. Experiments
```bash
python -m experiments.mps_validation     # fidelity vs chi
python -m experiments.iron_validation    # depth expansion
python -m experiments.robotic_researcher # sweep; then:
python -m experiments.analyze_results
python -m analytics.visualizer           # plot
python rigor_test.py                     # regression + worst case
```
Outputs go to `experiments/results/` and `experiments/logs/` (override with
`HYPERSPACE_RESULTS_DIR` / `HYPERSPACE_LOGS_DIR`).

## 5. GPU as Code
```bash
python resources/gac/calibrator.py calibration_mybox.json   # measure this machine (needs torch)
```
Then `GaCRuntime(calibration="calibration_mybox.json")`. See `resources/gac/README.md`.
