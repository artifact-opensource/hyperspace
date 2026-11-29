---
Title: Hyperspace Architecture
Version: 2.0.0 (matches code v0.3.0)
Status: Core
---

# System Architecture

Hyperspace simulates quantum circuits as **Matrix Product States** and compiles circuits for a
restricted gate set and qubit connectivity. A separate package, **GPU as Code (GaC)**, measures
the machine it runs on and routes tensor/attention work accordingly.

## 1. Components

### `prototype/`: the MPS QPU
* `gates.py`: gate matrices; one convention everywhere (qubit 0 = most significant bit).
* `mini_qpu.py` (`HyperspaceQPU`): a chain of tensors `(left bond, 2, right bond)`.
  Single-qubit gates are exact. A two-qubit gate on neighbours is contract -> apply -> SVD ->
  truncate (`bond_dimension`, `cutoff`); non-neighbours use SWAPs. An orthogonality centre is
  tracked so truncation is optimal. Discarded weight is accumulated (`truncation_error`,
  `fidelity_estimate`). Observables: exact transfer-matrix expectation values, exact sampling.
* `reference_sim.py`: exact statevector simulator used only as ground truth in tests/experiments.
* `quantum_features.py`, `sovereign_transformer.py`: quantum fidelity-kernel attention (torch).
* `gladius_v7/`: language-model architecture (see its config module for sizing).

### `transpiler/core.py`
1. **Decompose** any 1-/2-/3-qubit gate into `{CX, RZ, SX, X}` (up to global phase).
2. **Route** on a coupling graph; SWAPs are inserted along the lowest-error path
   (`CalibrationAwareRouter`, Dijkstra on `-ln(1-p)`).
3. **Fold** (RZ merging, `SX.SX -> X`, `CX.CX` cancellation, commutation of RZ through CX
   controls and X through CX targets) to a fixed point.

`transpile()` returns the physical circuit, the final logical-to-physical layout, SWAP count,
depth before/after and an estimated success probability.

### `resources/gac/`: GPU as Code
`calibrator.py` (measure), `planner.py` (decide), `runtime.py` (execute / wrap models),
`kernels*.py` (algorithms). Decisions follow measurements; approximate algorithms (block-sparse
attention) are opt-in.

### `experiments/`
Measured benchmarks: fidelity vs bond dimension against the exact simulator, transpilation
depth expansion, configuration sweeps. Results are written to `experiments/results/`.

## 2. Data flow
```
circuit (list of dict ops)
   -> transpiler.decompose -> route (coupling graph + calibration) -> fold
   -> HyperspaceQPU.run   (MPS, chi-limited)
   -> expectation values / samples / fidelity estimate
```

## 3. What MPS can and cannot do
Cost is governed by entanglement, not qubit count. Low-entanglement circuits (GHZ states, shallow
nearest-neighbour circuits) run on hundreds of qubits with tiny bond dimension. Deep random
circuits (Quantum-Volume-like) need bond dimension about 2^(n/2) and are the worst case; there
MPS offers no advantage over a statevector (`rigor_test.py` prints the growth).
