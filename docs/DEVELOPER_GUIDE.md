---
Title: Hyperspace Developer Guide
Version: 2.0.0 (matches code v0.3.0)
---

# Developer Guide

## Run everything from the repo root
Imports are package-style (`from prototype.mini_qpu import ...`). Run modules with `-m`
(`python -m prototype.mini_qpu`) or set `PYTHONPATH=.`.

## Test
```bash
python -m unittest discover tests        # ~seconds; torch-dependent tests skip without torch
python rigor_test.py                     # exact-vs-MPS regression + worst-case scaling
```
Rules for changes to the kernel or transpiler: add a test that compares against
`prototype/reference_sim.py`. A change that cannot be checked against the exact simulator for
small n is not finished.

## Performance and memory
* MPS memory is `n * 2 * chi^2 * 16 bytes` (complex128); SVD cost is `O(chi^3)` per two-qubit gate.
* The exact simulator is `O(2^n)`; `to_statevector` refuses n > 22.
* Out of memory: lower `bond_dimension`, use `complex64`, or reduce entanglement in the circuit.
* GPU backend: install CuPy; `HyperspaceQPU(device="auto")` uses it if healthy. The code path is
  the same (`xp`), but the GPU backend is not covered by the automated tests.

## GLADIUS v7 sizing
`python -m prototype.gladius_v7.config prototype/gladius_v7/config/v7.yaml` prints parameters and
a training-memory estimate; `v7_small.yaml` is sized for a 4 GB GPU.

## Conventions
Qubit 0 = most significant bit. Two-qubit matrices index `2*first + second`. Angles in radians.
No machine-specific paths: use `experiments/paths.py`.
