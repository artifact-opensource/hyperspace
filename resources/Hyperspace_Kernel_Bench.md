---
title: Hyperspace Kernel Benchmarks
version: 0.3
status: Measured (regenerate with the commands below)
---

# Hyperspace Kernel Benchmarks

All numbers below are produced by scripts in this repository. Timings are wall-clock on a
single-core CPU sandbox with NumPy and will differ on your hardware; fidelities do not.

## 1. MPS accuracy vs bond dimension
`python -m experiments.mps_validation` (12 qubits; fidelity = |<exact|MPS>|^2 against the exact
statevector; "est" is the kernel's own truncation-error estimate).

| Circuit | chi=2 | chi=4 | chi=8 | chi=16 | chi=32 | chi=64 |
|---|---|---|---|---|---|---|
| brickwork (RY/RZ + CX, depth 8) | 0.181 | 0.724 | 0.990 | 1.000 | 1.000 | 1.000 |
| haar (random 2-qubit unitaries, depth 12) | 0.031 | 0.161 | 0.525 | 0.864 | 0.988 | 1.000 |
| ghz (14 qubits) | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 |

The internal estimate tracks the true fidelity closely once truncation is moderate (brickwork chi=4: 0.7232 est vs 0.7240 true; haar chi=32: 0.9881 vs 0.9883) but is rougher under heavy truncation (brickwork chi=2: 0.149 est vs 0.181 true). Treat it as a guide, not a guarantee.

## 2. Worst case: bond dimension needed grows as 2^(n/2)
`python rigor_test.py` (Haar brickwork, depth = n, chi unlimited up to 2^(n/2)):

| n | max bond | fidelity | time |
|---|---|---|---|
| 8 | 16 | 1.0 | ~5 ms |
| 10 | 32 | 1.0 | ~9 ms |
| 12 | 64 | 1.0 | ~30 ms |
| 14 | 128 | 1.0 | ~120 ms |

Deep random circuits are exactly the regime where MPS has no advantage over a statevector.

## 3. Where MPS wins
* GHZ state on 64 qubits: bond dimension 2, 8 KB (`python -m prototype.mini_qpu`).
* 40-qubit nearest-neighbour brickwork, depth 4: max bond 4, estimated fidelity 1.0, 0.02 MB.
  A 40-qubit statevector would need about 17.6 TB.

## 4. Transpilation depth expansion ("Iron Gap")
`python -m experiments.iron_validation`: depth growth when abstract gates are compiled to the
native set on a 14-qubit **linear** device.

* Toffoli on a 3-qubit line: depth 1 -> 19 (15 CX, 10 RZ, 2 SX). A Toffoli needs 6 CX on all-to-all hardware.
* 10 random H/CX gates on a 14-qubit line, 200 seeds: logical depth 3.4 on average, physical
  depth 47 on average (range 5 to 116), mean expansion about 14x (13.8x), about 20 SWAPs per circuit.

The expansion is a **cost** (more gates, more error), not a gain in representational capacity.
Earlier versions of this document claimed otherwise; that was wrong and has been removed.

## 5. What is not measured here
No transformer-level latency or tokens/second figures exist in this repository. The previous
table (42.5 / 18.2 / 112 ms) was not produced by any code here and has been removed. GPU
numbers for the GaC layer are in `resources/gac/calibration_rtx2050.json` and
`resources/gac/README.md`.
