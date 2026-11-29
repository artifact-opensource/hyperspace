---
title: Calibration Protocol
version: 0.3
category: Routing
---

# Calibration Protocol

"Calibration" means two different things in this repo; they are separate on purpose.

## 1. Device calibration (`prototype/calibration_router.py`)
`CalibrationMap` stores per-qubit and per-edge error rates for a coupling graph.
* By default the rates are **simulated** (seeded RNG), not measured.
* Real data can be supplied with `CalibrationMap.from_dict(...)` / `.load(path)`
  (`{"num_qubits", "qubit_noise", "edge_noise": [[u, v, p], ...]}`).
* Edge cost for routing is `-ln(1 - p)`, so a path's cost is its log-failure and
  `exp(-cost)` is its success probability.

`CalibrationAwareRouter.find_cleanest_path(a, b)` runs Dijkstra on those costs and returns
`(path, cost)`; `(None, inf)` if the qubits are disconnected.

Limitation: on a linear chain there is exactly one simple path between two qubits, so noise cannot
change the route. Use ring/grid/heavy-hex couplings to get routing choices. Tests cover a ring
where the router detours around a noisy edge.

## 2. Hardware calibration for GaC (`resources/gac/calibrator.py`)
Measures matmul and attention variants (CPU/CUDA, dense/sparse/flash/SDPA, Strassen) at several
sizes, derives crossover rules, and exposes `thresholds()` / `route()`. Results are saved as JSON
(`calibration_rtx2050.json` is a real example).

## Not implemented
Periodic hot-updates every N operations, threshold-triggered re-routing and automatic reset on
driver mismatch (described in earlier drafts) do not exist. `update_calibration()` simulates drift
on demand and nothing calls it automatically.
