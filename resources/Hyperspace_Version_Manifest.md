---
title: Hyperspace Version Manifest
version: 0.3
category: Versioning
---

# Hyperspace Version Manifest

## v0.1: Static kernel (legacy)
Hard-coded contraction path, fixed bond dimension, no routing.

## v0.2: Scaffold
Introduced the `CalibrationMap` / `CalibrationAwareRouter` / transpiler interfaces. In this
version the MPS kernel had single-qubit gates only, expectation values ignored the operator, the
transpiler renamed gates without decomposing them, the router ran on a linear chain (one possible
path) with random noise, and several experiment "scores" were random numbers. Documentation
described capabilities that were not implemented.

## v0.3.0: Verified kernel (current)
* MPS QPU with two-qubit gates, SVD truncation, canonical form, exact observables and sampling.
* Transpiler with real decomposition, SWAP routing on arbitrary coupling graphs, gate folding.
* Router works on general graphs; noise is simulated (seeded) unless real data is loaded.
* Measured experiments; fabricated metrics removed.
* GaC thresholds derived from calibration; causal and mask semantics unified; Triton import fixed.
* GLADIUS v7 architecture corrected; parameter and memory estimator added.
* Test suite validating the kernel and transpiler against an exact simulator.

## Roadmap (not implemented)
* Differentiable entangling attention (needs autograd through the MPS contraction).
* PEPS / MERA.
* Real device calibration ingestion from a provider API.
* Training script, data pipeline and published loss curves for GLADIUS v7.
* GPU (CuPy) coverage in CI.
