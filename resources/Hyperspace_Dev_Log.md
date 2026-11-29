---
title: Hyperspace Development Log
version: 0.2
category: History
date: 2026-06-08
---

# Hyperspace Development Log

## Phase 1: The Genesis (MPS Prototype)
- **Objective:** Implement a basic Matrix Product State (MPS) to replace linear attention.
- **Outcome:** Successful proof-of-concept. Observed that a small bond dimension ($\chi=16$) could approximate simple sequence dependencies.
- **Key Discovery:** The 'Iron Gap' emerged here; the ability to scale depth without proportional memory increase was validated.

## Phase 2: The Crisis
- **Disk Space Exhaustion:** During the first large-scale tensor contraction test, temporary swap files consumed 400GB of the system drive, leading to a kernel panic.
- **Resolution:** Implemented lazy-loading for bond tensors and shifted temporary storage to a dedicated high-speed NVMe partition.

## Phase 3: The Driver Wall
- **CUDA Mismatch:** Attempted to deploy the kernel on a mixed-GPU environment. Encountered a critical `CUDA_ERROR_INVALID_DEVICE` due to a version mismatch between the host driver and the container toolkit.
- **Resolution:** Developed the CPU-fallback prototype to maintain development velocity. This forced the implementation of the `CalibrationAwareRouter` to handle the latency delta between CPU and GPU.

## Phase 4: Stability & Calibration
- **Current State:** Stable v0.2.
- **Achievement:** Integration of the `CalibrationMap`. *(Editor's note, v0.3.0: in v0.2 the noise values were random numbers and the router ran on a linear chain, so no real hardware-aware routing happened. See Phase 5.)*
- **Next Milestone:** Full CUDA re-integration and scaling to 500M parameter equivalent state space.

## Phase 5: Audit and Rebuild (v0.3.0)
- **Finding:** an audit showed that the quantum kernel had regressed to a scaffold: no two-qubit
  gates, an expectation value that ignored its operator (returned 0.5 for the identity after a
  Hadamard), a transpiler that only renamed gates, an attention head that multiplied by exactly 1.0,
  and experiment scores that were random draws. Several documents described unimplemented features.
- **Rebuild:** MPS QPU with SVD truncation and canonical form; real transpiler; general-graph router;
  measured experiments; a test suite that checks everything against an exact simulator.
- **GaC:** calibration data showed CUDA dense attention beating CPU block-sparse at every measured
  size; thresholds now follow measurements and the approximate path is opt-in.
- **GLADIUS v7:** residual MoE, causal attention, RoPE, LM head, vectorised dispatch; the 2.75B
  reference config is documented as not trainable on a 4 GB GPU and a 138M config added.
- **Lesson:** a claim is a liability until a test or a command reproduces it.
