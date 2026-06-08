---
title: Hyperspace Version Manifest
version: 0.2
category: Versioning
date: 2026-06-08
---

# Hyperspace Version Manifest

## v0.1: Static Kernel
**Status:** Legacy / Baseline
**Characteristics:**
- **Static Routing:** Tensors followed a hard-coded contraction path.
- **Fixed Bond Dimensions:** No dynamic adjustment of $\chi$ based on input complexity.
- **CPU-Only:** No hardware-aware routing.
- **Stability:** High, but inefficient.

## v0.2: Calibration-Aware Kernel
**Status:** Current Production (Experimental)
**Characteristics:**
- **Dynamic Routing:** Implementation of the `CalibrationAwareRouter` using Dijkstra's algorithm on noise.
- **Hardware Agnostic:** Ability to seamlessly switch between CPU-fallback and GPU-accelerated paths via the `CalibrationMap`.
- **Adaptive Depth:** Support for the 127-gate 'Iron Gap' architecture.
- **Stability:** Moderate; depends on the accuracy of the noise sampling.

## v0.3: Autonomous Hyperspace (Roadmap)
**Planned Characteristics:**
- **Self-Optimizing Bonds:** Automatic adjustment of bond dimensions during inference.
- **Direct-to-Iron:** Bypassing standard CUDA abstractions for raw hardware probes.
- **Zero-Noise Target:** Implementation of error-correction codes within the tensor network.
