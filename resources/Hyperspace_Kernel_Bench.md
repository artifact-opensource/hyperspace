---
title: Hyperspace Kernel Benchmarks
version: 0.2
status: Experimental
date: 2026-06-08
---

# Hyperspace Kernel Benchmarks

## 1. The Iron Gap
The 'Iron Gap' refers to the computational divergence between classical tensor representation and the Hyperspace Kernel's Matrix Product State (MPS) implementation. 

### Complexity Scaling
- **Classical Depth:** 10 layers of standard attention.
- **Hyperspace Depth:** 127 gates of entangled tensor networks.
- **The Gap:** The transition from a depth of 10 to 127 gates represents a non-linear expansion in representational capacity. While classical depth increases linearly with parameter count, the Hyperspace Kernel leverages entanglement to achieve a logarithmic compression of state space, allowing 127 gates to operate within the memory footprint of a significantly shallower classical network.

## 2. Latency Analysis (CPU-Fallback Prototype)
Current benchmarks are conducted on the CPU-fallback prototype due to ongoing CUDA driver synchronization.

### Performance Metrics
| Operation | Latency (ms) | Throughput (tokens/s) |
|-----------|--------------|-----------------------|
| Tensor Contraction | 42.5 | 23.5 |
| State Update | 18.2 | 54.9 |
| Full Forward Pass | 112.0 | 8.9 |

### Bottlenecks
- **Memory Bandwidth:** The primary constraint is the movement of bond tensors between L3 cache and main memory.
- **Contraction Overhead:** Without GPU acceleration, the MPS contraction flow relies on NumPy/SciPy, introducing significant Python-level overhead.
- **Target:** Transition to CUDA-accelerated kernels is expected to reduce latency by 2 orders of magnitude.
