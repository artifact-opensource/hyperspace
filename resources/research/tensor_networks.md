# Tensor Networks for High-Qubit Simulation (MPS & PEPS)

## Theoretical Framework
Tensor Networks (TNs) provide a way to compress the exponentially large Hilbert space by focusing on the "area law" of entanglement.

## Matrix Product States (MPS)
- **Concept:** A 1D chain of tensors. The "bond dimension" $\chi$ controls the amount of entanglement the state can represent.
- **GPU Acceleration:**
    - **SVD & QR Decomposition:** The bottleneck of MPS simulation is the Singular Value Decomposition (SVD) used for truncation. NVIDIA's `cuTensorNet` provides GPU-accelerated SVD/QR, delivering nearly 2 orders of magnitude speedup over CPUs.
    - **Gate Application:** Gates are applied as local tensor contractions, which are mapped to highly optimized GEMM (General Matrix Multiply) operations on GPUs.

## Projected Entangled Pair States (PEPS)
- **Concept:** 2D generalization of MPS. Much more powerful but computationally harder to contract.
- **SOTA (2025-2026):** Research focuses on **Approximate Contraction** using GPU-accelerated boundary MPS methods.
- **GPU Mapping:** Mapping the 2D grid of tensors to GPU memory blocks to maximize data reuse and minimize global memory latency.

## Stability and Mapping
To ensure "rock solid" stability on consumer GPUs:
1. **Bond Dimension Capping:** Dynamically adjusting $\chi$ based on available VRAM to prevent OOM (Out of Memory) crashes.
2. **Precision Switching:** Using FP16/BF16 for the bulk of contractions and FP64 only for the final normalization/SVD steps.
3. **Tiling:** Breaking large tensor contractions into tiles that fit into the L2 cache of the GPU.
