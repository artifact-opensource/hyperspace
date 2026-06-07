# Feasibility of Tensor Network Simulations on Consumer GPUs (RTX Series)

## The 30-Qubit Statevector Wall
In standard quantum simulation, the statevector grows as $2^N$. For $N=30$, the statevector requires $2^{30}$ complex numbers. Using double precision (16 bytes per complex number), this is:
$2^{30} \times 16 \text{ bytes} \approx 17.18 \text{ GB}$.
This fits in a high-end consumer GPU (e.g., RTX 3090/4090 with 24GB VRAM), but $N=31$ would require $\approx 34 \text{ GB}$, exceeding most consumer hardware.

## Bypassing the Wall with Tensor Networks
Tensor Networks (TNs) bypass this by approximating the state as a contraction of smaller tensors.

### 1. Matrix Product States (MPS)
- **Concept:** Decomposes a high-order tensor into a chain of 3rd-order tensors (bond dimension $\chi$).
- **Complexity:** Memory scales linearly with $N$ and polynomially with $\chi$ ($O(N \cdot d \cdot \chi^2)$).
- **GPU Feasibility:** Extremely high. MPS simulations can handle hundreds of qubits on an RTX GPU, provided the entanglement (bond dimension) remains low (Area Law).

### 2. Multi-scale Entanglement Renormalization Ansatz (MERA)
- **Concept:** A hierarchical TN that captures entanglement at multiple scales.
- **Complexity:** Higher than MPS but still polynomial.
- **GPU Feasibility:** High. MERA is particularly suited for GPUs due to its recursive structure, which can be mapped to parallel tensor contractions.

## RTX Series Advantages
- **Tensor Cores:** Specialized hardware for FP16/BF16 matrix multiplication (GEMM), which is the fundamental operation of TN contraction.
- **VRAM Bandwidth:** High-speed GDDR6X allows for rapid movement of tensor slices during contraction.
- **CUDA Ecosystem:** Libraries like cuTENSOR and cuBLAS provide optimized kernels for the exact operations needed (contraction, SVD, QR).

## Verdict
Consumer GPUs are highly feasible for TN simulations. The "wall" is shifted from a hard memory limit ($2^N$) to a precision/fidelity limit (bond dimension $\chi$). For systems with limited entanglement, RTX GPUs can simulate systems far beyond the 30-qubit limit.
