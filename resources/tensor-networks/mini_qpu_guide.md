# Guide: Implementing a 'mini-QPU' via GPU Gates

This guide outlines how to build a classical simulation of a Quantum Processing Unit (QPU) using GPU-accelerated gates. Instead of a full statevector (which hits the 30-qubit wall), we use a **Tensor Network (MPS)** approach to allow for larger qubit counts.

## 1. Architecture Overview
The 'mini-QPU' consists of:
- **State Representation:** A Matrix Product State (MPS) where each qubit is a tensor of shape $(d, \chi, \chi)$ with $d=2$ (physical dimension) and $\chi$ as the bond dimension.
- **Gate Engine:** A set of CUDA kernels that apply unitary matrices to the tensors.
- **Contraction Engine:** A module to compute expectation values $\langle \psi | \hat{O} | \psi \rangle$.

## 2. Implementing Gates

### Single-Qubit Gates (e.g., Hadamard, Pauli-X)
A single-qubit gate $G$ is a $2 \times 2$ matrix. To apply it to the $k$-th qubit in an MPS:
1. Select the tensor $T_k$ of shape $(2, \chi_L, \chi_R)$.
2. Perform the contraction: $T'_k = G \times T_k$.
3. This is a simple matrix-tensor product, highly efficient on GPUs.

### Two-Qubit Gates (e.g., CNOT)
Two-qubit gates are more complex as they increase entanglement (bond dimension).
1. **Contract:** Combine tensors $T_k$ and $T_{k+1}$ into a single tensor of shape $(2, 2, \chi_L, \chi_R)$.
2. **Apply Gate:** Contract the $4 \times 4$ unitary gate $U$ with the combined tensor.
3. **SVD Decomposition:** To return to MPS form, perform a Singular Value Decomposition (SVD) on the resulting tensor.
4. **Truncate:** Keep only the top $\chi$ singular values to maintain the bond dimension. This is where the "approximation" happens.

## 3. The Simulation Loop
```python
# Conceptual mini-QPU Loop
1. Initialize MPS state |00...0> (Bond dimension chi=1)
2. For gate in circuit:
     If gate == SingleQubit:
         Apply_GPU_Gate(gate, qubit_id)
     If gate == TwoQubit:
         Apply_GPU_TwoQubit_Gate(gate, qubit_id, qubit_id+1)
         SVD_Truncate(qubit_id, max_chi)
3. Compute ExpectationValue(observable) via TN contraction
```

## 4. Performance Tuning for RTX GPUs
- **Batching:** Apply the same gate to multiple qubits simultaneously using batch GEMM.
- **SVD Acceleration:** Use `cuSOLVER` for the SVD step, as it is the primary bottleneck in MPS simulations.
- **Memory Management:** Pre-allocate tensors in VRAM to avoid the overhead of frequent `cudaMalloc` calls.

## 5. Limitations
- **Entanglement Limit:** If the circuit creates high entanglement (e.g., a deep random circuit), the required $\chi$ grows exponentially, and the mini-QPU will slow down or lose accuracy.
- **Precision:** Use FP64 for high-fidelity physics simulations, or FP16 for rapid prototyping/ML-inspired quantum tasks.
