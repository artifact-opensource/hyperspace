# Quantum-Inspired Algorithms on Classical GPUs

Quantum-inspired algorithms are classical algorithms that mimic quantum mechanical properties (superposition, entanglement, interference) to achieve speedups on classical hardware, often bypassing the need for actual qubits.

## 1. Tensor Network-Based Simulation (The Core)
The most powerful quantum-inspired approach is the use of Tensor Networks (MPS, PEPS, MERA). By representing a quantum state as a network of tensors, we can perform "quantum" operations as classical tensor contractions.
- **Speedup:** For states with low entanglement (Area Law), TNs reduce exponential complexity $O(2^N)$ to polynomial complexity $O(poly(N))$.
- **GPU Implementation:** Mapping tensor contractions to GEMM (General Matrix Multiply) allows RTX GPUs to simulate "quantum-like" behavior for hundreds of qubits.

## 2. Simulated Bifurcation (SB)
Developed by Toshiba, SB is a quantum-inspired Ising machine algorithm.
- **Mechanism:** It uses a system of nonlinear differential equations to find the ground state of an Ising model (combinatorial optimization).
- **GPU Advantage:** The differential equations can be solved in parallel for thousands of spins across GPU cores, providing massive speedups for Max-Cut and other NP-hard problems.

## 3. Quantum-Inspired Evolutionary Algorithms (QIEA)
- **Mechanism:** Uses "Q-bits" (represented as probability amplitudes) instead of binary bits in a genetic algorithm.
- **GPU Advantage:** The update of the Q-bit population is a highly parallelizable operation, fitting the SIMT (Single Instruction, Multiple Threads) architecture of GPUs.

## 4. Tensor Train (TT) Decomposition
- **Mechanism:** A generalization of MPS used for high-dimensional data compression and linear algebra.
- **GPU Advantage:** TT-cross and TT-SVD algorithms allow solving high-dimensional PDEs and linear systems that would otherwise suffer from the "curse of dimensionality."

## Summary Table: Quantum vs. Quantum-Inspired (GPU)

| Feature | Quantum Computer (QPU) | Quantum-Inspired (GPU) |
|---------|--------------------------|---------------------------|
| **State Rep** | Physical Qubits | Tensors / Probability Amplitudes |
| **Scaling** | Exponential Space (Native) | Polynomial Space (Approximate) |
| **Stability** | Decoherence / Noise | Deterministic / Stable |
| **Hardware** | Dilution Fridge / Ion Traps | RTX 4090 / H100 |
| **Best Use** | Shor's, Grover's, Chemistry | Optimization, Low-Entanglement Sim |
