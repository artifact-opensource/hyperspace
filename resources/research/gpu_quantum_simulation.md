# GPU Acceleration for Quantum Simulation (2025-2026)

## Overview
The current SOTA in quantum simulation on GPUs is dominated by NVIDIA's **cuQuantum** SDK. The shift has moved from simple state-vector emulation to hybrid approaches combining state-vectors, tensor networks, and stabilizer circuits to bypass the exponential memory wall.

## Core Components & Mapping
### 1. cuStateVec (State Vector Method)
- **Mechanism:** Tracks the full $2^n$ complex amplitudes.
- **GPU Mapping:** Optimized gate application kernels that minimize memory movement. 
- **Performance:** Linear scaling across multi-GPU nodes (GB200 NVL72).
- **Best for:** Deep, highly entangled circuits where approximation is not an option.

### 2. cuTensorNet (Tensor Network Method)
- **Mechanism:** Represents the quantum state as a network of tensors. Instead of storing the full state, it contracts the network to find specific amplitudes or expectation values.
- **GPU Mapping:** 
    - **Pathfinding:** Uses optimized heuristics to find the most efficient contraction order (critical for avoiding memory explosions).
    - **Contraction:** High-performance BLAS-like operations on GPUs.
- **Best for:** Large qubit counts (thousands) with relatively shallow circuits.

### 3. cuStabilizer (Stabilizer Method)
- **Mechanism:** Simulates Clifford circuits using the stabilizer formalism (Gottesman-Knill theorem).
- **GPU Mapping:** Efficient bit-manipulation and matrix updates on GPU cores.
- **Performance:** Up to 1060x speedup over CPU-based simulators (e.g., Stim) for large distance surface codes.
- **Best for:** Quantum Error Correction (QEC) research and synthetic data generation for AI decoders.

## Hardware-Software Co-design
- **Memory Management:** Use of HBM3e (Blackwell) to handle the massive state vectors.
- **Multi-Node Scaling:** cuQuantum now supports seamless distribution across supercomputer scales (e.g., NVIDIA Eos), allowing simulations of 40+ qubits with high fidelity.
- **Stability:** Transition from Python-heavy wrappers to low-level C++ APIs for maximum control over GPU registers and shared memory.

## Summary Table: Gate to GPU Operation
| Quantum Gate | GPU Implementation Strategy | cuQuantum Tool |
| :--- | :--- | :--- |
| Single-Qubit (X, Y, Z, H) | Element-wise complex multiplication / Permutation | `cuStateVec` |
| Two-Qubit (CNOT, CZ) | Strided memory access / Tensor contraction | `cuStateVec` / `cuTensorNet` |
| Clifford Circuits | Stabilizer tableau updates (Bit-ops) | `cuStabilizer` |
| Hamiltonian Dynamics | Time-dependent operator action / Trotterization | `cuQuantum Dynamics` |
