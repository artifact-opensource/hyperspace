"""
Measured benchmarks for the MPS kernel. Everything reported here is computed:
  * fidelity      = |<exact|mps>|^2 against the exact statevector (n <= EXACT_MAX)
  * est. fidelity = the kernel's own truncation-error bookkeeping
  * latency       = wall-clock seconds for qpu.run(...) (hardware dependent!)
  * max_bond      = largest bond dimension actually used

Circuit kinds
  'brickwork' : layers of random RY/RZ + CX on alternating bonds (moderate entanglement)
  'haar'      : brickwork of Haar-random 2-qubit unitaries (Quantum-Volume-like).
                This is the WORST CASE for MPS: bond dimension must reach 2^(n/2).
  'ghz'       : H + CX chain (chi = 2 for any n; shows where MPS shines)
"""
from __future__ import annotations

import time
from typing import Dict

import numpy as np

from prototype import gates as G
from prototype.mini_qpu import HyperspaceQPU
from prototype.reference_sim import apply_matrix, run_circuit, zero_state

EXACT_MAX = 14


def haar_unitary(rng, dim=4):
    A = rng.normal(size=(dim, dim)) + 1j * rng.normal(size=(dim, dim))
    Q, R = np.linalg.qr(A)
    return Q * (np.diag(R) / np.abs(np.diag(R)))


def brickwork_circuit(n: int, depth: int, rng) -> list:
    ops = []
    for layer in range(depth):
        for q in range(n):
            ops.append({"gate": "RY", "qubits": [q], "params": float(rng.uniform(0, 2 * np.pi))})
            ops.append({"gate": "RZ", "qubits": [q], "params": float(rng.uniform(0, 2 * np.pi))})
        for q in range(layer % 2, n - 1, 2):
            ops.append({"gate": "CX", "qubits": [q, q + 1]})
    return ops


def ghz_circuit(n: int) -> list:
    return [{"gate": "H", "qubits": [0]}] + [{"gate": "CX", "qubits": [q, q + 1]} for q in range(n - 1)]


def bench_config(kind: str, n: int, depth: int, chi: int, dtype=np.complex128,
                 cutoff: float = 1e-12, seed: int = 0) -> Dict:
    rng = np.random.default_rng(seed)
    qpu = HyperspaceQPU(n, bond_dimension=chi, cutoff=cutoff, dtype=dtype)
    exact = None
    if kind == "haar":
        pairs = []
        for layer in range(depth):
            for q in range(layer % 2, n - 1, 2):
                pairs.append((q, haar_unitary(rng)))
        t0 = time.perf_counter()
        for q, U in pairs:
            qpu.apply_two_qubit_gate(U, q, q + 1)
        latency = time.perf_counter() - t0
        if n <= EXACT_MAX:
            psi = zero_state(n)
            for q, U in pairs:
                psi = apply_matrix(psi, U, [q, q + 1])
            exact = psi.reshape(-1)
        n_gates = len(pairs)
    else:
        circ = ghz_circuit(n) if kind == "ghz" else brickwork_circuit(n, depth, rng)
        t0 = time.perf_counter()
        qpu.run(circ)
        latency = time.perf_counter() - t0
        if n <= EXACT_MAX:
            exact = run_circuit(circ, n)
        n_gates = len(circ)
    fid = None
    if exact is not None:
        fid = float(abs(np.vdot(exact, qpu.to_statevector())) ** 2)
    return {
        "kind": kind, "n_qubits": n, "depth": depth, "bond_dimension": chi,
        "precision": np.dtype(dtype).name, "cutoff": cutoff, "seed": seed, "n_gates": n_gates,
        "fidelity": fid, "fidelity_estimate": qpu.fidelity_estimate,
        "truncation_error": qpu.truncation_error, "max_bond": qpu.max_bond_reached,
        "latency_s": latency, "memory_bytes": qpu.memory_bytes(),
    }
