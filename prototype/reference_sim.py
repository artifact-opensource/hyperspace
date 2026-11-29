"""
Exact statevector reference simulator (NumPy, O(2^n) memory).

This is NOT the product: it is the ground truth the MPS kernel and the
transpiler are validated against. Keep n <= ~22.
"""
from __future__ import annotations

from typing import Dict, List

import numpy as np

from .gates import ARITY, gate_matrix, op_params

_CCX = np.eye(8, dtype=complex)
_CCX[[6, 7]] = _CCX[[7, 6]]


def zero_state(n: int) -> np.ndarray:
    psi = np.zeros((2,) * n, dtype=complex)
    psi[(0,) * n] = 1.0
    return psi


def apply_matrix(psi: np.ndarray, U: np.ndarray, qubits: List[int]) -> np.ndarray:
    k = len(qubits)
    Ut = U.reshape((2,) * (2 * k))
    out = np.tensordot(Ut, psi, axes=(list(range(k, 2 * k)), list(qubits)))
    return np.moveaxis(out, list(range(k)), list(qubits))


def run_circuit(circuit: List[Dict], n: int, psi: np.ndarray | None = None) -> np.ndarray:
    """Return the final state as a flat vector (qubit 0 = most significant bit)."""
    state = zero_state(n) if psi is None else psi.reshape((2,) * n)
    for op in circuit:
        name = op["gate"].upper()
        qs = list(op["qubits"])
        if ARITY.get(name) != len(qs):
            raise ValueError(f"Gate {name} expects {ARITY.get(name)} qubits, got {qs}")
        U = _CCX if name in ("CCX", "TOFFOLI") else gate_matrix(name, op_params(op))
        state = apply_matrix(state, U, qs)
    return state.reshape(-1)


def circuit_unitary(circuit: List[Dict], n: int) -> np.ndarray:
    """Full 2^n x 2^n unitary (column j = image of basis state j). n <= ~10."""
    dim = 2 ** n
    cols = []
    for j in range(dim):
        e = np.zeros(dim, dtype=complex)
        e[j] = 1.0
        cols.append(run_circuit(circuit, n, e))
    return np.stack(cols, axis=1)


def equal_up_to_global_phase(a: np.ndarray, b: np.ndarray, atol: float = 1e-9) -> bool:
    a, b = a.ravel(), b.ravel()
    idx = int(np.argmax(np.abs(a)))
    if abs(a[idx]) < 1e-12 or abs(b[idx]) < 1e-12:
        return np.allclose(a, b, atol=atol)
    phase = b[idx] / a[idx]
    return bool(np.allclose(a * phase, b, atol=atol)) and abs(abs(phase) - 1) < 1e-6
