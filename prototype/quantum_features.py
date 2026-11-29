"""
Quantum fidelity kernels (NumPy reference implementation).

A token is mapped to rotation angles theta in R^Q and encoded as the state
    |psi(theta)> = (x)_q RY(theta_q)|0>.
The kernel between two tokens is the state fidelity
    K(theta, phi) = |<psi(theta)|psi(phi)>|^2 .

For this PRODUCT-state encoding the overlap has the closed form
    K = prod_q cos^2((theta_q - phi_q)/2)
which is exactly what the differentiable PyTorch module uses. It is verified
against the MPS simulator in tests/test_quantum_features.py.

Be honest about what it is: a product-state kernel is classically trivial
(that is why it is cheap and differentiable). Entanglement only enters through
mps_fidelity_kernel(..., entangle=True), which uses the MPS simulator and is
NOT differentiable. Treat it as an experiment, not as a quantum advantage.
"""
from __future__ import annotations

import numpy as np

from . import gates as G
from .mini_qpu import HyperspaceQPU


def fidelity_kernel_closed_form(A: np.ndarray, B: np.ndarray) -> np.ndarray:
    """A: (N,Q) angles, B: (M,Q) angles -> (N,M) kernel matrix."""
    d = A[:, None, :] - B[None, :, :]
    return np.prod(np.cos(d / 2.0) ** 2, axis=-1)


def encode(angles: np.ndarray, entangle: bool = False, bond_dimension: int = 16) -> HyperspaceQPU:
    q = len(angles)
    qpu = HyperspaceQPU(q, bond_dimension=bond_dimension)
    for i, a in enumerate(angles):
        qpu.apply_gate(G.RY(float(a)), i)
    if entangle:
        for i in range(q - 1):
            qpu.apply_two_qubit_gate(G.CZ, i, i + 1)
        for i, a in enumerate(angles):
            qpu.apply_gate(G.RY(float(a)), i)
    return qpu


def mps_fidelity_kernel(A: np.ndarray, B: np.ndarray, entangle: bool = False,
                        bond_dimension: int = 16) -> np.ndarray:
    K = np.zeros((len(A), len(B)))
    sa = [encode(a, entangle, bond_dimension) for a in A]
    sb = [encode(b, entangle, bond_dimension) for b in B]
    for i, x in enumerate(sa):
        for j, y in enumerate(sb):
            K[i, j] = abs(x.overlap(y)) ** 2
    return K


def kernel_attention_reference(x, Wq, Wk, Wv, Wo, n_heads, n_qubits, causal=True, temperature=1.0):
    """
    NumPy twin of prototype.sovereign_transformer.QuantumKernelAttention.
    x: (S, D); Wq/Wk: (D, H*Q); Wv/Wo: (D, D). Biases omitted (set to zero in the torch twin).
    """
    S, D = x.shape
    H, Q = n_heads, n_qubits
    q = (x @ Wq).reshape(S, H, Q)
    k = (x @ Wk).reshape(S, H, Q)
    v = (x @ Wv).reshape(S, H, D // H)
    out = np.zeros((S, H, D // H))
    for h in range(H):
        Kmat = fidelity_kernel_closed_form(q[:, h], k[:, h])
        logits = np.log(np.maximum(Kmat, 1e-12)) / temperature
        if causal:
            logits = np.where(np.tril(np.ones((S, S), bool)), logits, -np.inf)
        logits = logits - logits.max(axis=-1, keepdims=True)
        w = np.exp(logits)
        w /= w.sum(axis=-1, keepdims=True)
        out[:, h] = w @ v[:, h]
    return out.reshape(S, D) @ Wo
