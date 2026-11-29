"""
Hyperspace Mini-QPU: a Matrix Product State (MPS) quantum circuit simulator.

What this implements (and is tested against an exact statevector simulator):
  * dynamic bond dimension, starting from a product state (chi = 1)
  * single-qubit gates (exact, no truncation)
  * two-qubit gates on adjacent qubits: contract -> apply -> SVD -> truncate
  * two-qubit gates on non-adjacent qubits via SWAP routing
  * orthogonality-center (canonical form) tracking so truncation is optimal
  * exact expectation values of arbitrary product operators (transfer matrices)
  * exact sampling of measurement outcomes
  * truncation-error bookkeeping (discarded weight, fidelity estimate)

Honest limits:
  * MPS cost grows exponentially with entanglement. Deep random circuits
    (e.g. Quantum Volume) are the WORST case and need chi ~ 2^(n/2).
  * Backend is NumPy, or CuPy if installed and healthy (same code path).

Conventions: qubit 0 is the most significant bit; see prototype/gates.py.
"""
from __future__ import annotations

from typing import Dict, List, Optional

import numpy as np

from . import gates as G


def _pick_backend(device: str):
    if device in ("auto", "gpu", "cuda"):
        try:
            import cupy as cp  # type: ignore

            cp.zeros((1,))
            return cp, "GPU"
        except Exception:
            if device in ("gpu", "cuda"):
                raise
    return np, "CPU"


class HyperspaceQPU:
    def __init__(
        self,
        n_qubits: int,
        bond_dimension: int = 16,
        cutoff: float = 1e-12,
        dtype=np.complex128,
        device: str = "auto",
        verbose: bool = False,
    ):
        if n_qubits < 1:
            raise ValueError("n_qubits must be >= 1")
        if bond_dimension < 1:
            raise ValueError("bond_dimension must be >= 1")
        self.n_qubits = n_qubits
        self.bond_dimension = bond_dimension  # chi_max
        self.cutoff = cutoff                  # relative singular-value cutoff
        self.dtype = np.dtype(dtype)
        self.xp, self.device = _pick_backend(device)
        if verbose:
            print(f"Initializing QPU on {self.device} ({n_qubits} qubits, chi_max={bond_dimension})")
        self.reset()

    # ------------------------------------------------------------------ state
    def reset(self) -> None:
        xp = self.xp
        self.tensors = []
        for _ in range(self.n_qubits):
            t = xp.zeros((1, 2, 1), dtype=self.dtype)
            t[0, 0, 0] = 1.0
            self.tensors.append(t)
        self.center = 0
        self.truncation_error = 0.0      # sum of discarded weights
        self._fidelity_est = 1.0         # prod(1 - eps_i)
        self.max_bond_reached = 1
        self.two_qubit_gate_count = 0

    @property
    def fidelity_estimate(self) -> float:
        """Standard TEBD estimate of overlap with the untruncated state."""
        return self._fidelity_est

    def bond_dimensions(self) -> List[int]:
        return [int(t.shape[2]) for t in self.tensors[:-1]]

    def _asarray(self, m) -> "np.ndarray":
        return self.xp.asarray(m, dtype=self.dtype)

    # -------------------------------------------------------- canonical form
    def _shift_center(self, target: int) -> None:
        xp = self.xp
        while self.center < target:
            i = self.center
            L, _, R = self.tensors[i].shape
            Q, Rm = xp.linalg.qr(self.tensors[i].reshape(L * 2, R))
            self.tensors[i] = Q.reshape(L, 2, Q.shape[1])
            self.tensors[i + 1] = xp.tensordot(Rm, self.tensors[i + 1], axes=(1, 0))
            self.center += 1
        while self.center > target:
            i = self.center
            L, _, R = self.tensors[i].shape
            M = self.tensors[i].reshape(L, 2 * R)
            Qt, Rt = xp.linalg.qr(M.T)           # M^T = Qt Rt  ->  M = Rt^T Qt^T
            k = Qt.shape[1]
            self.tensors[i] = Qt.T.reshape(k, 2, R)
            self.tensors[i - 1] = xp.tensordot(self.tensors[i - 1], Rt.T, axes=(2, 0))
            self.center -= 1

    # ------------------------------------------------------------------ gates
    def apply_gate(self, gate_matrix: np.ndarray, target: int) -> None:
        """Apply a single-qubit gate (exact; preserves canonical form)."""
        self._check_qubit(target)
        g = self._asarray(gate_matrix)
        self.tensors[target] = self.xp.einsum("ps,lsr->lpr", g, self.tensors[target])

    def apply_two_qubit_gate(self, gate_matrix: np.ndarray, q1: int, q2: int) -> None:
        """Apply a 4x4 gate on ordered pair (q1, q2). Non-adjacent pairs use SWAPs."""
        self._check_qubit(q1)
        self._check_qubit(q2)
        if q1 == q2:
            raise ValueError("two-qubit gate needs two distinct qubits")
        g = self._asarray(gate_matrix)
        if abs(q1 - q2) == 1:
            if q1 < q2:
                self._apply_adjacent(g, q1)
            else:  # ordered pair is (right, left): conjugate by SWAP
                sw = self._asarray(G.SWAP)
                self._apply_adjacent(sw @ g @ sw, q2)
            return
        sw = G.SWAP
        if q1 < q2:
            path = list(range(q2 - 1, q1, -1))      # move q2 left to q1+1
            for p in path:
                self._apply_adjacent(self._asarray(sw), p)
            self._apply_adjacent(g, q1)
            for p in reversed(path):
                self._apply_adjacent(self._asarray(sw), p)
        else:
            path = list(range(q2, q1 - 1))          # move q2 right to q1-1
            for p in path:
                self._apply_adjacent(self._asarray(sw), p)
            swm = self._asarray(sw)
            self._apply_adjacent(swm @ g @ swm, q1 - 1)
            for p in reversed(path):
                self._apply_adjacent(self._asarray(sw), p)

    def _apply_adjacent(self, g4: "np.ndarray", q: int) -> None:
        xp = self.xp
        self._shift_center(q)
        A, B = self.tensors[q], self.tensors[q + 1]
        L, R = A.shape[0], B.shape[2]
        theta = xp.tensordot(A, B, axes=(2, 0))                    # (L,2,2,R)
        theta = xp.einsum("xyab,labr->lxyr", g4.reshape(2, 2, 2, 2), theta)
        U, s, Vh = xp.linalg.svd(theta.reshape(L * 2, 2 * R), full_matrices=False)
        s_np = np.asarray(s.get() if hasattr(s, "get") else s, dtype=float)
        total = float(np.sum(s_np ** 2))
        keep = int(np.sum(s_np > self.cutoff * s_np[0])) if s_np[0] > 0 else 1
        keep = max(1, min(keep, self.bond_dimension, len(s_np)))
        kept = float(np.sum(s_np[:keep] ** 2))
        if total > 0:
            eps = max(0.0, 1.0 - kept / total)
            self.truncation_error += eps
            self._fidelity_est *= (1.0 - eps)
            scale = np.sqrt(total / kept) if kept > 0 else 1.0
        else:
            scale = 1.0
        s_k = xp.asarray(s_np[:keep] * scale)
        self.tensors[q] = U[:, :keep].reshape(L, 2, keep)
        self.tensors[q + 1] = (s_k[:, None] * Vh[:keep]).reshape(keep, 2, R).astype(self.dtype)
        self.center = q + 1
        self.max_bond_reached = max(self.max_bond_reached, keep)
        self.two_qubit_gate_count += 1

    def apply_op(self, op: Dict) -> None:
        """Apply one circuit op ({'gate','qubits','params'}). 1- and 2-qubit gates only."""
        name = op["gate"].upper()
        qs = list(op["qubits"])
        if G.ARITY.get(name) != len(qs) or len(qs) > 2:
            raise ValueError(
                f"HyperspaceQPU natively runs 1-/2-qubit gates; got {name} on {qs}. "
                "Decompose with transpiler.core.HyperspaceTranspiler first."
            )
        m = G.gate_matrix(name, G.op_params(op))
        if len(qs) == 1:
            self.apply_gate(m, qs[0])
        else:
            self.apply_two_qubit_gate(m, qs[0], qs[1])

    def run(self, circuit: List[Dict]) -> "HyperspaceQPU":
        for op in circuit:
            self.apply_op(op)
        return self

    # ---------------------------------------------------------- observables
    def _transfer(self, ops: Dict[int, np.ndarray]):
        xp = self.xp
        E = xp.ones((1, 1), dtype=self.dtype)
        for i, A in enumerate(self.tensors):
            O = self._asarray(ops[i]) if i in ops else self._asarray(G.I2)
            E = xp.einsum("ab,atr,st,bsk->rk", E, A, O, xp.conj(A))
        return complex(E[0, 0])

    def norm(self) -> float:
        return float(np.sqrt(max(self._transfer({}).real, 0.0)))

    def expectation(self, ops: Dict[int, np.ndarray], normalize: bool = True) -> complex:
        """<psi| prod_i O_i |psi> for operators given as {site: 2x2 matrix}."""
        val = self._transfer(ops)
        if normalize:
            val /= max(self._transfer({}).real, 1e-300)
        return val

    def get_expectation_value(self, operator: np.ndarray, target: int) -> float:
        """<psi| O_target |psi> (real part; exact for Hermitian O)."""
        self._check_qubit(target)
        return float(np.real(self.expectation({target: operator})))

    def overlap(self, other: "HyperspaceQPU") -> complex:
        """<other|self>."""
        if other.n_qubits != self.n_qubits:
            raise ValueError("qubit count mismatch")
        xp = self.xp
        E = xp.ones((1, 1), dtype=self.dtype)
        for A, B in zip(self.tensors, other.tensors):
            E = xp.einsum("ab,asr,bsk->rk", E, A, xp.conj(xp.asarray(B)))
        return complex(E[0, 0])

    def to_statevector(self, max_qubits: int = 22) -> np.ndarray:
        if self.n_qubits > max_qubits:
            raise MemoryError(f"refusing to build a 2^{self.n_qubits} statevector")
        xp = self.xp
        psi = self.tensors[0].reshape(2, -1)
        for A in self.tensors[1:]:
            psi = xp.tensordot(psi, A, axes=(psi.ndim - 1, 0))
            psi = psi.reshape(-1, A.shape[2])
        out = psi.reshape(-1)
        out = np.asarray(out.get() if hasattr(out, "get") else out)
        return out / np.linalg.norm(out)

    # ------------------------------------------------------------- sampling
    def sample(self, shots: int = 1024, seed: Optional[int] = None) -> Dict[str, int]:
        """Exact sequential sampling. Keys are bitstrings, qubit 0 leftmost."""
        bits = self.sample_bits(shots, seed)
        counts: Dict[str, int] = {}
        for row in bits:
            key = "".join("1" if b else "0" for b in row)
            counts[key] = counts.get(key, 0) + 1
        return counts

    def sample_bits(self, shots: int, seed: Optional[int] = None) -> np.ndarray:
        rng = np.random.default_rng(seed)
        xp = self.xp
        n = self.n_qubits
        # right environments R[i][a,b] = contraction of sites i..n-1 with bond indices a (ket), b (bra)
        R = [None] * (n + 1)
        R[n] = xp.ones((1, 1), dtype=self.dtype)
        for i in range(n - 1, -1, -1):
            A = self.tensors[i]
            R[i] = xp.einsum("atr,btk,rk->ab", A, xp.conj(A), R[i + 1])
        v = np.ones((shots, 1), dtype=np.complex128)
        out = np.zeros((shots, n), dtype=np.int8)
        for i in range(n):
            A = np.asarray(self.tensors[i].get() if hasattr(self.tensors[i], "get") else self.tensors[i])
            Rn = np.asarray(R[i + 1].get() if hasattr(R[i + 1], "get") else R[i + 1])
            V = np.einsum("sa,atr->str", v, A)
            p = np.einsum("str,rk,stk->st", V, Rn, np.conj(V)).real
            p = np.clip(p, 0.0, None)
            psum = p.sum(axis=1, keepdims=True)
            psum[psum == 0] = 1.0
            pn = p / psum
            u = rng.random(shots)
            x = (u > pn[:, 0]).astype(np.int8)
            out[:, i] = x
            chosen = V[np.arange(shots), x, :]
            scale = np.sqrt(np.clip(p[np.arange(shots), x], 1e-300, None))
            v = chosen / scale[:, None]
        return out

    # ----------------------------------------------------------------- misc
    def memory_bytes(self) -> int:
        return int(sum(t.size * t.itemsize for t in self.tensors))

    def _check_qubit(self, q: int) -> None:
        if not (0 <= q < self.n_qubits):
            raise IndexError(f"qubit {q} out of range for {self.n_qubits} qubits")


if __name__ == "__main__":
    qpu = HyperspaceQPU(n_qubits=64, bond_dimension=2)
    qpu.apply_gate(G.H, 0)
    for q in range(63):
        qpu.apply_two_qubit_gate(G.CX, q, q + 1)
    zz = qpu.expectation({0: G.Z, 63: G.Z}).real
    print("64-qubit GHZ state on a laptop (chi=2):")
    print("  <Z_0 Z_63> =", round(zz, 12), "(exact: 1)")
    print("  <Z_0>      =", round(qpu.get_expectation_value(G.Z, 0), 12), "(exact: 0)")
    print("  max bond   =", qpu.max_bond_reached, "| memory =", qpu.memory_bytes(), "bytes")
    print("  samples    =", qpu.sample(8, seed=1))
