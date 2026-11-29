"""
Hyperspace transpiler: the three passes described in thesis.md, implemented.

  1. Basis-gate decomposition   any 1-/2-/3-qubit gate  ->  {CX, RZ, SX, X}
  2. Topological routing        SWAP insertion on a coupling graph
                                (cleanest path via CalibrationAwareRouter)
  3. Gate folding / synthesis   RZ merging, SX.SX->X, CX.CX cancellation,
                                commutation of RZ through CX controls and
                                X through CX targets

Global phase is ignored (physically unobservable). Every pass is verified
against the exact simulator in tests/test_transpiler.py.

Circuit format: [{'gate': 'CX', 'qubits': [0, 1], 'params': ...}, ...]
"""
from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np

from prototype import gates as G
from prototype.calibration_router import (
    CalibrationAwareRouter,
    CalibrationMap,
    linear_coupling,
)

BASIS_GATES = ("CX", "RZ", "SX", "X")
TWO_PI = 2 * math.pi
_EPS = 1e-9

Circuit = List[Dict]


# --------------------------------------------------------------------------- helpers
def _wrap(a: float) -> float:
    """Wrap an angle to (-pi, pi]."""
    a = math.fmod(a, TWO_PI)
    if a <= -math.pi:
        a += TWO_PI
    elif a > math.pi:
        a -= TWO_PI
    return a


def _rz(q: int, a: float) -> Dict:
    return {"gate": "RZ", "qubits": [q], "params": float(a)}


def _op(name: str, qubits: Sequence[int], params=None) -> Dict:
    d = {"gate": name, "qubits": list(qubits)}
    if params is not None:
        d["params"] = params
    return d


def zyz_angles(U: np.ndarray) -> Tuple[float, float, float]:
    """U = e^{i a} RZ(phi) RY(theta) RZ(lam). Returns (theta, phi, lam)."""
    U = np.asarray(U, dtype=complex)
    det = np.linalg.det(U)
    V = U / np.sqrt(det)                      # SU(2) up to sign
    theta = 2 * math.atan2(abs(V[1, 0]), abs(V[0, 0]))
    if abs(V[0, 0]) < _EPS:                   # theta = pi: only phi - lam defined
        phi, lam = 2 * np.angle(V[1, 0]), 0.0
    elif abs(V[1, 0]) < _EPS:                 # theta = 0: only phi + lam defined
        phi, lam = 2 * np.angle(V[1, 1]), 0.0
    else:
        s = 2 * np.angle(V[1, 1])             # phi + lam
        d = 2 * np.angle(V[1, 0])             # phi - lam
        phi, lam = (s + d) / 2, (s - d) / 2
    # the half-angle trick has a pi ambiguity; pick the branch that reconstructs U
    best = None
    for dphi, dlam, sg in ((0, 0, 1), (math.pi, math.pi, 1), (math.pi, -math.pi, 1), (0, 0, -1)):
        cand = (sg * theta, phi + dphi, lam + dlam)
        M = G.RZ(cand[1]) @ G.RY(cand[0]) @ G.RZ(cand[2])
        k = int(np.argmax(np.abs(M)))
        ph = U.ravel()[k] / M.ravel()[k]
        err = np.abs(U - ph * M).max()
        if best is None or err < best[0]:
            best = (err, cand)
    t, p, l = best[1]
    return float(t), float(p), float(l)


def one_qubit_to_basis(U: np.ndarray, q: int) -> Circuit:
    """Decompose a 1-qubit unitary into RZ/SX/X on qubit q (up to global phase)."""
    theta, phi, lam = zyz_angles(U)
    theta = _wrap(theta)
    if abs(theta) < _EPS:                                  # diagonal
        return [_rz(q, phi + lam)]
    if abs(abs(theta) - math.pi / 2) < _EPS and theta > 0:  # one SX suffices
        return [_rz(q, lam - math.pi / 2), _op("SX", [q]), _rz(q, phi + math.pi / 2)]
    # generic: RZ(phi+pi) SX RZ(theta+pi) SX RZ(lam)   (time order: lam first)
    return [_rz(q, lam), _op("SX", [q]), _rz(q, theta + math.pi),
            _op("SX", [q]), _rz(q, phi + math.pi)]


_FIXED_RZ = {"Z": math.pi, "S": math.pi / 2, "SDG": -math.pi / 2, "T": math.pi / 4, "TDG": -math.pi / 4}


def _decompose_op(op: Dict) -> Circuit:
    name = op["gate"].upper()
    qs = list(op["qubits"])
    if name in ("ID", "I"):
        return []
    if name in ("X", "SX"):
        return [_op(name, qs)]
    if name == "RZ":
        return [_rz(qs[0], G.op_params(op)[0])]
    if name in ("P", "PHASE"):
        return [_rz(qs[0], G.op_params(op)[0])]
    if name in _FIXED_RZ:
        return [_rz(qs[0], _FIXED_RZ[name])]
    if name in G._FIXED_1Q or name in G._PARAM_1Q:
        return one_qubit_to_basis(G.gate_matrix(name, G.op_params(op)), qs[0])
    if name in ("CX", "CNOT"):
        return [_op("CX", qs)]
    if name == "CZ":
        c, t = qs
        h = one_qubit_to_basis(G.H, t)
        return h + [_op("CX", [c, t])] + [dict(o) for o in h]
    if name == "SWAP":
        a, b = qs
        return [_op("CX", [a, b]), _op("CX", [b, a]), _op("CX", [a, b])]
    if name in ("CCX", "TOFFOLI"):
        a, b, c = qs
        seq = [("H", [c]), ("CX", [b, c]), ("TDG", [c]), ("CX", [a, c]), ("T", [c]),
               ("CX", [b, c]), ("TDG", [c]), ("CX", [a, c]), ("T", [b]), ("T", [c]),
               ("H", [c]), ("CX", [a, b]), ("T", [a]), ("TDG", [b]), ("CX", [a, b])]
        out: Circuit = []
        for n_, q_ in seq:
            out += _decompose_op(_op(n_, q_))
        return out
    raise ValueError(f"Gate '{name}' is not supported by the transpiler")


def decompose(circuit: Circuit) -> Circuit:
    """Pass 1: rewrite every gate in the basis {CX, RZ, SX, X}."""
    out: Circuit = []
    for op in circuit:
        out.extend(_decompose_op(op))
    return out


# --------------------------------------------------------------------------- metrics
def circuit_depth(circuit: Circuit) -> int:
    t: Dict[int, int] = {}
    for op in circuit:
        d = max((t.get(q, 0) for q in op["qubits"]), default=0) + 1
        for q in op["qubits"]:
            t[q] = d
    return max(t.values(), default=0)


def gate_counts(circuit: Circuit) -> Dict[str, int]:
    c: Dict[str, int] = {}
    for op in circuit:
        c[op["gate"]] = c.get(op["gate"], 0) + 1
    return c


# --------------------------------------------------------------------------- optimiser
def _next_on(circ: Circuit, start: int, q: int) -> Optional[int]:
    for j in range(start + 1, len(circ)):
        if q in circ[j]["qubits"]:
            return j
    return None


def _optimize_once(circ: Circuit) -> Tuple[Circuit, bool]:
    n = len(circ)
    dead = [False] * n
    changed = False
    for i in range(n):
        if dead[i]:
            continue
        op = circ[i]
        name = op["gate"]
        if name == "RZ":
            q = op["qubits"][0]
            if abs(_wrap(op["params"])) < _EPS:
                dead[i] = True; changed = True
                continue
            # slide forward over CX controls to find another RZ on q
            j = i
            while True:
                j = _next_on(circ, j, q)
                while j is not None and dead[j]:
                    j = _next_on(circ, j, q)
                if j is None:
                    break
                o = circ[j]
                if o["gate"] == "RZ":
                    o["params"] = _wrap(o["params"] + op["params"])
                    dead[i] = True; changed = True
                    break
                if o["gate"] == "CX" and o["qubits"][0] == q:
                    continue
                break
        elif name == "X":
            q = op["qubits"][0]
            j = i
            while True:
                j = _next_on(circ, j, q)
                while j is not None and dead[j]:
                    j = _next_on(circ, j, q)
                if j is None:
                    break
                o = circ[j]
                if o["gate"] == "X":
                    dead[i] = dead[j] = True; changed = True
                    break
                if o["gate"] == "SX":      # X.SX = SX.X : commute, keep scanning
                    continue
                if o["gate"] == "CX" and o["qubits"][1] == q:
                    continue
                break
        elif name == "SX":
            q = op["qubits"][0]
            j = _next_on(circ, i, q)
            while j is not None and dead[j]:
                j = _next_on(circ, j, q)
            if j is not None and circ[j]["gate"] == "SX":
                circ[j] = _op("X", [q]); dead[i] = True; changed = True
        elif name == "CX":
            c, t = op["qubits"]
            for j in range(i + 1, n):
                if dead[j]:
                    continue
                o = circ[j]
                if c not in o["qubits"] and t not in o["qubits"]:
                    continue
                if o["gate"] == "CX" and o["qubits"] == [c, t]:
                    dead[i] = dead[j] = True; changed = True
                    break
                if o["gate"] == "RZ" and o["qubits"][0] == c:
                    continue
                if o["gate"] == "X" and o["qubits"][0] == t:
                    continue
                break
    return [o for o, d in zip(circ, dead) if not d], changed


def optimize(circuit: Circuit) -> Circuit:
    """Pass 3: fold/cancel gates to a fixed point (inputs must be in the basis)."""
    circ = [dict(o, qubits=list(o["qubits"])) for o in circuit]
    for _ in range(100):
        circ, changed = _optimize_once(circ)
        if not changed:
            break
    return circ


# --------------------------------------------------------------------------- result
@dataclass
class TranspileResult:
    circuit: Circuit
    final_layout: Dict[int, int]          # logical qubit -> physical qubit at the end
    n_swaps: int
    depth_before: int                     # depth of the input circuit
    depth_after: int
    counts_before: Dict[str, int] = field(default_factory=dict)
    counts_after: Dict[str, int] = field(default_factory=dict)
    noise_cost: float = 0.0               # sum of -ln(1-p) over executed CX gates

    @property
    def depth_expansion(self) -> float:
        return self.depth_after / max(self.depth_before, 1)

    @property
    def estimated_success_probability(self) -> float:
        return math.exp(-self.noise_cost)


class HyperspaceTranspiler:
    """
    transpile(circuit, n_qubits, coupling) -> TranspileResult
    decompose(circuit) -> basis-gate circuit without routing
    """

    def __init__(self, cal_map: Optional[CalibrationMap] = None, optimization_level: int = 2):
        self.cal_map = cal_map
        self.optimization_level = optimization_level

    # kept for API continuity: pass 1 only
    def decompose(self, circuit: Circuit) -> Circuit:
        return decompose(circuit)

    def transpile(
        self,
        circuit: Circuit,
        n_qubits: Optional[int] = None,
        coupling: Optional[Sequence[Tuple[int, int]]] = None,
        initial_layout: Optional[Dict[int, int]] = None,
    ) -> TranspileResult:
        n_logical = n_qubits or (max((q for o in circuit for q in o["qubits"]), default=-1) + 1)
        cal = self.cal_map
        if cal is None:
            cal = CalibrationMap(n_logical, coupling=coupling if coupling is not None else linear_coupling(n_logical), seed=0)
        elif coupling is not None:
            raise ValueError("pass either a CalibrationMap or a coupling, not both")
        if cal.num_qubits < n_logical:
            raise ValueError("device has fewer qubits than the circuit")
        router = CalibrationAwareRouter(cal)

        basis = decompose(circuit)                                # pass 1
        layout = dict(initial_layout) if initial_layout else {i: i for i in range(n_logical)}
        inv = {p: l for l, p in layout.items()}
        routed: Circuit = []
        n_swaps = 0
        for op in basis:                                          # pass 2
            if len(op["qubits"]) == 1:
                routed.append(_op(op["gate"], [layout[op["qubits"][0]]], op.get("params")))
                continue
            la, lb = op["qubits"]
            pa, pb = layout[la], layout[lb]
            if not cal.has_edge(pa, pb):
                path, _ = router.find_cleanest_path(pa, pb)
                if path is None:
                    raise ValueError(f"qubits {pa} and {pb} are not connected on this device")
                for k in range(len(path) - 2):                    # walk logical 'la' toward 'lb'
                    u, v = path[k], path[k + 1]
                    routed += [_op("CX", [u, v]), _op("CX", [v, u]), _op("CX", [u, v])]
                    n_swaps += 1
                    lu, lv = inv[u], inv[v]
                    layout[lu], layout[lv] = v, u
                    inv[u], inv[v] = lv, lu
                pa, pb = layout[la], layout[lb]
            routed.append(_op("CX", [pa, pb]))
        out = optimize(routed) if self.optimization_level >= 1 else routed   # pass 3

        cost = 0.0
        for o in out:
            if o["gate"] == "CX":
                cost += cal.get_edge_weight(*o["qubits"])
        return TranspileResult(
            circuit=out, final_layout=layout, n_swaps=n_swaps,
            depth_before=circuit_depth(circuit), depth_after=circuit_depth(out),
            counts_before=gate_counts(circuit), counts_after=gate_counts(out),
            noise_cost=cost,
        )

    @staticmethod
    def execute(circuit: Circuit, qpu) -> None:
        """Run a basis-gate circuit on a HyperspaceQPU."""
        qpu.run(circuit)


if __name__ == "__main__":
    t = HyperspaceTranspiler()
    toffoli = [_op("CCX", [0, 1, 2])]
    res = t.transpile(toffoli, 3)
    print("Toffoli on a 3-qubit line:", res.counts_before, "->", res.counts_after,
          f"| depth {res.depth_before} -> {res.depth_after}")
