"""
Calibration-aware routing.

CalibrationMap holds per-qubit and per-edge error rates for a coupling graph.
By default the numbers are SIMULATED (seeded, reproducible); real device data
can be loaded with CalibrationMap.from_dict()/load(). Nothing here measures
hardware.

CalibrationAwareRouter finds the lowest-error path between two qubits with
Dijkstra, using edge cost  -ln(1 - error)  (so path costs add up like
log-fidelity: exp(-cost) is the success probability of a chain of CX gates).

NOTE: on a linear chain there is exactly one simple path between two qubits,
so "avoiding noisy edges" is impossible there. Use ring/grid/heavy-hex style
couplings (see ring_coupling / grid_coupling) for routing choices to matter.
"""
from __future__ import annotations

import heapq
import json
import math
from typing import Dict, Iterable, List, Optional, Sequence, Tuple

import numpy as np

Edge = Tuple[int, int]


def _key(u: int, v: int) -> Edge:
    return (u, v) if u < v else (v, u)


def linear_coupling(n: int) -> List[Edge]:
    return [(i, i + 1) for i in range(n - 1)]


def ring_coupling(n: int) -> List[Edge]:
    return linear_coupling(n) + ([(0, n - 1)] if n > 2 else [])


def grid_coupling(rows: int, cols: int) -> List[Edge]:
    edges = []
    for r in range(rows):
        for c in range(cols):
            i = r * cols + c
            if c + 1 < cols:
                edges.append((i, i + 1))
            if r + 1 < rows:
                edges.append((i, i + cols))
    return edges


class CalibrationMap:
    """Per-qubit / per-edge error rates over an undirected coupling graph."""

    def __init__(
        self,
        num_qubits: int = 14,
        coupling: Optional[Sequence[Edge]] = None,
        seed: Optional[int] = 0,
        qubit_error_range: Tuple[float, float] = (0.001, 0.05),
        edge_error_range: Tuple[float, float] = (0.01, 0.1),
    ):
        self.num_qubits = num_qubits
        self.coupling: List[Edge] = [_key(*e) for e in (coupling if coupling is not None else linear_coupling(num_qubits))]
        for u, v in self.coupling:
            if not (0 <= u < num_qubits and 0 <= v < num_qubits) or u == v:
                raise ValueError(f"invalid edge {(u, v)} for {num_qubits} qubits")
        self._rng = np.random.default_rng(seed)
        self.qubit_noise: Dict[int, float] = {
            i: float(self._rng.uniform(*qubit_error_range)) for i in range(num_qubits)
        }
        self.edge_noise: Dict[Edge, float] = {
            e: float(self._rng.uniform(*edge_error_range)) for e in self.coupling
        }
        self._adj = self._build_adj()

    def _build_adj(self) -> Dict[int, List[int]]:
        adj: Dict[int, List[int]] = {i: [] for i in range(self.num_qubits)}
        for u, v in self.edge_noise:
            adj[u].append(v)
            adj[v].append(u)
        return adj

    def neighbors(self, u: int) -> List[int]:
        return self._adj[u]

    def has_edge(self, u: int, v: int) -> bool:
        return _key(u, v) in self.edge_noise

    def get_edge_error(self, u: int, v: int) -> float:
        return self.edge_noise.get(_key(u, v), 1.0)

    def get_edge_weight(self, u: int, v: int) -> float:
        """Additive routing cost  -ln(1-p). Missing edge -> +inf (not routable)."""
        if not self.has_edge(u, v):
            return math.inf
        return -math.log1p(-min(self.get_edge_error(u, v), 0.999999))

    def update_calibration(self, drift: float = 0.005) -> None:
        """Simulated drift (seeded). Errors are clamped to [1e-4, 0.5]."""
        for i in self.qubit_noise:
            self.qubit_noise[i] = float(np.clip(self.qubit_noise[i] + self._rng.uniform(-drift / 5, drift / 5), 1e-4, 0.5))
        for e in self.edge_noise:
            self.edge_noise[e] = float(np.clip(self.edge_noise[e] + self._rng.uniform(-drift, drift), 1e-4, 0.5))

    # ---- real data in / out -------------------------------------------------
    def to_dict(self) -> dict:
        return {
            "num_qubits": self.num_qubits,
            "qubit_noise": {str(k): v for k, v in self.qubit_noise.items()},
            "edge_noise": [[u, v, p] for (u, v), p in self.edge_noise.items()],
        }

    @classmethod
    def from_dict(cls, d: dict) -> "CalibrationMap":
        edges = [(int(u), int(v)) for u, v, _ in d["edge_noise"]]
        cm = cls(d["num_qubits"], coupling=edges, seed=0)
        cm.qubit_noise = {int(k): float(v) for k, v in d["qubit_noise"].items()}
        cm.edge_noise = {_key(int(u), int(v)): float(p) for u, v, p in d["edge_noise"]}
        cm._adj = cm._build_adj()
        return cm

    def save(self, path: str) -> None:
        with open(path, "w") as f:
            json.dump(self.to_dict(), f, indent=2)

    @classmethod
    def load(cls, path: str) -> "CalibrationMap":
        with open(path) as f:
            return cls.from_dict(json.load(f))


class CalibrationAwareRouter:
    """Dijkstra over -ln(1-error) edge costs."""

    def __init__(self, cal_map: CalibrationMap):
        self.cal_map = cal_map

    def find_cleanest_path(self, start_qubit: int, end_qubit: int) -> Tuple[Optional[List[int]], float]:
        n = self.cal_map.num_qubits
        if not (0 <= start_qubit < n and 0 <= end_qubit < n):
            raise IndexError("qubit out of range")
        dist = {start_qubit: 0.0}
        prev: Dict[int, int] = {}
        heap = [(0.0, start_qubit)]
        done = set()
        while heap:
            d, u = heapq.heappop(heap)
            if u in done:
                continue
            done.add(u)
            if u == end_qubit:
                break
            for v in self.cal_map.neighbors(u):
                nd = d + self.cal_map.get_edge_weight(u, v)
                if nd < dist.get(v, math.inf):
                    dist[v] = nd
                    prev[v] = u
                    heapq.heappush(heap, (nd, v))
        if end_qubit not in done:
            return None, math.inf
        path = [end_qubit]
        while path[-1] != start_qubit:
            path.append(prev[path[-1]])
        return path[::-1], dist[end_qubit]

    @staticmethod
    def success_probability(cost: float) -> float:
        """exp(-cost): probability that every CX along the path succeeds."""
        return math.exp(-cost)


if __name__ == "__main__":
    cal = CalibrationMap(8, coupling=ring_coupling(8), seed=3)
    router = CalibrationAwareRouter(cal)
    path, cost = router.find_cleanest_path(0, 4)
    print(f"Ring of 8, routing 0 -> 4: path={path} cost={cost:.4f} "
          f"P(success)={router.success_probability(cost):.3f}")
