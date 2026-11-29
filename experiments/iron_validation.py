"""
Transpilation depth expansion ("Iron Gap" in thesis.md) measured with the
repo's own transpiler (and cross-checked with Qiskit when it is installed).

    python -m experiments.iron_validation
"""
import numpy as np

from prototype.calibration_router import linear_coupling
from transpiler.core import HyperspaceTranspiler, circuit_depth


def toffoli_line():
    t = HyperspaceTranspiler()
    r = t.transpile([{"gate": "CCX", "qubits": [0, 1, 2]}], 3, linear_coupling(3))
    return r


def random_logical_circuit(n, n_gates, rng):
    ops = []
    for _ in range(n_gates):
        if rng.random() < 0.5:
            ops.append({"gate": "H", "qubits": [int(rng.integers(n))]})
        else:
            a, b = (int(x) for x in rng.choice(n, 2, replace=False))
            ops.append({"gate": "CX", "qubits": [a, b]})
    return ops


def expansion_study(n=14, n_gates=10, trials=200, seed=0):
    rng = np.random.default_rng(seed)
    t = HyperspaceTranspiler()
    before, after, swaps = [], [], []
    for _ in range(trials):
        c = random_logical_circuit(n, n_gates, rng)
        r = t.transpile(c, n, linear_coupling(n))
        before.append(r.depth_before); after.append(r.depth_after); swaps.append(r.n_swaps)
    return np.array(before), np.array(after), np.array(swaps)


def main():
    r = toffoli_line()
    print(f"Toffoli on a 3-qubit line: depth {r.depth_before} -> {r.depth_after}, "
          f"gates {r.counts_before} -> {r.counts_after}")
    b, a, s = expansion_study()
    print(f"14-qubit line, 10 random H/CX gates, 200 seeds:")
    print(f"  logical depth  mean {b.mean():.1f}")
    print(f"  physical depth mean {a.mean():.1f}  (min {a.min()}, max {a.max()})")
    print(f"  expansion      mean {a.mean() / b.mean():.1f}x   swaps/circuit mean {s.mean():.1f}")
    try:  # optional cross-check
        from qiskit import QuantumCircuit, transpile
        from qiskit.providers.fake_provider import GenericBackendV2
        qc = QuantumCircuit(3); qc.ccx(0, 1, 2)
        be = GenericBackendV2(num_qubits=3, coupling_map=[(0, 1), (1, 2)], seed=1)
        print("Qiskit (level 3) Toffoli depth on the same line:",
              transpile(qc, be, optimization_level=3, seed_transpiler=1).depth())
    except Exception as e:  # pragma: no cover
        print(f"(Qiskit cross-check skipped: {type(e).__name__})")


if __name__ == "__main__":
    main()
