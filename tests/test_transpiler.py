import math
import unittest

import numpy as np

from prototype import gates as G
from prototype.calibration_router import (CalibrationAwareRouter, CalibrationMap,
                                          grid_coupling, linear_coupling, ring_coupling)
from prototype.mini_qpu import HyperspaceQPU
from prototype.reference_sim import circuit_unitary, equal_up_to_global_phase, run_circuit
from tests._util import random_circuit
from transpiler.core import (BASIS_GATES, HyperspaceTranspiler, circuit_depth, decompose,
                             one_qubit_to_basis, optimize, zyz_angles)


def random_unitary(rng):
    A = rng.normal(size=(2, 2)) + 1j * rng.normal(size=(2, 2))
    Q, R = np.linalg.qr(A)
    return Q * (np.diag(R) / abs(np.diag(R)))


def permute_outputs(U, n, final_layout):
    """Re-label output qubits of a logical unitary so logical l sits at physical final_layout[l]."""
    inv = [None] * n
    for l, p in final_layout.items():
        inv[p] = l
    cols = []
    for j in range(U.shape[1]):
        psi = U[:, j].reshape((2,) * n)
        cols.append(np.transpose(psi, inv).reshape(-1))
    return np.stack(cols, axis=1)


class TestDecomposition(unittest.TestCase):
    def test_zyz_reconstructs_random_unitaries(self):
        rng = np.random.default_rng(0)
        for _ in range(300):
            U = random_unitary(rng)
            t, p, l = zyz_angles(U)
            M = G.RZ(p) @ G.RY(t) @ G.RZ(l)
            self.assertTrue(equal_up_to_global_phase(U, M, 1e-7))

    def test_one_qubit_basis_random_unitaries(self):
        rng = np.random.default_rng(1)
        for _ in range(300):
            U = random_unitary(rng)
            ops = one_qubit_to_basis(U, 0)
            self.assertTrue(all(o["gate"] in BASIS_GATES for o in ops))
            self.assertTrue(equal_up_to_global_phase(U, circuit_unitary(ops, 1), 1e-7))

    def test_half_pi_special_case(self):
        rng = np.random.default_rng(4)
        for _ in range(100):
            phi, lam = rng.uniform(-np.pi, np.pi, 2)
            U = G.U3(np.pi / 2, phi, lam)
            ops = one_qubit_to_basis(U, 0)
            self.assertEqual(sum(o["gate"] == "SX" for o in ops), 1)
            self.assertTrue(equal_up_to_global_phase(U, circuit_unitary(ops, 1), 1e-7))

    def test_every_named_gate(self):
        names = ["H", "X", "Y", "Z", "S", "SDG", "T", "TDG", "SX", "SXDG", "ID"]
        for nm in names:
            ref = [{"gate": nm, "qubits": [0]}]
            out = decompose(ref)
            self.assertTrue(all(o["gate"] in BASIS_GATES for o in out), nm)
            self.assertTrue(equal_up_to_global_phase(circuit_unitary(ref, 1), circuit_unitary(out, 1)), nm)
        for nm in ("RX", "RY", "RZ", "P"):
            for a in (0.0, 0.3, math.pi / 2, math.pi, -2.1, 5.0):
                ref = [{"gate": nm, "qubits": [0], "params": a}]
                self.assertTrue(equal_up_to_global_phase(circuit_unitary(ref, 1),
                                                         circuit_unitary(decompose(ref), 1)), (nm, a))
        ref = [{"gate": "U", "qubits": [0], "params": [0.4, 1.1, -0.7]}]
        self.assertTrue(equal_up_to_global_phase(circuit_unitary(ref, 1), circuit_unitary(decompose(ref), 1)))

    def test_two_and_three_qubit_gates(self):
        for ref, n in (([{"gate": "CZ", "qubits": [0, 1]}], 2),
                       ([{"gate": "CZ", "qubits": [1, 0]}], 2),
                       ([{"gate": "SWAP", "qubits": [0, 2]}], 3),
                       ([{"gate": "CCX", "qubits": [0, 1, 2]}], 3),
                       ([{"gate": "CCX", "qubits": [2, 0, 1]}], 3)):
            out = decompose(ref)
            self.assertTrue(all(o["gate"] in BASIS_GATES for o in out))
            self.assertTrue(equal_up_to_global_phase(circuit_unitary(ref, n), circuit_unitary(out, n)), ref)

    def test_toffoli_uses_six_cx(self):  # claim made in thesis.md
        self.assertEqual(sum(o["gate"] == "CX" for o in decompose([{"gate": "CCX", "qubits": [0, 1, 2]}])), 6)

    def test_random_circuits(self):
        for seed in range(10):
            n = 3 + seed % 3
            ref = random_circuit(n, 30, seed=seed, three_qubit=True)
            self.assertTrue(equal_up_to_global_phase(circuit_unitary(ref, n),
                                                     circuit_unitary(decompose(ref), n)), seed)

    def test_unsupported_gate_raises(self):
        with self.assertRaises(ValueError):
            decompose([{"gate": "FOO", "qubits": [0]}])


class TestOptimizer(unittest.TestCase):
    def test_preserves_unitary_and_never_grows(self):
        for seed in range(15):
            n = 4
            base = decompose(random_circuit(n, 40, seed=seed))
            opt = optimize(base)
            self.assertLessEqual(len(opt), len(base))
            self.assertTrue(equal_up_to_global_phase(circuit_unitary(base, n), circuit_unitary(opt, n)), seed)

    def test_known_cancellations(self):
        cx = [{"gate": "CX", "qubits": [0, 1]}] * 2
        self.assertEqual(optimize(cx), [])
        self.assertEqual(optimize([{"gate": "SX", "qubits": [0]}] * 4), [])
        rz = [{"gate": "RZ", "qubits": [0], "params": 0.3}, {"gate": "RZ", "qubits": [0], "params": 0.4}]
        out = optimize(rz)
        self.assertEqual(len(out), 1)
        self.assertAlmostEqual(out[0]["params"], 0.7)
        # RZ on a CX control commutes: CX RZ(c) CX cancels the CX pair
        c = [{"gate": "CX", "qubits": [0, 1]}, {"gate": "RZ", "qubits": [0], "params": 0.5},
             {"gate": "CX", "qubits": [0, 1]}]
        self.assertEqual([o["gate"] for o in optimize(c)], ["RZ"])
        # RZ on the TARGET does not commute: nothing may be cancelled
        c = [{"gate": "CX", "qubits": [0, 1]}, {"gate": "RZ", "qubits": [1], "params": 0.5},
             {"gate": "CX", "qubits": [0, 1]}]
        self.assertEqual(len(optimize(c)), 3)


class TestRouting(unittest.TestCase):
    def check(self, circ, n, coupling):
        res = HyperspaceTranspiler().transpile(circ, n, coupling)
        edges = {tuple(sorted(e)) for e in coupling}
        for o in res.circuit:
            self.assertIn(o["gate"], BASIS_GATES)
            if o["gate"] == "CX":
                self.assertIn(tuple(sorted(o["qubits"])), edges)
        Ulog = circuit_unitary(circ, n)
        Uphys = circuit_unitary(res.circuit, n)
        self.assertTrue(equal_up_to_global_phase(permute_outputs(Ulog, n, res.final_layout), Uphys))
        return res

    def test_linear_random(self):
        for seed in range(8):
            n = 5
            self.check(random_circuit(n, 30, seed=seed, three_qubit=True), n, linear_coupling(n))

    def test_ring_and_grid(self):
        for seed in range(4):
            self.check(random_circuit(6, 30, seed=seed), 6, ring_coupling(6))
            self.check(random_circuit(6, 30, seed=seed + 10), 6, grid_coupling(2, 3))

    def test_distant_cx_inserts_swaps(self):
        res = self.check([{"gate": "CX", "qubits": [0, 4]}], 5, linear_coupling(5))
        self.assertEqual(res.n_swaps, 3)
        self.assertGreater(res.depth_after, res.depth_before)

    def test_disconnected_raises(self):
        with self.assertRaises(ValueError):
            HyperspaceTranspiler().transpile([{"gate": "CX", "qubits": [0, 3]}], 4, [(0, 1), (2, 3)])

    def test_router_avoids_noisy_edge_on_ring(self):
        cal = CalibrationMap(6, coupling=ring_coupling(6), seed=0)
        for e in cal.edge_noise:
            cal.edge_noise[e] = 0.01
        cal.edge_noise[(1, 2)] = 0.5                          # dead zone on the short side
        path, cost = CalibrationAwareRouter(cal).find_cleanest_path(0, 3)
        self.assertEqual(path, [0, 5, 4, 3])
        cal.edge_noise[(1, 2)] = 0.01
        cal.edge_noise[(4, 5)] = 0.5
        path, _ = CalibrationAwareRouter(cal).find_cleanest_path(0, 3)
        self.assertEqual(path, [0, 1, 2, 3])

    def test_linear_chain_has_no_choice(self):
        # documents the limitation: one simple path, so noise cannot change it
        for seed in range(5):
            cal = CalibrationMap(8, seed=seed)
            self.assertEqual(CalibrationAwareRouter(cal).find_cleanest_path(1, 6)[0], [1, 2, 3, 4, 5, 6])

    def test_calibration_is_reproducible_and_clamped(self):
        a, b = CalibrationMap(8, seed=5), CalibrationMap(8, seed=5)
        self.assertEqual(a.edge_noise, b.edge_noise)
        for _ in range(500):
            a.update_calibration()
        self.assertTrue(all(1e-4 <= v <= 0.5 for v in a.edge_noise.values()))
        c = CalibrationMap.from_dict(a.to_dict())
        self.assertEqual(c.edge_noise, a.edge_noise)


class TestEndToEnd(unittest.TestCase):
    def test_transpile_then_run_on_mps(self):
        n = 6
        circ = random_circuit(n, 40, seed=77, three_qubit=True)
        res = HyperspaceTranspiler().transpile(circ, n, linear_coupling(n))
        qpu = HyperspaceQPU(n, bond_dimension=8, cutoff=0.0)
        HyperspaceTranspiler.execute(res.circuit, qpu)
        ref = run_circuit(circ, n).reshape((2,) * n)
        inv = [None] * n
        for l, p in res.final_layout.items():
            inv[p] = l
        ref_phys = np.transpose(ref, inv).reshape(-1)
        self.assertGreater(abs(np.vdot(ref_phys, qpu.to_statevector())) ** 2, 1 - 1e-9)


if __name__ == "__main__":
    unittest.main()
