import unittest

import numpy as np

from prototype import gates as G
from prototype.mini_qpu import HyperspaceQPU
from prototype.reference_sim import run_circuit
from tests._util import random_circuit


def fid(a, b):
    return abs(np.vdot(a, b)) ** 2


class TestMPSAgainstExact(unittest.TestCase):
    def test_random_circuits_exact_when_chi_large(self):
        for seed in range(12):
            n = 4 + seed % 4
            circ = random_circuit(n, 40, seed=seed)
            ref = run_circuit(circ, n)
            qpu = HyperspaceQPU(n, bond_dimension=2 ** (n // 2), cutoff=0.0).run(circ)
            self.assertGreater(fid(ref, qpu.to_statevector()), 1 - 1e-10, f"seed {seed}")
            self.assertLess(qpu.truncation_error, 1e-12)

    def test_statevector_phase_exact_adjacent_only(self):
        circ = random_circuit(5, 30, seed=99, adjacent_only=True)
        ref = run_circuit(circ, 5)
        sv = HyperspaceQPU(5, bond_dimension=8, cutoff=0.0).run(circ).to_statevector()
        self.assertTrue(np.allclose(ref, sv * (ref[np.argmax(abs(ref))] / sv[np.argmax(abs(ref))]), atol=1e-9))

    def test_bell_state(self):
        qpu = HyperspaceQPU(2, 2)
        qpu.apply_gate(G.H, 0)
        qpu.apply_two_qubit_gate(G.CX, 0, 1)
        sv = qpu.to_statevector()
        self.assertTrue(np.allclose(sv, np.array([1, 0, 0, 1]) / np.sqrt(2)))
        self.assertAlmostEqual(qpu.expectation({0: G.Z, 1: G.Z}).real, 1.0, places=12)
        self.assertAlmostEqual(qpu.get_expectation_value(G.Z, 0), 0.0, places=12)
        # <I> must be 1 (regression: used to return 0.5 after H)
        self.assertAlmostEqual(qpu.get_expectation_value(np.eye(2), 0), 1.0, places=12)

    def test_identity_expectation_after_hadamard(self):
        qpu = HyperspaceQPU(4)
        qpu.apply_gate(G.H, 0)
        self.assertAlmostEqual(qpu.get_expectation_value(np.eye(2), 0), 1.0, places=12)
        self.assertAlmostEqual(qpu.get_expectation_value(G.X, 0), 1.0, places=12)

    def test_expectations_match_reference(self):
        n = 6
        circ = random_circuit(n, 50, seed=5)
        ref = run_circuit(circ, n).reshape((2,) * n)
        qpu = HyperspaceQPU(n, 8, cutoff=0.0).run(circ)
        for site in range(n):
            for P in (G.X, G.Y, G.Z):
                e = np.tensordot(P, ref, axes=(1, site))
                e = np.moveaxis(e, 0, site)
                exact = np.vdot(ref, e).real
                self.assertAlmostEqual(qpu.get_expectation_value(P, site), exact, places=9)
        # two-site correlator
        e = np.tensordot(G.Z, ref, axes=(1, 1)); e = np.moveaxis(e, 0, 1)
        e = np.tensordot(G.X, e, axes=(1, 4)); e = np.moveaxis(e, 0, 4)
        self.assertAlmostEqual(qpu.expectation({1: G.Z, 4: G.X}).real, np.vdot(ref, e).real, places=9)

    def test_norm_preserved(self):
        qpu = HyperspaceQPU(6, 4).run(random_circuit(6, 60, seed=3))
        self.assertAlmostEqual(qpu.norm(), 1.0, places=6)

    def test_ghz_64_qubits_chi2(self):
        qpu = HyperspaceQPU(64, bond_dimension=2)
        qpu.apply_gate(G.H, 0)
        for q in range(63):
            qpu.apply_two_qubit_gate(G.CX, q, q + 1)
        self.assertEqual(qpu.max_bond_reached, 2)
        self.assertAlmostEqual(qpu.expectation({0: G.Z, 63: G.Z}).real, 1.0, places=10)
        counts = qpu.sample(200, seed=0)
        self.assertEqual(set(counts), {"0" * 64, "1" * 64})
        self.assertTrue(60 < counts["0" * 64] < 140)

    def test_sampling_matches_probabilities(self):
        n = 5
        circ = random_circuit(n, 40, seed=21)
        ref = np.abs(run_circuit(circ, n)) ** 2
        qpu = HyperspaceQPU(n, 8, cutoff=0.0).run(circ)
        shots = 40000
        counts = qpu.sample(shots, seed=7)
        emp = np.zeros(2 ** n)
        for k, v in counts.items():
            emp[int(k, 2)] = v / shots
        self.assertLess(np.abs(emp - ref).max(), 0.012)

    def test_truncation_degrades_gracefully_and_is_tracked(self):
        n = 10
        circ = random_circuit(n, 160, seed=4, adjacent_only=True)
        ref = run_circuit(circ, n)
        fids, errs = [], []
        for chi in (2, 4, 8, 16, 32):
            q = HyperspaceQPU(n, chi).run(circ)
            fids.append(fid(ref, q.to_statevector()))
            errs.append(q.truncation_error)
            self.assertLessEqual(q.max_bond_reached, chi)
        self.assertTrue(all(b >= a - 1e-9 for a, b in zip(fids, fids[1:])), fids)
        self.assertGreater(fids[-1], 1 - 1e-9)       # chi=32 = 2^(n/2): exact
        self.assertLess(fids[0], 0.99)               # chi=2 must visibly lose information
        self.assertEqual(errs[-1] < 1e-12, True)

    def test_overlap_with_self_and_other(self):
        circ = random_circuit(5, 30, seed=8)
        a = HyperspaceQPU(5, 8, cutoff=0.0).run(circ)
        b = HyperspaceQPU(5, 8, cutoff=0.0).run(circ)
        self.assertAlmostEqual(abs(a.overlap(b)), 1.0, places=9)

    def test_rejects_bad_input(self):
        q = HyperspaceQPU(3)
        with self.assertRaises(IndexError):
            q.apply_gate(G.H, 3)
        with self.assertRaises(ValueError):
            q.apply_two_qubit_gate(G.CX, 1, 1)
        with self.assertRaises(ValueError):
            q.apply_op({"gate": "CCX", "qubits": [0, 1, 2]})

    def test_complex64(self):
        circ = random_circuit(6, 40, seed=2)
        ref = run_circuit(circ, 6)
        q = HyperspaceQPU(6, 8, cutoff=0.0, dtype=np.complex64).run(circ)
        self.assertGreater(fid(ref, q.to_statevector()), 1 - 1e-5)


if __name__ == "__main__":
    unittest.main()
