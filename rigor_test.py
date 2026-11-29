"""
Rigor test: (1) exact-vs-MPS validation, (2) optional Qiskit Aer baseline,
(3) MPS worst-case scaling.        python rigor_test.py

Logs to experiments/logs/rigor_test.log (portable path; override with
HYPERSPACE_LOGS_DIR).
"""
import logging
import time

import numpy as np

from experiments.benchmarks import bench_config
from experiments.paths import LOGS_DIR, ensure_dirs

SHOTS = 10000
N_QUBITS = 14
ensure_dirs()
logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s",
                    handlers=[logging.FileHandler(LOGS_DIR / "rigor_test.log"), logging.StreamHandler()])
log = logging.getLogger("rigor")


def mps_section():
    log.info("== MPS kernel vs exact statevector ==")
    ok = True
    for kind, n, depth, chi in (("brickwork", 12, 8, 32), ("haar", 12, 12, 64), ("ghz", 14, 1, 2)):
        r = bench_config(kind, n, depth, chi)
        good = r["fidelity"] > 1 - 1e-8
        ok &= good
        log.info("%-9s n=%d chi=%-3d fidelity=%.10f max_bond=%d %s", kind, n, chi, r["fidelity"], r["max_bond"],
                 "PASS" if good else "FAIL")
    log.info("== Worst case (Haar brickwork): bond dimension needed grows ~2^(n/2) ==")
    for n in (8, 10, 12, 14):
        r = bench_config("haar", n, n, 2 ** (n // 2))
        log.info("n=%2d depth=%2d  max_bond=%3d  fidelity=%.8f  %.1f ms", n, n, r["max_bond"], r["fidelity"],
                 r["latency_s"] * 1e3)
    return ok


def aer_section():
    try:
        from qiskit import transpile
        from qiskit.circuit.library import QuantumVolume
        from qiskit_aer import AerSimulator
    except Exception as e:
        log.info("Qiskit/Aer not installed (%s): skipping optional statevector baseline.", type(e).__name__)
        return
    log.info("== Qiskit Aer statevector baseline (Quantum Volume %d, %d shots) ==", N_QUBITS, SHOTS)
    qc = QuantumVolume(N_QUBITS, seed=42).decompose(reps=3)
    qc.measure_all()
    sim = AerSimulator(method="statevector")
    t0 = time.perf_counter()
    tqc = transpile(qc, sim, optimization_level=3)
    t1 = time.perf_counter()
    counts = sim.run(tqc, shots=SHOTS).result().get_counts()
    t2 = time.perf_counter()
    p = np.array(list(counts.values())) / SHOTS
    ent = float(-(p * np.log2(p)).sum())
    log.info("transpile %.4fs | simulate %.4fs | depth %d | distinct outcomes %d | empirical entropy %.4f bits "
             "(= %.1f%% of %d bits)", t1 - t0, t2 - t1, tqc.depth(), len(counts), ent, 100 * ent / N_QUBITS, N_QUBITS)


if __name__ == "__main__":
    ok = mps_section()
    aer_section()
    log.info("RESULT: %s", "ALL PASS" if ok else "FAILURES")
    raise SystemExit(0 if ok else 1)
