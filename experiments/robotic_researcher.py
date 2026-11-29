"""
Rule-based sweep over MPS configurations. Every metric is MEASURED
(fidelity vs exact statevector, wall-clock latency, bond dimension used).

Search space: bond dimension x precision x circuit kind. MERA and PEPS are not
implemented and are therefore not in the search space.

    python -m experiments.robotic_researcher
"""
import json
import logging
import time

import numpy as np

from experiments.benchmarks import bench_config
from experiments.paths import LOGS_DIR, RESULTS_DIR, ensure_dirs


class RoboticResearcher:
    def __init__(self, n_qubits=10, depth=8, seed=0):
        ensure_dirs()
        self.n_qubits, self.depth, self.seed = n_qubits, depth, seed
        self.bond_dimensions = [2, 4, 8, 16, 32]
        self.precisions = [np.complex64, np.complex128]
        self.kinds = ["brickwork", "haar"]
        logging.basicConfig(filename=LOGS_DIR / "robotic_researcher.log", level=logging.INFO,
                            format="%(asctime)s %(message)s", force=True)

    def run_experiment(self, exp_id, kind, bond, prec):
        try:
            r = bench_config(kind, self.n_qubits, self.depth, bond, prec, seed=self.seed)
            r.update(exp_id=exp_id, status="ok",
                     score=(r["fidelity"] ** 4) / max(r["latency_s"], 1e-9) if r["fidelity"] is not None else 0.0)
        except Exception as e:  # keep sweeping, but record the failure
            r = {"exp_id": exp_id, "kind": kind, "bond_dimension": bond, "status": f"error: {e!r}", "score": 0.0}
        (RESULTS_DIR / f"{exp_id}.json").write_text(json.dumps(r, indent=2))
        logging.info(json.dumps(r))
        return r

    def run_all(self):
        results = []
        for kind in self.kinds:
            for bond in self.bond_dimensions:
                for prec in self.precisions:
                    exp_id = f"{kind}-chi{bond}-{np.dtype(prec).name}"
                    r = self.run_experiment(exp_id, kind, bond, prec)
                    results.append(r)
                    if r["status"] == "ok":
                        print(f"{exp_id:34} fidelity={r['fidelity']:.5f} latency={r['latency_s'] * 1e3:8.2f} ms")
                    else:
                        print(f"{exp_id:34} {r['status']}")
        return results


if __name__ == "__main__":
    RoboticResearcher().run_all()
