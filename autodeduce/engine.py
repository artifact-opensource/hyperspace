"""
AutoDeductive engine: seeded random search over MPS kernel settings using
MEASURED fidelity and latency (no simulated scores).

    from autodeduce.engine import AutoDeductiveEngine
    best = AutoDeductiveEngine(seed=0).search(n_trials=20)
"""
from typing import Dict, Optional

import numpy as np

from experiments.benchmarks import bench_config


class AutoDeductiveEngine:
    def __init__(self, n_qubits: int = 10, depth: int = 8, kind: str = "brickwork",
                 fidelity_floor: float = 0.99, seed: int = 0):
        self.n_qubits, self.depth, self.kind = n_qubits, depth, kind
        self.fidelity_floor = fidelity_floor
        self.rng = np.random.default_rng(seed)
        self.seed = seed
        self.param_space = {
            "bond_dimension": [2, 4, 8, 16, 32],
            "precision": [np.complex64, np.complex128],
            "cutoff": [1e-6, 1e-9, 1e-12],
        }
        self.best_config: Optional[Dict] = None
        self.best_result: Optional[Dict] = None
        self.history = []

    def evaluate_config(self, config: Dict) -> Dict:
        r = bench_config(self.kind, self.n_qubits, self.depth, config["bond_dimension"],
                         config["precision"], config["cutoff"], seed=self.seed)
        # objective: fastest configuration that still meets the fidelity floor
        r["feasible"] = r["fidelity"] is not None and r["fidelity"] >= self.fidelity_floor
        return r

    def sample_config(self) -> Dict:
        return {k: v[int(self.rng.integers(len(v)))] for k, v in self.param_space.items()}

    def search(self, n_trials: int = 20) -> Optional[Dict]:
        for _ in range(n_trials):
            cfg = self.sample_config()
            res = self.evaluate_config(cfg)
            self.history.append((cfg, res))
            if res["feasible"] and (self.best_result is None or res["latency_s"] < self.best_result["latency_s"]):
                self.best_config, self.best_result = cfg, res
        return self.best_config


if __name__ == "__main__":
    eng = AutoDeductiveEngine()
    cfg = eng.search(15)
    print("best feasible config:", cfg)
    if eng.best_result:
        print(f"fidelity={eng.best_result['fidelity']:.5f} latency={eng.best_result['latency_s'] * 1e3:.2f} ms")
