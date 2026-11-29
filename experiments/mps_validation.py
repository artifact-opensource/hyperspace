"""
Fidelity vs bond dimension: validates the MPS kernel against the exact simulator
and shows where it stops being cheap.   python -m experiments.mps_validation
"""
import json
import sys

from experiments.benchmarks import bench_config
from experiments.paths import RESULTS_DIR, ensure_dirs


def main(argv=None):
    ensure_dirs()
    rows = []
    print(f"{'kind':10} {'n':>3} {'depth':>5} {'chi':>4} {'fidelity':>10} {'est':>10} {'max_bond':>8} {'ms':>9}")
    for kind, n, depth in (("brickwork", 12, 8), ("haar", 12, 12), ("ghz", 14, 1)):
        for chi in (2, 4, 8, 16, 32, 64):
            r = bench_config(kind, n, depth, chi)
            rows.append(r)
            print(f"{kind:10} {n:>3} {depth:>5} {chi:>4} {r['fidelity']:>10.6f} {r['fidelity_estimate']:>10.6f} "
                  f"{r['max_bond']:>8} {r['latency_s'] * 1e3:>9.2f}")
    out = RESULTS_DIR / "mps_validation.json"
    out.write_text(json.dumps(rows, indent=2))
    print("saved", out)
    return rows


if __name__ == "__main__":
    main(sys.argv[1:])
