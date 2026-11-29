import json

from experiments.paths import RESULTS_DIR

FIDELITY_FLOOR = 0.99


def analyze():
    rows = []
    for f in sorted(RESULTS_DIR.glob("*.json")):
        d = json.loads(f.read_text())
        if isinstance(d, dict) and d.get("status") == "ok":
            rows.append(d)
    if not rows:
        print(f"No results in {RESULTS_DIR}. Run: python -m experiments.robotic_researcher")
        return None
    print("--- Research analysis ---")
    print(f"Total experiments: {len(rows)}")
    for kind in sorted({r['kind'] for r in rows}):
        sub = [r for r in rows if r["kind"] == kind]
        ok = [r for r in sub if r["fidelity"] >= FIDELITY_FLOOR]
        if ok:
            b = min(ok, key=lambda r: r["latency_s"])
            print(f"[{kind}] cheapest config with fidelity >= {FIDELITY_FLOOR}: chi={b['bond_dimension']} "
                  f"{b['precision']} fidelity={b['fidelity']:.5f} latency={b['latency_s'] * 1e3:.2f} ms")
        else:
            b = max(sub, key=lambda r: r["fidelity"])
            print(f"[{kind}] NO config reached fidelity {FIDELITY_FLOOR}; best: chi={b['bond_dimension']} "
                  f"fidelity={b['fidelity']:.5f}")
    return rows


if __name__ == "__main__":
    analyze()
