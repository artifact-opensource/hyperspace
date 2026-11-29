"""Plot measured experiment results (matplotlib).   python -m analytics.visualizer"""
import json

from experiments.paths import RESULTS_DIR


def main(out="hyperspace_results.png"):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    rows = []
    for f in sorted(RESULTS_DIR.glob("*.json")):
        d = json.loads(f.read_text())
        if isinstance(d, dict) and d.get("status") == "ok":
            rows.append(d)
    if not rows:
        print(f"No results in {RESULTS_DIR}; run python -m experiments.robotic_researcher first.")
        return
    fig, ax = plt.subplots(1, 2, figsize=(11, 4))
    for kind in sorted({r["kind"] for r in rows}):
        sub = sorted((r for r in rows if r["kind"] == kind and r["precision"] == "complex128"),
                     key=lambda r: r["bond_dimension"])
        ax[0].plot([r["bond_dimension"] for r in sub], [r["fidelity"] for r in sub], "o-", label=kind)
        ax[1].plot([r["bond_dimension"] for r in sub], [r["latency_s"] for r in sub], "o-", label=kind)
    ax[0].set(xlabel="bond dimension chi", ylabel="fidelity vs exact", xscale="log", title="Accuracy")
    ax[1].set(xlabel="bond dimension chi", ylabel="latency (seconds)", xscale="log", yscale="log", title="Cost")
    for a in ax:
        a.legend(); a.grid(alpha=.3)
    fig.tight_layout(); fig.savefig(out, dpi=140)
    print("saved", out)


if __name__ == "__main__":
    main()
