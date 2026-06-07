import matplotlib.pyplot as plt
import numpy as np
import json

class HyperspaceAnalytics:
    """
    The Eye: Visualizes the trade-off between fidelity and speed.
    """
    def plot_fidelity_vs_latency(self, results_file: str):
        with open(results_file, 'r') as f:
            data = json.load(f)
        
        latencies = [r['latency'] for r in data]
        fidelities = [r['fidelity'] for r in data]
        
        plt.figure(figsize=(10, 6))
        plt.scatter(latencies, fidelities, c='purple', alpha=0.5)
        plt.title("Quantum Transpilation: Fidelity vs Latency")
        plt.xlabel("Latency (ms)")
        plt.ylabel("Fidelity (0.0 - 1.0)")
        plt.grid(True)
        plt.savefig('/home/adam/hyperspace/analytics/fidelity_latency_plot.png')
        plt.close()

    def save_results(self, results: list, filename: str):
        with open(filename, 'w') as f:
            json.dump(results, f)
