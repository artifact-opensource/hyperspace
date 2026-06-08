import json
import os
import glob

def analyze():
    files = glob.glob("/home/adam/hyperspace/experiments/results/*.json")
    results = []
    for f in files:
        with open(f, 'r') as j:
            results.append(json.load(j))
    
    if not results:
        print("No results found.")
        return

    # Sort by score (Fidelity / Latency)
    best = max(results, key=lambda x: x['score'])
    
    print(f"--- Research Analysis ---")
    print(f"Total Experiments: {len(results)}")
    print(f"Best Configuration: {best['exp_id']}")
    print(f"Architecture: {best['arch']}")
    print(f"Bond Dimension: {best['bond']}")
    print(f"Precision: {best['prec']}")
    print(f"Fidelity: {best['fidelity']:.4f}")
    print(f"Latency: {best['latency']:.6f}s")
    print(f"Score: {best['score']:.6f}")
    print(f"-------------------------")

if __name__ == "__main__":
    analyze()
