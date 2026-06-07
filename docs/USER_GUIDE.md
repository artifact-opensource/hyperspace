---
Title: Project Hyperspace User Guide
Date: 2026-06-08
Version: 1.0.0
Status: Operational / Guide
---

# User Guide

This guide outlines the procedures for interacting with the Hyperspace cognitive kernel to run simulations and conduct experiments.

## 1. Getting Started

To begin a simulation, ensure that your environment is configured and that you have a valid specification file in the `/resources` directory or a custom `.md` spec.

### 1.1 Basic Execution Flow
1. **Define the Network**: Create or edit a specification file.
2. **Initialize the Transpiler**: Use the `transpiler` to convert your spec into a graph.
3. **Run the Simulation**: Execute the simulation via the `experiments/runner`.

## 2. Running Simulations

### 2.1 Standard Simulation
To run a standard simulation, use the provided runner script:
```bash
python3 experiments/runner.py --spec resources/default_spec.md --output experiments/run_001/
```

### 2.2 Custom Experiments
For custom experiments, modify the configuration in the `/experiments` directory. You can adjust parameters such as:
- **Iteration Count**: Number of state transitions to simulate.
- **Tension/Resonance**: The weight of the tensor connections.
- **Dimensionality**: The rank of the tensors being processed.

## 3. Analyzing Results

Results are stored in the `/experiments` directory. Each run creates a unique folder containing:
- **`metrics.json`**: Quantitative data on convergence and stability.
- **`state_dump.bin`**: A binary representation of the final tensor state.
- **`log.txt`**: A chronological record of the simulation's execution.

## 4. Troubleshooting

- **Transpilation Error**: Ensure the specification follows the `HYPERSPACE_SPEC` format exactly.
- **Convergence Failure**: Check the resource constants; an imbalance in the fundamental weights can lead to divergence.
- **Memory Overflow**: Reduce the tensor dimensionality in the prototype settings.
