---
Title: Project Hyperspace API Reference
Date: 2026-06-08
Version: 1.0.0
Status: Technical / Reference
---

# API Reference

This document provides a detailed mapping of the functions and classes within the Hyperspace kernel.

## 1. Transpiler Module (`/transpiler`)

### `transpiler.core.HyperspaceTranspiler`
The primary class responsible for converting specifications into executable graphs.

- **`__init__(self, spec_path: str)`**: Initializes the transpiler with a path to the system specification.
- **`transpile(self) -> Graph`**: The main execution method. Parses the specification and returns a computational graph.
- **`resolve_topology(self, node: Node) -> List[Edge]`**: Internal method to determine the connectivity of a specific tensor node.

## 2. Prototype Module (`/prototype`)

The prototype contains the implementation of the tensor networks.

### `prototype.kernel.TensorNetwork`
The base class for all high-dimensional networks.

- **`__init__(self, dimensions: Tuple[int, ...])`**: Sets the dimensionality of the network.
- **`apply_operator(self, operator: Operator)`**: Applies a mathematical operator to the current state of the network.
- **`get_state(self) -> Tensor`**: Returns the current state of the network as a tensor.

## 3. Experimental Framework (`/experiments`)

The experiments module provides utilities for running and logging simulations.

### `experiments.runner.SimulationRunner`
Handles the lifecycle of a Hyperspace simulation.

- **`run(self, config: Config)`**: Executes a simulation based on the provided configuration.
- **`log_metrics(self, metrics: Dict)`**: Records performance and convergence data to the experiment logs.

## 4. Resource Management (`/resources`)

The resources module manages the loading of external topologies and constants.

### `resources.loader.ResourceLoader`
- **`load_topology(self, name: str) -> Topology`**: Fetches a pre-defined topology from the resource library.
- **`load_constants(self) -> Constants`**: Loads the global mathematical constants required for precise computation.
