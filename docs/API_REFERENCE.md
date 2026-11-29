---
Title: Hyperspace API Reference
Version: 2.0.0 (matches code v0.3.0)
---

# API Reference

Circuits are lists of dicts: `{"gate": "RZ", "qubits": [2], "params": 0.5}` (`params` optional,
scalar or sequence). Conventions: qubit 0 is the most significant bit; a two-qubit matrix acts on
`(first, second)` with index `2*first + second` (CX = control first).

## `prototype.mini_qpu.HyperspaceQPU`
```python
HyperspaceQPU(n_qubits, bond_dimension=16, cutoff=1e-12, dtype=np.complex128, device="auto", verbose=False)
```
| Method | Description |
|---|---|
| `apply_gate(matrix2x2, q)` | Exact single-qubit gate |
| `apply_two_qubit_gate(matrix4x4, q1, q2)` | Any pair; SVD-truncated; non-adjacent via SWAPs |
| `apply_op(op)` / `run(circuit)` | 1-/2-qubit named gates (decompose CCX first) |
| `expectation({site: matrix, ...})` | `<psi|prod O|psi>` exactly (normalised) |
| `get_expectation_value(matrix, q)` | Single-site expectation (real part) |
| `overlap(other_qpu)` | `<other|self>` |
| `sample(shots, seed)` / `sample_bits(...)` | Exact sampling; keys are bitstrings, qubit 0 leftmost |
| `to_statevector(max_qubits=22)` | Dense vector (small n only) |
| `norm()`, `bond_dimensions()`, `memory_bytes()` | Diagnostics |
| attributes | `truncation_error`, `fidelity_estimate`, `max_bond_reached`, `two_qubit_gate_count` |

## `prototype.gates`
`H, X, Y, Z, S, SDG, T, TDG, SX, SXDG, CX, CZ, SWAP`, `RX/RY/RZ/PHASE/U3(...)`,
`gate_matrix(name, params)`, `op_params(op)`.

## `prototype.reference_sim`
`run_circuit(circuit, n)`, `circuit_unitary(circuit, n)`, `apply_matrix(psi, U, qubits)`,
`equal_up_to_global_phase(a, b)`.

## `prototype.calibration_router`
* `CalibrationMap(num_qubits, coupling=None, seed=0, ...)`: per-qubit/edge error rates
  (**simulated** unless loaded with `from_dict`/`load`), `update_calibration()`, `save/load`.
* `linear_coupling(n)`, `ring_coupling(n)`, `grid_coupling(r, c)`.
* `CalibrationAwareRouter(cal).find_cleanest_path(a, b) -> (path | None, cost)`; `exp(-cost)` is
  the success probability of a CX chain along the path.

## `transpiler.core`
```python
t = HyperspaceTranspiler(cal_map=None, optimization_level=2)
res = t.transpile(circuit, n_qubits=None, coupling=None, initial_layout=None)
res.circuit, res.final_layout, res.n_swaps, res.depth_before, res.depth_after,
res.depth_expansion, res.counts_after, res.estimated_success_probability
decompose(circuit)           # pass 1 only
optimize(circuit)            # pass 3 only (basis-gate input)
circuit_depth(circuit), gate_counts(circuit)
```
Global phase is ignored. Unsupported gates raise `ValueError`.

## `prototype.quantum_features` / `prototype.sovereign_transformer`
`fidelity_kernel_closed_form(A, B)`, `mps_fidelity_kernel(A, B, entangle=False)`,
`QuantumKernelAttention(d_model, n_heads, n_qubits, causal=True, temperature=1.0)`,
`HyperspaceTransformerBlock(...)` (torch).

## `prototype.gladius_v7`
`config.load_config(path)`, `config.count_parameters(cfg)`,
`config.estimate_training_memory_gb(cfg, batch, seq)`; `model.gladius_v7.GLADIUSv7(cfg)`
(`forward(input_ids, labels=None)` returns `logits, hidden, aux_loss[, lm_loss, loss]`).

## `experiments`
`benchmarks.bench_config(kind, n, depth, chi, dtype, cutoff, seed)`, `mps_validation`,
`iron_validation`, `robotic_researcher.RoboticResearcher`, `analyze_results`;
`autodeduce.engine.AutoDeductiveEngine(...).search(n_trials)`.

## `resources/gac`
See `resources/gac/README.md`: `GaCRuntime(calibration=..., allow_approximate=False)`,
`Calibrator.calibrate()/thresholds()/route()`, `ACAPlanner(calibration).plan(op, n)`.
