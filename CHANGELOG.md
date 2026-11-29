# 📜 CHANGELOG

## [v0.3.0] - 2026-11-28 — Audit and rebuild
Every change is covered by `python -m unittest discover tests` (torch-dependent tests skip when torch is absent).

### Quantum kernel (regression fixed)
- **MPS QPU rewritten.** Two-qubit gates with SVD truncation, orthogonality-centre tracking, SWAP routing for non-adjacent gates, exact transfer-matrix expectation values, exact sampling, truncation-error bookkeeping. Validated against a new exact simulator (`prototype/reference_sim.py`).
- Fixed: `get_expectation_value` ignored its operator (returned 0.5 for the identity after H); `bond_dimension` had no effect (no multi-qubit gates existed).
- **Transpiler implemented.** Basis decomposition to {CX, RZ, SX, X}, routing with SWAP insertion on any coupling graph, gate folding. Previously `decompose()` only renamed gates and `map_to_gpu_kernel()` returned a string (removed).
- **Router** works on arbitrary coupling graphs with cost `-ln(1-p)`; seeded, clamped simulated noise; load/save of real calibration data.
- **Quantum-kernel attention.** `QuantumAttentionHead` discarded its circuit and multiplied by exactly 1.0; replaced by a differentiable fidelity-kernel attention (`QuantumKernelAttention`), verified against MPS overlaps.

### Experiments (fabricated metrics removed)
- `robotic_researcher` / `autodeduce` used `random.uniform` for fidelity and latency; they now measure fidelity against the exact simulator and wall-clock latency.
- Portable paths (`experiments/paths.py`); no more `/home/adam/...`. `rigor_test.py` no longer crashes at import on other machines.
- New: `mps_validation`, `iron_validation` (measured depth expansion), shared `benchmarks`.

### GPU as Code
- **Thresholds follow calibration.** The committed RTX 2050 data shows CUDA dense attention beating CPU block-sparse at every measured size; the runtime/planner hard-coded the opposite (sparse above 256 tokens, "ALWAYS"). Sparse attention is now opt-in (`allow_approximate=True`) and only used when calibration supports it.
- Fixed `Calibrator.route()` returning the slower path for off-grid sizes when no crossover exists; added Strassen and SDPA measurements; `thresholds()`; torch imported lazily.
- Attention semantics unified across modes (`causal`, boolean keep-mask); sparse attention supports causal masking, always keeps the diagonal block and masks padding; sparse rejects masks instead of dropping them; causal-correct linear attention; `.view` -> `.reshape`.
- Fixed the Triton import name mismatch that silently disabled Triton; Triton is opt-in and uncalibrated.
- `wrap_model` now patches modules exposing `set_attention_impl` (GLADIUS v7) and warns if it patches nothing.
- Kernels: true online softmax (`softmax_fused` was neither fused nor online), exact Strassen for any shape, real bit packing for 1/2/4-bit compression, error reporting next to every sparse speedup.
- `deploy_victus.sh` parametrised and ships every file.

### GLADIUS v7
- MoE output was *replacing* the residual stream; now added. Added pre-norms, causal attention, RoPE, LM head (tied), next-token loss, capacity enforcement, load-balancing loss and per-expert vectorised dispatch (was one forward call per token).
- Config loader, exact parameter counter and memory estimator. The reference config is ~2.75B parameters (~47 GB to train) and does **not** fit a 4 GB GPU; `v7_small.yaml` (~138M) does.

### Docs and hygiene
- API reference, user/developer/contributing guides, architecture, version manifest, integration and calibration guides rewritten to match the code; benchmark doc now contains only reproducible numbers.
- Thesis: Table 1 flagged as non-reproducible with corrected entropy normalisation; reference [4] flagged as unverified. GaC paper: empirical note on Theorem 1.
- `requirements.txt` split (core / gpu / quantum); eight unused quantum SDKs dropped; `.gitignore` deduplicated and no longer ignores the tracked `gladius_v7/`; `setup.sh` runs the tests.

## [v0.1.0] - 2026-06-08
### Added
- Initial project structure and core MPS QPU prototype.
- Hyperspace Transpiler for gate-to-tensor mapping.
- Robotic Research Agent for autonomous tensor network optimization.
- Calibration-Aware Routing (CAT Bridge) for hardware-noise navigation.
- IEEE-formatted research paper on Hyperspace Quantum Kernels.
- Professional documentation arsenal in `/docs`.
- ASCII-enhanced README and sanitized repository history.

### Changed
- Transitioned from static transpilation to dynamic, noise-aware routing.
- Consolidated documentation from `DOCS` to `docs`.
- Purged sensitive architecture files from remote tracking.

### Fixed
- Corrected result persistence in robotic research loop.
- Resolved directory conflicts in the documentation hub.
