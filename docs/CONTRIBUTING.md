---
Title: Project Hyperspace Contributing Standards
Version: 2.0.0
---

# Contributing Standards

1. **Evidence over assertion.** Every performance or accuracy claim must come with the command
   that regenerates it. Numbers that are not reproducible from the repo do not go in the docs.
2. **Validate against ground truth.** Kernel/transpiler changes need a test against
   `prototype/reference_sim.py` (unitary or statevector equivalence).
3. **No fabricated metrics.** Placeholders must be labelled as such and must not feed into scores,
   reports or rankings.
4. **Approximations are labelled.** If an algorithm trades accuracy for speed, report both,
   keep it opt-in, and test the error.

## Adding a tensor-network method
Provide: the maths (tensor shapes, update rule, truncation rule), an implementation, tests
against exact results for small systems, and a benchmark in `experiments/` that reports fidelity
and cost together. A convergence proof is welcome but a passing validation test is required.

## Workflow
1. Prototype in `experiments/`.
2. Implement in `prototype/` or `transpiler/` with tests in `tests/`.
3. Run `python -m unittest discover tests` and `python rigor_test.py`.
4. Update `docs/API_REFERENCE.md`, `docs/USER_GUIDE.md`, `docs/ARCHITECTURE.md` and `CHANGELOG.md`.
