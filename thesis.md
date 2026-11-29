# THESIS
---

## Ghost in the Machine
> Topological Routing and Structural Decomposition in NISQ-Era Quantum Transpilation

**Ali Shakil** <br>
*Artifact Virtual*<br>
*Hyperspace Lab*<br>
*Quantum Compute Division* <br>
*Document Ref: SPEC-1.1.0-HYPERSPACE* 

---

### Abstract
In Noisy Intermediate-Scale Quantum (NISQ) computing, the execution of high-level quantum algorithms is bounded by the physical constraints of underlying hardware architectures. This paper explores the critical role of quantum transpilation as the deterministic interface bridging mathematical abstraction and physical execution. We formalize the primary optimization challenges faced during this translation layer: hardware-native basis gate decomposition, constrained topological qubit routing via SWAP-gate insertion, and gate-depth reduction designed to preempt environmental decoherence. By characterizing the transpilation pipeline as a high-stakes geometric and algebraic optimization problem, we demonstrate how hardware-aware compiler passes preserve statevector fidelity in structural computation. Ultimately, we argue that the development of dynamic, real-time calibration-aware transpilers is essential for achieving practical quantum utility before the advent of fault-tolerant quantum computing (FTQC).

***Index Terms***— Quantum Transpilation, NISQ Computing, Basis Gates, Topological Routing, Gate Depth Optimization, Structural Computation, Hilbert Space.

---

## I. Introduction
The historical trajectory of classical computing is defined by the progressive decoupling of algorithmic intent from physical hardware architecture. High-level programming paradigms abstract away the microscopic layout of silicon, relying on deterministic compilers to translate logical instructions into native binary operation sets executed by a central processing unit (CPU). In classical microarchitectures, the physical pathing of data introduces trivial latencies that rarely threaten logical integrity.

In the contemporary Noisy Intermediate-Scale Quantum (NISQ) era, this decoupling does not exist. Quantum algorithm design operates within a mathematical abstraction of arbitrary unitary transformations ($U(n)$) applied across an idealized, fully connected register of virtual qubits.

Conversely, the physical execution substrate—the "iron"—consists of fragile superconducting loops, trapped ions, or neutral atoms operating under severe environmental constraints. Every physical quantum processing unit (QPU) is bounded by a restricted native gate alphabet, strict spatial connectivity matrices, and a finite coherence window ($T_1$ and $T_2$ times) beyond which quantum information irreversibly degrades into classical noise.

Quantum transpilation is the critical process of transforming a hardware-agnostic quantum circuit into a hardware-compliant physical execution graph. This paper formalizes the structural, geometric, and algebraic mechanics of this translation layer, analyzing how optimization passes maximize the survival probability of quantum states within the high-dimensional medium of Hilbert space.

---

## II. The Architecture of the Chasm: Abstraction vs. Iron

### A. Basis Gate Sets and Unitary Decomposition
A generalized $n$-qubit quantum algorithm utilizes arbitrary unitary matrices that assume perfect continuous rotation capabilities. However, a physical QPU can only actuate a discrete, calibrated set of hardware-native operations, known as the basis gate set ($\mathcal{B}$). For example, a typical superconducting processor layout may restrict its native operations to:

$$\mathcal{B} = \{ CX, ID, RZ, SX, X \}$$

Where $CX$ represents the controlled-NOT gate, $ID$ is the identity operation, $RZ(\theta)$ represents arbitrary virtual $Z$-axis rotations, $SX$ is the square-root of $X$, and $X$ is a $\pi$-pulse rotation. Any arbitrary unitary operation not matching these parameters must be mathematically decomposed into a product of elements belonging to $\mathcal{B}$.

This decomposition introduces an immediate expansion in gate count. A single three-qubit Toffoli gate ($CCX$), a staple of classical logic synthesis within quantum circuits, requires a minimum decomposition into six physical $CX$ gates and multiple single-qubit rotations to execute on standard superconducting hardware.

### B. Topological Interconnectivity Constraints
In an ideal quantum register, any qubit pair can undergo multi-qubit entangling operations. Real QPUs, however, restrict multi-qubit interactions to adjacent vertices defined by a directed or undirected Coupling Graph $G = (V, E)$, where vertices $V$ represent physical qubits and edges $E$ represent allowed two-qubit operations. If an algorithm requires an entangling gate between two non-adjacent logical qubits, the transpiler must dynamically modify the circuit topology to position the logical data on adjacent physical nodes.

### C. Coherence Time Constraints and the Noise Floor
The fundamental limit of NISQ hardware is governed by decoherence times: energy relaxation ($T_1$) and dephasing ($T_2$). The execution duration of any gate sequence must satisfy the core requirement that total computation duration remains orders of magnitude lower than the minimum coherence window. Because multi-qubit gates (such as $CX$) require significantly longer actuation times and exhibit error rates orders of magnitude higher than single-qubit gates, minimizing their occurrence is the primary directive of the transpilation architecture.

---

## III. The Optimization Maneuvers
To bridge the gap between logical abstraction and physical execution, a modern quantum compiler executes three sequential operations. This architecture ensures structural integrity while actively compressing runtime depth:

1. **Decomposition:** Shattering complex, theoretical operations into the hardware's native primitives, mathematically deriving the absolute shortest sequence to mimic the intent.
2. **Routing and Swapping:** Solving a geometric routing puzzle. To bring distant qubits together across the coupling graph, the compiler inserts SWAP gates. Because SWAPs are highly error-prone, routing paths must minimize global overhead.
3. **Gate Folding and Synthesis:** Sweeping the instruction list to purge redundancies, commute single-qubit rotations, and fold adjacent parameters into unified matrices to actively outrun decoherence.


```
┌──────────────────────────────┐
│    Logical Quantum Circuit   │
└──────────────┬───────────────┘
│
▼
┌──────────────────────────────┐
│ 1. Basis Gate Decomposition  │
└──────────────┬───────────────┘
│
▼
┌──────────────────────────────┐
│    2. Topological Routing    │
│      & SWAP Insertion        │
└──────────────┬───────────────┘
│
▼
┌──────────────────────────────┐
│  3. Gate Folding & Synthesis │
└──────────────┬───────────────┘
│
▼
┌──────────────────────────────┐
│  Physical Hardware Execution │
└──────────────────────────────┘
```
*Figure 1: Transpilation Compilation Pipeline Flow*

---

## IV. Experimental Methodology and Analytical Results
To validate the rigorous computational impact of the transpilation pipeline, a structural computation simulation was executed inside the Project Hyperspace environment. A highly entangled 14-qubit structural chaos circuit was designed to stress-test spatial routing mechanisms and measure compiler overhead versus execution efficiency.

### A. Substrate Configuration
* **System Dimension:** 14 Qubits ($2^{14} = 16,384$ simultaneous orthogonal states).
* **Topology Setup:** Linear nearest-neighbor coupling map with spatial constraints.
* **Native Basis Set:** $CX, ID, RZ, SX, X$.
* **Optimization Profile:** Level 3 (Maximum heuristic depth reduction and dynamic routing look-ahead).

### B. Analytical Telemetry
The circuit was executed through a simulated statevector back-end with a sample size of 8,192 shots. The system captured the exact transpilation overhead alongside structural metrics, summarized in Table 1 below.

| Substrate Benchmark Metric | Observed Operational Value |
| :--- | :--- |
| Transpilation Processing Overhead | 0.0521 seconds |
| Pure Simulation Computation Runtime | 0.0435 seconds |
| Raw Initial Circuit Depth | 10 logical gates |
| Post-Transpilation Physical Depth | 127 native gates |
| Observed Substrate Shannon Entropy | 11.0827 bits (98.11% Uniformity Profile) |

*Table 1: Project Hyperspace Transpilation Performance Telemetry*

> **Reproducibility note (added v0.3.0).** Table 1 records a single earlier run. The circuit that produced it is not in this repository, so the table cannot be regenerated, and three entries need correcting: (i) "10 logical gates" and "127 native gates" are depths, not gate counts; (ii) 11.0827 bits is 79.2% of the 14-bit maximum (85.3% of the 13-bit maximum observable with 8,192 shots), not 98.11%; and (iii) ideal uniform sampling of 2^14 outcomes with 8,192 shots has an expected empirical entropy of about 12.55 bits (simulated), so 11.08 bits indicates a distribution noticeably *less* uniform than the text claims. The repository's own, regenerable study of the same effect is `python -m experiments.iron_validation`: for 10 random H/CX gates on a 14-qubit linear device (200 seeds) the transpiler produces a mean physical depth of 47.1 (range 5 to 116), a mean expansion of 13.8x, with about 20 SWAPs per circuit. Expansions of the order reported here (127) are plausible for unlucky circuits, but are a **cost** of limited connectivity, not evidence of anything about the circuit's information content.



```
HILBERT SPACE PROBABILITY DISTRIBUTION (14 QUBITS)
Shot Counts
▲
│  * │    *
│      *
│        *
│          * * * * * * * * * * * * * * * * * * * * * * * * * * * *
└─────────────────────────────────────────────────────────────────► Eigenstates
0                                                            16,384
```
*Figure 2: Hilbert Space Symmetries and Statevector Distribution (schematic illustration, not plotted data)*

### C. Discussion of Results
The telemetry reveals a stark reality: translating a mathematically concise 10-depth logical abstraction into a physical hardware graph caused an expansion to 127 native physical gates. This 1,170% increase in circuit depth highlights the heavy demands of the routing layer, which inserts SWAP sequences to fulfill structural entanglement conditions across the restricted coupling map.

The reported entropy (11.08 bits; see the reproducibility note above for why the 98.11% figure does not follow) indicates a broad but not uniform distribution across the Hilbert space. In physical hardware applications, managing a 127-gate depth requirement on a restricted coupling map demands exceptional gate fidelity. Without active gate folding and precise path optimization, the structural information would completely dissolve into decoherence noise before readout.

---

## V. Future Horizons: Calibration-Aware and Co-Designed Pipelines
As quantum architectures scale toward hundreds of physical qubits, static compilation methods become increasingly unviable. The next paradigm shift in quantum systems engineering centers on dynamic calibration-aware compilation. Rather than assuming a static topology, the transpiler interfaces directly with automated daily hardware calibration routines.

If a specific physical edge exhibits an elevated cross-talk metric or an operational error spike, the routing compiler dynamically reroutes instructions around the degraded region. Ultimately, this moves quantum compilation closer to hardware co-design. Algorithmic structures will actively dictate physical qubit layouts, and hardware geometries will dynamically reshape software expressions.

---

## VI. Conclusion
Quantum transpilation is the definitive link between mathematical ideals and physical reality in quantum information processing. By translating high-dimensional abstractions into discrete basis gates, resolving spatial connectivity constraints through optimized routing, and minimizing gate depth to outrun decoherence, the transpiler acts as the foundational steward of statevector fidelity.

The telemetry generated within Project Hyperspace demonstrates that the conversion of logical operations into physical execution paths is a highly intensive optimization challenge. Developing smarter, hardware-aware transpilation pipelines remains one of the most critical objectives for unlocking true computational utility on near-term NISQ hardware.

---

## References
* \[1\] R. LaRose, "Overview and Comparison of Gate Level Quantum Software Platforms," *Quantum*, vol. 3, p. 130, Mar. 2019.
* \[2\] G. Aleksandrowicz et al., "Qiskit: An Open-source Framework for Quantum Computing," 2019. doi: 10.5281/zenodo.2562110.
* \[3\] G. Li, Y. Ding, and Y. Xie, "Tackling the Qubit Mapping Problem for NISQ-Era Quantum Devices," *Proceedings of the Twenty-Fourth International Conference on Architectural Support for Programming Languages and Operating Systems*, 2019, pp. 1001–1014.
* \[4\] B. Schmitt, "Optimal Layout and Routing for Superconducting Quantum Processors," *IEEE Transactions on Computer-Aided Design of Integrated Circuits and Systems*, vol. 41, no. 8, pp. 2451–2464, Aug. 2022. **[Unverified: a literature search did not locate this paper; confirm the authors, title and venue or remove before publication.]**
* \[5\] V. Gheorghiu, "Quantum++: A modern C++ quantum computing library," *PLOS ONE*, vol. 13, no. 12, p. e0208073, Dec. 2018.

---

## Notes on Revision (v0.3.0)
* The three passes of Section III are implemented in `transpiler/core.py` and verified by unitary-equivalence tests (`tests/test_transpiler.py`), including the claim that a Toffoli needs six CX gates on all-to-all hardware.
* Section V's "reroute around the degraded region" requires a coupling graph with alternative paths. On the linear chain used in Section IV there is exactly one path between two qubits, so noise cannot change the route; `tests/test_transpiler.py` demonstrates rerouting on a ring.
* The noise values used by `CalibrationMap` are simulated unless real device data is loaded.
