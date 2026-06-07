# Quantum Transformers & Attention (2025-2026)

## The Convergence of Attention and Quantum Circuits
Recent research (2025-2026) indicates a shift toward using Transformer architectures not just as classical controllers, but as a blueprint for quantum circuit design and error correction.

## Key Finding: SAQ-Decoder (Stabilizer-Aware Quantum Decoder)
- **Architecture:** A dual-stream Transformer that processes quantum syndromes and logical information.
- **Quantum Attention Mapping:**
    - **Asymmetric Attention:** Used to process the spatial and temporal correlations of noise syndromes in toric codes.
    - **Differentiable Logical Loss:** Instead of simple cross-entropy, the model optimizes for the **Logical Error Rate (LER)**, mapping the transformer's output directly to the success of the quantum state preservation.
- **Performance:** Achieves near-Maximum Likelihood (ML) accuracy with linear computational scalability.

## Quantum Attention Mechanisms (Theoretical)
- **Quantum-Classical Hybrid Attention:** Using a quantum circuit to compute the attention matrix $QK^T$ in a Hilbert space, potentially allowing for the representation of correlations that are classically intractable.
- **Circuit Translation:** Mapping the "Query", "Key", and "Value" operations to unitary transformations $U_Q, U_K, U_V$ and the softmax to a measurement-based collapse or a specific quantum state preparation.

## Implications for GLADIUS/WYRM
The ability to use Transformer-based learning for QEC suggests that the "reasoning" capabilities of a model like WYRM could be applied to the real-time steering of a QPU, treating the quantum noise as a "language" to be decoded and corrected.
