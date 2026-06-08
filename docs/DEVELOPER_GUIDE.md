# 📚 HYPERSPACE DEVELOPER GUIDE
## Building the Hyperspace Quantum Kernel

Welcome to the Hyperspace development environment. This guide is designed to take you from a classical programmer to a quantum-structural engineer.

---

## 1. THE BIG IDEA: WHAT IS HYPERSPACE?
Most quantum simulators try to store the entire "state" of the universe. If you have 30 qubits, you need $2^{30}$ numbers. That's billions of values—too many for a consumer GPU.

**Hyperspace does it differently.** We use **Matrix Product States (MPS)**. Instead of one giant block of memory, we break the state into a chain of small tensors. 
- **Classical:** One giant map.
- **Hyperspace:** A chain of connected directions.

This allows us to simulate hundreds of qubits on a standard RTX GPU.

---

## 2. THE ARCHITECTURE (THE "HOW")

### 🛠️ The Transpiler
The Transpiler is the translator. It takes a high-level quantum circuit (like "Apply Hadamard to Qubit 0") and turns it into a **Tensor Contraction**. 
- **High-Level:** `H(0)`
- **Low-Level:** `Tensors[0] = TensorDot(H_Matrix, Tensors[0])`

### ⚙️ The Auto-Deductive Engine
Not all tensor contractions are equal. Some are fast; some are slow. The Auto-Deductive engine is a "searcher" that tries thousands of different configurations (Tiling, Precision, Order) to find the one that runs the fastest without losing accuracy.

### 🚀 The Mini-QPU
The Mini-QPU is the actual engine. It lives on the GPU and executes the contractions. It uses **CuPy** (a GPU-accelerated version of NumPy) to perform the heavy math.

---

## 3. GETTING STARTED

### Installation
1. Run the setup script: `./setup.sh`
2. Ensure your GPU drivers are active: `nvidia-smi`

### Running the Pipeline
To test the current prototype:
```bash
export PYTHONPATH=$PYTHONPATH:$(pwd)
python3 prototype/pipeline_v1.py
```

---

## 4. KEY CONCEPTS FOR DEVELOPERS

### Bond Dimension ($\chi$)
The "Bond Dimension" is the most important number in Hyperspace. It controls the amount of entanglement the system can track.
- **Low $\chi$:** Very fast, but "forgets" complex entanglement.
- **High $\chi$:** Slower, but extremely accurate.

### Statevector vs. MPS
- **Statevector:** Exact, but exponential memory growth.
- **MPS:** Approximate, but polynomial memory growth.

---

## 5. TROUBLESHOOTING
- **ModuleNotFoundError:** Ensure you have exported the `PYTHONPATH`.
- **Out of Memory (OOM):** Reduce the `bond_dimension` in `mini_qpu.py`.
- **Cuda Error:** Check if another process is hogging the GPU.
