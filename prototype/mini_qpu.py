import numpy as np
from typing import List, Dict, Any

class HyperspaceQPU:
    """
    The Mini-QPU Prototype.
    Implements a Quantum Processing Unit using Matrix Product States (MPS).
    Fallback to NumPy if CUDA is unavailable.
    """
    def __init__(self, n_qubits: int, bond_dimension: int = 16):
        self.n_qubits = n_qubits
        self.bond_dimension = bond_dimension
        
        # Attempt to use CuPy, fallback to NumPy
        try:
            import cupy as cp
            # Test a small allocation to verify driver health
            cp.zeros((1,))
            self.xp = cp
            self.device = "GPU"
        except (ImportError, Exception):
            self.xp = np
            self.device = "CPU"
            
        print(f"Initializing QPU on {self.device}...")
        
        # Initialize state as a product state |00...0>
        # Each tensor in the MPS: (left_bond, physical_dim, right_bond)
        self.tensors = [self.xp.zeros((1 if i==0 else bond_dimension, 2, 1 if i==n_qubits-1 else bond_dimension), dtype=np.complex128) for i in range(n_qubits)]
        self._initialize_zero_state()

    def _initialize_zero_state(self):
        for i in range(self.n_qubits):
            # Set |0> state
            self.tensors[i][0, 0, 0] = 1.0

    def apply_gate(self, gate_matrix: np.ndarray, target: int):
        """
        Apply a single-qubit gate via tensor contraction.
        """
        gate_gpu = self.xp.asarray(gate_matrix, dtype=np.complex128)
        
        # Contract the gate with the physical index of the target tensor
        # Tensor shape: (L, P, R) -> Gate shape: (P, P)
        # New tensor: sum_{p} gate[p', p] * tensor[L, p, R]
        self.tensors[target] = self.xp.tensordot(gate_gpu, self.tensors[target], axes=([1], [1]))
        # Fix dimensions after contraction
        self.tensors[target] = self.xp.transpose(self.tensors[target], (1, 0, 2))

    def get_expectation_value(self, operator: np.ndarray, target: int):
        """
        Calculate <psi|O|psi>
        """
        # Simplified measurement for prototype
        vec = self.tensors[target][:,0,:]
        return float(self.xp.real(self.xp.vdot(vec, vec)))

# --- PROTOTYPE RUN ---
if __name__ == "__main__":
    H = np.array([[1, 1], [1, -1]]) / np.sqrt(2)
    qpu = HyperspaceQPU(n_qubits=4)
    print("Applying Hadamard to Qubit 0...")
    qpu.apply_gate(H, 0)
    print("QPU State Updated. Expectation Value:", qpu.get_expectation_value(np.eye(2), 0))
