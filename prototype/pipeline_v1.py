import numpy as np
from typing import List, Dict
from prototype.mini_qpu import HyperspaceQPU

class PrototypePipeline:
    """
    The First Pipeline: Circuit -> Transpiler -> Mini-QPU -> Result
    """
    def __init__(self, n_qubits: int):
        self.qpu = HyperspaceQPU(n_qubits=n_qubits)
        self.gate_map = {
            'H': np.array([[1, 1], [1, -1]]) / np.sqrt(2),
            'X': np.array([[0, 1], [1, 0]]),
            'Z': np.array([[1, 0], [0, -1]]),
        }

    def execute(self, circuit: List[Dict]):
        print(f"Executing circuit on {self.qpu.n_qubits}-qubit Mini-QPU...")
        for op in circuit:
            gate_name = op['gate']
            target = op['qubits'][0]
            
            if gate_name in self.gate_map:
                print(f"Applying {gate_name} to qubit {target}")
                self.qpu.apply_gate(self.gate_map[gate_name], target)
            else:
                print(f"Gate {gate_name} not yet implemented in prototype.")
        
        return "Execution Complete"

if __name__ == "__main__":
    pipeline = PrototypePipeline(n_qubits=4)
    test_circuit = [
        {'gate': 'H', 'qubits': [0]},
        {'gate': 'X', 'qubits': [1]},
        {'gate': 'H', 'qubits': [2]},
    ]
    pipeline.execute(test_circuit)
