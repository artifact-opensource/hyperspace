from qiskit.providers.fake_provider import GenericBackendV2
from qiskit import transpile, QuantumCircuit
import numpy as np

def validate_iron_gap():
    print("📡 Initializing Target QPU Topology (14 Qubits)...")
    target_hardware = GenericBackendV2(num_qubits=14, seed=42)
    
    native_basis = target_hardware.operation_names
    print(f"📡 Target QPU Native Alphabet: {native_basis}")

    # Mathematical Dream: Toffoli Gate
    dream_circuit = QuantumCircuit(3)
    dream_circuit.ccx(0, 1, 2) 
    dream_circuit.measure_all()

    print("\n[*] Deploying Transpiler: Abstraction vs. Iron...")
    optimized_physical_circuit = transpile(
        dream_circuit, 
        backend=target_hardware, 
        optimization_level=3
    )

    print(f" |-> High-Level Circuit Depth: {dream_circuit.depth()} gate (Toffoli)")
    print(f" |-> Physical Hardware Depth : {optimized_physical_circuit.depth()} native gates")
    
    return optimized_physical_circuit.depth()

if __name__ == "__main__":
    validate_iron_gap()
