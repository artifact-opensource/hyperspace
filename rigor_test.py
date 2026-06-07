import time
import numpy as np
from qiskit import transpile
from qiskit.circuit.library import QuantumVolume
from qiskit_aer import AerSimulator
import logging
import sys

# =====================================================================
# 1. SYSTEM CONFIGURATION & SAFETY GUARDS
# =====================================================================
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s [%(levelname)s] %(message)s',
    handlers=[
        logging.FileHandler("/home/adam/hyperspace/rigor_test.log"),
        logging.StreamHandler(sys.stdout)
    ]
)
logger = logging.getLogger("RigorTest")

QU_BITS = 14 
SHOTS = 10000

logger.info(f"🚀 Initializing Rigor Test with {QU_BITS} Qubits...")

try:
    # 1. Create the High-Level Circuit
    circuit = QuantumVolume(num_qubits=QU_BITS, depth=QU_BITS, seed=42)
    circuit.measure_all()

    # 2. Initialize Simulator
    simulator = AerSimulator(method="statevector")

    # 3. THE CRITICAL STEP: Transpilation
    # We map the high-level QuantumVolume instructions to the simulator's basis gates
    logger.info("Transpiling circuit to basis gates...")
    transpiled_circuit = transpile(circuit, simulator)

    # =====================================================================
    # 2. THE RIGOR BENCHMARK (ANALYTICS)
    # =====================================================================
    logger.info("Starting simulation execution...")
    start_time = time.time()

    # Run the transpiled circuit
    job = simulator.run(transpiled_circuit, shots=SHOTS)
    result = job.result()
    counts = result.get_counts()

    end_time = time.time()
    elapsed_time = end_time - start_time

    logger.info("✅ Simulation Complete.")
    logger.info(f"⏱️ Elapsed Time: {elapsed_time:.4f} seconds")
    logger.info(f"📊 Unique Outcomes: {len(counts)}")
    
    if counts:
        top_outcome = max(counts, key=counts.get)
        top_hits = max(counts.values())
        logger.info(f"📈 Top Outcome: {top_outcome} with {top_hits} hits")

except MemoryError:
    logger.error("❌ CRITICAL: System ran out of RAM.")
except Exception as e:
    logger.error(f"❌ UNEXPECTED FAILURE: {str(e)}", exc_info=True)
finally:
    logger.info("Test sequence terminated.")
