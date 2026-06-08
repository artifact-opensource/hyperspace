import numpy as np
import random
import time
import json
import os

class CalibrationMap:
    """
    Simulates the daily calibration report of a QPU.
    Maps qubits and edges to their current error rates.
    """
    def __init__(self, num_qubits=14):
        self.num_qubits = num_qubits
        # Qubit-level decoherence (T1/T2 proxy)
        self.qubit_noise = {i: random.uniform(0.001, 0.05) for i in range(num_qubits)}
        # Edge-level gate error (CX error rates)
        self.edge_noise = {}
        for i in range(num_qubits - 1):
            self.edge_noise[(i, i+1)] = random.uniform(0.01, 0.1)

    def get_edge_weight(self, u, v):
        # Return the error rate of the edge, or a high penalty if no edge exists
        return self.edge_noise.get(tuple(sorted((u, v))), 1.0)

    def update_calibration(self):
        """Simulates daily drift in hardware performance."""
        for i in self.qubit_noise:
            self.qubit_noise[i] += random.uniform(-0.001, 0.001)
        for edge in self.edge_noise:
            self.edge_noise[edge] += random.uniform(-0.005, 0.005)
        print("[Calibration] Hardware drift updated.")

class CalibrationAwareRouter:
    """
    Implements the 'Calibration-Aware' logic from the Thesis.
    Routes quantum operations away from 'dead zones' (high-noise edges).
    """
    def __init__(self, cal_map):
        self.cal_map = cal_map

    def find_cleanest_path(self, start_qubit, end_qubit):
        """
        Dijkstra-like search to find the path with the minimum cumulative error.
        """
        import heapq
        
        queue = [(0, start_qubit, [])]
        visited = set()
        
        while queue:
            (cost, current, path) = heapq.heappop(queue)
            if current in visited:
                continue
            
            visited.add(current)
            path = path + [current]
            
            if current == end_qubit:
                return path, cost
            
            # Check neighbors (Linear topology for simplicity)
            for neighbor in [current - 1, current + 1]:
                if 0 <= neighbor < self.cal_map.num_qubits:
                    weight = self.cal_map.get_edge_weight(current, neighbor)
                    heapq.heappush(queue, (cost + weight, neighbor, path))
        
        return None, float('inf')

# Integration into the Hyperspace Pipeline
if __name__ == "__main__":
    cal = CalibrationMap()
    router = CalibrationAwareRouter(cal)
    
    start, end = 0, 5
    path, cost = router.find_cleanest_path(start, end)
    print(f"🚀 Routing from {start} to {end}...")
    print(f" |-> Cleanest Path: {path}")
    print(f" |-> Cumulative Noise Cost: {cost:.4f}")
