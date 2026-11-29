import numpy as np


def random_circuit(n, depth, seed=0, adjacent_only=False, three_qubit=False):
    """Random circuit over {H,X,Y,Z,S,T,SX,RX,RY,RZ,U,CX,CZ,SWAP,(CCX)}."""
    rng = np.random.default_rng(seed)
    one = ["H", "X", "Y", "Z", "S", "T", "SX", "SDG", "TDG"]
    par = ["RX", "RY", "RZ", "P"]
    ops = []
    for _ in range(depth):
        r = rng.random()
        if r < 0.35:
            ops.append({"gate": str(rng.choice(one)), "qubits": [int(rng.integers(n))]})
        elif r < 0.55:
            ops.append({"gate": str(rng.choice(par)), "qubits": [int(rng.integers(n))],
                        "params": float(rng.uniform(-np.pi, np.pi))})
        elif r < 0.60:
            ops.append({"gate": "U", "qubits": [int(rng.integers(n))],
                        "params": [float(x) for x in rng.uniform(-np.pi, np.pi, 3)]})
        elif three_qubit and r < 0.66 and n >= 3:
            q = [int(x) for x in rng.choice(n, 3, replace=False)]
            ops.append({"gate": "CCX", "qubits": q})
        else:
            if adjacent_only:
                a = int(rng.integers(n - 1))
                q = [a, a + 1] if rng.random() < 0.5 else [a + 1, a]
            else:
                q = [int(x) for x in rng.choice(n, 2, replace=False)]
            ops.append({"gate": str(rng.choice(["CX", "CZ", "SWAP"])), "qubits": q})
    return ops
