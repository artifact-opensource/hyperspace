"""
Hyperspace gate library.

Conventions (used everywhere in the repo):
  * Qubit 0 is the MOST significant bit of a basis-state index:
        index = sum_i  b_i * 2**(n-1-i)
  * A two-qubit matrix acts on the ordered pair (first, second) with index
        2*b_first + b_second,   e.g. CX = control first, target second.
  * A circuit is a list of dicts: {'gate': 'RZ', 'qubits': [3], 'params': 0.5}
    ('params' is optional; it may be a scalar or a sequence).
"""
from __future__ import annotations

import numpy as np

_S2 = 1.0 / np.sqrt(2.0)

I2 = np.eye(2, dtype=complex)
X = np.array([[0, 1], [1, 0]], dtype=complex)
Y = np.array([[0, -1j], [1j, 0]], dtype=complex)
Z = np.array([[1, 0], [0, -1]], dtype=complex)
H = np.array([[1, 1], [1, -1]], dtype=complex) * _S2
S = np.array([[1, 0], [0, 1j]], dtype=complex)
SDG = S.conj().T
T = np.array([[1, 0], [0, np.exp(1j * np.pi / 4)]], dtype=complex)
TDG = T.conj().T
SX = 0.5 * np.array([[1 + 1j, 1 - 1j], [1 - 1j, 1 + 1j]], dtype=complex)
SXDG = SX.conj().T

CX = np.array([[1, 0, 0, 0], [0, 1, 0, 0], [0, 0, 0, 1], [0, 0, 1, 0]], dtype=complex)
CZ = np.diag([1, 1, 1, -1]).astype(complex)
SWAP = np.array([[1, 0, 0, 0], [0, 0, 1, 0], [0, 1, 0, 0], [0, 0, 0, 1]], dtype=complex)


def RX(theta: float) -> np.ndarray:
    c, s = np.cos(theta / 2), np.sin(theta / 2)
    return np.array([[c, -1j * s], [-1j * s, c]], dtype=complex)


def RY(theta: float) -> np.ndarray:
    c, s = np.cos(theta / 2), np.sin(theta / 2)
    return np.array([[c, -s], [s, c]], dtype=complex)


def RZ(theta: float) -> np.ndarray:
    return np.array([[np.exp(-1j * theta / 2), 0], [0, np.exp(1j * theta / 2)]], dtype=complex)


def PHASE(lam: float) -> np.ndarray:
    return np.array([[1, 0], [0, np.exp(1j * lam)]], dtype=complex)


def U3(theta: float, phi: float, lam: float) -> np.ndarray:
    c, s = np.cos(theta / 2), np.sin(theta / 2)
    return np.array(
        [[c, -np.exp(1j * lam) * s], [np.exp(1j * phi) * s, np.exp(1j * (phi + lam)) * c]],
        dtype=complex,
    )


_FIXED_1Q = {
    "ID": I2, "I": I2, "X": X, "Y": Y, "Z": Z, "H": H,
    "S": S, "SDG": SDG, "T": T, "TDG": TDG, "SX": SX, "SXDG": SXDG,
}
_PARAM_1Q = {"RX": RX, "RY": RY, "RZ": RZ, "P": PHASE, "PHASE": PHASE, "U": U3, "U3": U3}
_FIXED_2Q = {"CX": CX, "CNOT": CX, "CZ": CZ, "SWAP": SWAP}

ARITY = {name: 1 for name in list(_FIXED_1Q) + list(_PARAM_1Q)}
ARITY.update({name: 2 for name in _FIXED_2Q})
ARITY["CCX"] = 3
ARITY["TOFFOLI"] = 3


def op_params(op: dict) -> tuple:
    p = op.get("params", None)
    if p is None:
        return ()
    if np.isscalar(p):
        return (float(p),)
    return tuple(float(x) for x in np.asarray(p).ravel())


def gate_matrix(name: str, params: tuple = ()) -> np.ndarray:
    """Matrix of a 1- or 2-qubit gate. (CCX is handled by simulators/transpiler.)"""
    key = name.upper()
    if key in _FIXED_1Q:
        return _FIXED_1Q[key]
    if key in _PARAM_1Q:
        return _PARAM_1Q[key](*params)
    if key in _FIXED_2Q:
        return _FIXED_2Q[key]
    raise ValueError(f"Unknown or unsupported gate '{name}'")
