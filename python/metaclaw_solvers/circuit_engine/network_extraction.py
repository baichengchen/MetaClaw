"""RMS network-data waves and full-rank extraction for retained circuit evidence.

These algebraic helpers do not propagate fields or execute a Maxwell solver."""
from __future__ import annotations

import numpy as np
from scipy import linalg


PORT_CONDITION_LIMIT = 1e10
SOURCE_ABSOLUTE_FLOOR = 1e-12


def power_waves(voltage: np.ndarray, current_entering: np.ndarray,
                reference_ohms: np.ndarray | float = 50.) -> tuple[np.ndarray, np.ndarray]:
    v, i = np.asarray(voltage, dtype=complex), np.asarray(current_entering, dtype=complex)
    if v.shape != i.shape or v.ndim < 1 or not np.isfinite(v).all() or not np.isfinite(i).all():
        raise ValueError("finite voltage/current arrays must have identical port-first shape")
    reference = np.broadcast_to(np.asarray(reference_ohms, dtype=float), (v.shape[0],))
    if not np.isfinite(reference).all() or np.any(reference <= 0):
        raise ValueError("RMS power waves require real positive reference resistances")
    shape = (len(reference),) + (1,) * (v.ndim - 1)
    r, root_r = reference.reshape(shape), np.sqrt(reference).reshape(shape)
    return (v + r * i) / (2 * root_r), (v - r * i) / (2 * root_r)


def extract_scattering(incident: np.ndarray, reflected: np.ndarray, *,
                       condition_limit: float = PORT_CONDITION_LIMIT,
                       source_floor: float = SOURCE_ABSOLUTE_FLOOR) -> tuple[np.ndarray, dict]:
    a, b = np.asarray(incident, dtype=complex), np.asarray(reflected, dtype=complex)
    if a.ndim != 2 or b.shape != a.shape or a.shape[0] != a.shape[1]:
        raise ValueError("one full square independent excitation basis is required")
    if not np.isfinite(a).all() or not np.isfinite(b).all():
        raise ValueError("nonfinite port basis")
    singular = linalg.svdvals(a)
    if singular[-1] <= source_floor:
        raise ValueError("incident source basis is rank deficient or below spectral floor")
    condition = float(singular[0] / singular[-1])
    if condition > condition_limit:
        raise ValueError("incident source basis condition exceeds admission")
    s = linalg.solve(a.T, b.T).T  # S A = B, with no explicit inverse.
    return s, {"rank": len(singular), "condition": condition,
               "minimum_incident_singular_value": float(singular[-1]),
               "source_floor": source_floor, "condition_limit": condition_limit,
               "normalization": "RMS; current enters passive network"}

