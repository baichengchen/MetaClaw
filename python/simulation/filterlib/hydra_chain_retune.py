"""Offline retuning for the FIL-005 Hydra-6 air-filled combline chain."""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass

import numpy as np
from scipy.optimize import linear_sum_assignment, lsq_linear


_NODES = ("S", "Ax", "Ay", "Bx", "By", "Cx", "Cy", "L")
_EDGES = (
    "S-Ax", "S-Bx", "S-Cx", "L-Ay", "L-By", "L-Cy",
    "Ax-Ay", "Ay-By", "Bx-By", "By-Cy", "Cx-Cy",
)
_F0_HZ = 2.44e9
_FBW = 200e6 / _F0_HZ
_BAND_HZ = (2342048320.5702543, 2542048320.570254)
_QU = 1486.371064645713
_IDENTITY = np.eye(6)


def _matrix(record: Mapping) -> np.ndarray:
    diagonal, edges = record["diag"], record["couplings"]
    if set(diagonal) != set(_NODES[1:-1]) or set(edges) != set(_EDGES):
        raise ValueError("expected the six combline diagonals and eleven chain edges")
    matrix = np.zeros((8, 8))
    for node, value in diagonal.items():
        index = _NODES.index(node)
        matrix[index, index] = value
    for edge, value in edges.items():
        left, right = map(_NODES.index, edge.split("-"))
        matrix[left, right] = matrix[right, left] = value
    if not np.all(np.isfinite(matrix)):
        raise ValueError("combline matrix must be finite")
    return matrix


def _frequency_hz(omega):
    scaled = omega * (_FBW / 2)
    return _F0_HZ * (scaled + np.sqrt(1 + scaled**2))


def _chain_pencil(matrix, qu):
    source, load = matrix[1:-1, 0], matrix[1:-1, -1]
    resonators = matrix[1:-1, 1:-1].astype(complex)
    if qu is not None:
        resonators -= 1j * _IDENTITY / (_FBW * qu)
    return resonators - 1j * (np.outer(source, source) + np.outer(load, load)), source, load


def _features(matrix):
    pencil, source, _ = _chain_pencil(matrix, None)
    # Schur complement of the two ports. Reversing the source loading
    # gives the numerator determinant of S11, including out-of-band roots.
    zeros = pencil + 2j * np.outer(source, source)
    return np.array([
        np.sort_complex(_frequency_hz(np.linalg.eigvals(-part)) / 1e6)
        for part in (pencil, zeros)
    ])


def chain_features(record: Mapping) -> np.ndarray:
    """Return the six loaded poles and six S11 zeros as complex MHz rows."""
    return _features(_matrix(record))


def _admitted_features(fit: Mapping) -> np.ndarray:
    for key, limit in (("rms_complex_residual", 0.02), ("max_abs_s21_err_band", 0.05)):
        value = fit[key]
        if not 0 <= value <= limit:
            raise ValueError(f"port fit fails {key} <= {limit}")
    return chain_features(fit)


def _align(reference, other):
    # Track poles and zeros independently. Match in the complex plane so a
    # crossing in real frequency alone does not exchange two root labels.
    matched = []
    for baseline, changed in zip(reference, other, strict=True):
        _, columns = linear_sum_assignment(abs(baseline[:, None] - changed[None, :]) ** 2)
        matched.append(changed[columns])
    return np.asarray(matched)


def _coordinates(roots):
    return np.stack((roots.real, roots.imag), axis=-1).ravel()


@dataclass(frozen=True)
class ChainPerturbation:
    """Admitted port fit and geometry for a one-knob PEC perturbation."""

    geometry_mm: Mapping[str, float]
    fit: Mapping


@dataclass(frozen=True)
class ChainStep:
    geometry_mm: dict[str, float]
    measured_delta_mm: dict[str, float]
    proposed_delta_mm: dict[str, float]
    jacobian_mhz_per_mm: np.ndarray
    residual_before_mhz: float
    predicted_residual_mhz: float


def plan_chain_step(
    baseline: ChainPerturbation, target: Mapping, perturbations: list[ChainPerturbation],
) -> ChainStep:
    """Take a bounded local step using only one-knob, admitted PEC port fits.

    Geometry maps must describe the same knobs for all runs. Each proposed
    change is limited to the absolute size of its measured perturbation.
    A fresh PEC solve is required to validate any predicted improvement.
    """
    base = _admitted_features(baseline.fit)
    wanted = _coordinates(_align(base, chain_features(target)) - base)
    geometry = dict(baseline.geometry_mm)
    if not np.all(np.isfinite(list(geometry.values()))) or not perturbations:
        raise ValueError("need finite baseline geometry and at least one perturbation")
    deltas = {}
    columns = []
    for sample in perturbations:
        measured = sample.geometry_mm
        if measured.keys() != geometry.keys() or not np.all(np.isfinite(list(measured.values()))):
            raise ValueError("perturbation must have the same finite geometry keys as the baseline")
        changed = [key for key in geometry if measured[key] != geometry[key]]
        if len(changed) != 1 or changed[0] in deltas:
            raise ValueError("each perturbation must change one distinct knob")
        knob = changed[0]
        delta = measured[knob] - geometry[knob]
        deltas[knob] = delta
        displacement = _align(base, _admitted_features(sample.fit)) - base
        columns.append(_coordinates(displacement))

    # Solve in dimensionless fractions of the individual test moves to avoid
    # mixing numerical scales for screws, taps and slots.
    scaled = np.column_stack(columns)
    solution = lsq_linear(scaled, wanted, bounds=(-1.0, 1.0))
    if not solution.success:
        raise RuntimeError(f"chain step did not converge: {solution.message}")
    proposed = {knob: float(fraction * delta)
                for (knob, delta), fraction in zip(deltas.items(), solution.x, strict=True)}
    return ChainStep(
        geometry_mm={key: value + proposed.get(key, 0.0) for key, value in geometry.items()},
        measured_delta_mm=deltas,
        proposed_delta_mm=proposed,
        jacobian_mhz_per_mm=scaled / np.array(list(deltas.values())),
        residual_before_mhz=float(np.linalg.norm(wanted)),
        predicted_residual_mhz=float(np.linalg.norm(wanted - scaled @ solution.x)),
    )


@dataclass(frozen=True)
class CircuitMaskCheck:
    verdict: str
    evaluated_intervals: int
    witness_hz: float | None = None
    insertion_loss_db: float | None = None
    return_loss_db: float | None = None


def check_chain_circuit_mask(
    record: Mapping, *, qu: float | None = _QU, max_intervals: int = 16384,
) -> CircuitMaskCheck:
    """Check the frozen strict in-band circuit mask across the whole interval.

    Bound response variation on each subinterval using the loaded resolvent
    at its center. If subdivision cannot resolve the strict inequalities,
    return `unresolved`. The circuit check is a retuning screen only.
    """
    if qu is not None and (not np.isfinite(qu) or qu <= 0):
        raise ValueError("unloaded Q must be positive and finite, or None for PEC")
    if type(max_intervals) is not int or max_intervals < 1:
        raise ValueError("max_intervals must be a positive integer")
    pencil, source, load = _chain_pencil(_matrix(record), qu)
    minimum_transmission = 10 ** (-3 / 20)
    maximum_reflection = 10 ** (-10 / 20)
    band = np.array(_BAND_HZ) / _F0_HZ
    bounds = (band - 1 / band) / _FBW
    # Evaluate the band edges and pole centers directly, then bound all
    # intervening intervals. Pole-centered samples expose narrow dark modes.
    pole_centers = np.linalg.eigvals(-pencil).real
    cuts = np.unique(np.r_[bounds, pole_centers[(bounds[0] < pole_centers) & (pole_centers < bounds[1])]])
    pending = list(zip(cuts[:-1], cuts[1:], strict=True))
    pending.extend((cut, cut) for cut in cuts)
    for count in range(1, max_intervals + 1):
        lo, hi = pending.pop()
        center = (lo + hi) / 2
        radius = (hi - lo) / 2
        lhs = pencil + center * _IDENTITY
        try:
            inverse = np.linalg.solve(lhs, _IDENTITY)
        except np.linalg.LinAlgError:
            return CircuitMaskCheck("unresolved", count)
        if not np.all(np.isfinite(inverse)):
            return CircuitMaskCheck("unresolved", count)
        drive = inverse @ source
        reflection = abs(-1 - 2j * source @ drive)
        transmission = abs(2j * load @ drive)

        # For computed inverse X, the residual over this interval is
        # I - (lhs + delta*I) X. Bound that residual by a Neumann series,
        # using the Frobenius norm as an upper bound on the operator norm.
        inverse_norm = np.linalg.norm(inverse)
        pad = 64 * np.finfo(float).eps * max(1.0, np.linalg.norm(lhs) * inverse_norm)
        residual = _IDENTITY - lhs @ inverse
        center_error = np.linalg.norm(residual) + pad
        drive_error = np.linalg.norm(residual @ source) + pad * np.linalg.norm(source)
        port_gain = 2 * np.array([np.linalg.norm(port @ inverse) for port in (source, load)])
        if center_error < 1:
            dr, dt = port_gain * drive_error / (1 - center_error) + pad
            if reflection - dr >= maximum_reflection or transmission + dt <= minimum_transmission:
                with np.errstate(divide="ignore"):
                    return CircuitMaskCheck(
                        "fail", count, float(_frequency_hz(center)),
                        float(-20 * np.log10(transmission)), float(-20 * np.log10(reflection)),
                    )
        interval_error = center_error + radius * inverse_norm
        if interval_error < 1:
            scale = (drive_error + radius * np.linalg.norm(drive)) / (1 - interval_error)
            dr, dt = port_gain * scale + pad
            if (reflection + dr < maximum_reflection and transmission - dt > minimum_transmission):
                if not pending:
                    return CircuitMaskCheck("pass", count)
                continue
        if not lo < center < hi:
            return CircuitMaskCheck("unresolved", count)
        pending.extend(((lo, center), (center, hi)))
    return CircuitMaskCheck("unresolved", max_intervals)
