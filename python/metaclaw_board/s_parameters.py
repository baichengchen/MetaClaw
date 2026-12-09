"""JSON display components of native S samples; no solver or browser arithmetic.

Matrices are frequency/output-port/input-port major, like the source S matrix.
The display floor is -300 dB (linear magnitude 1e-15). Values below the floor
are flagged; their undefined/unreliable phase is represented by finite 0 degrees.
Unwrapping never bridges a floored sample. Group delay uses adjacent native
samples, is located at interval midpoints and is unavailable across such gaps.
"""
from __future__ import annotations

from copy import deepcopy

import numpy as np

from .nport import samples

SCHEMA = "metaclaw.board-s-display/1"
MAGNITUDE_FLOOR_DB = -300.0
MAGNITUDE_FLOOR = 1e-15
DELAY_METHOD = "negative unwrapped phase difference / (2*pi*frequency_step_hz)"


def _unwrapped(phase, floored):
    output = np.zeros_like(phase)
    for row in range(phase.shape[1]):
        for col in range(phase.shape[2]):
            indices = np.flatnonzero(~floored[:, row, col])
            for segment in np.split(indices, np.flatnonzero(np.diff(indices) != 1) + 1):
                if len(segment):
                    output[segment, row, col] = np.unwrap(phase[segment, row, col])
    return output


def display_components(freqs, matrix, ports, *, unwrap_phase=False, include_group_delay=False):
    """Return finite service-owned display arrays without modifying native samples.

    ``ports`` is the exact ordered source list. S labels refer to positions in
    this list, including after reduction; each view also carries the original
    from/to port objects. Group-delay values are seconds or ``None`` with an
    explicit validity mask, never NaN. Its per-interval frequency steps are Hz.
    A sampled phase change exceeding pi cannot be disambiguated by unwrapping;
    callers must supply a sufficiently dense native grid for delay interpretation.
    """
    if type(unwrap_phase) is not bool or type(include_group_delay) is not bool:
        raise ValueError("unwrap_phase and include_group_delay must be booleans")
    f, s = samples(freqs, matrix)
    if not isinstance(ports, list) or len(ports) != s.shape[1]:
        raise ValueError("Display ports must match the S matrix port order and count")
    magnitude = np.hypot(s.real, s.imag)
    if not np.isfinite(magnitude).all():
        raise ValueError("S magnitude is outside the finite display range")
    floored = magnitude < MAGNITUDE_FLOOR
    db = 20 * np.log10(np.maximum(magnitude, MAGNITUDE_FLOOR))
    phase = np.where(floored, 0.0, np.angle(s))
    unwrapped = _unwrapped(phase, floored) if unwrap_phase or include_group_delay else None
    degrees = np.rad2deg(unwrapped if unwrap_phase else phase)
    output = {"schema": SCHEMA, "freqs": f.tolist(), "ports": deepcopy(ports),
              "magnitude_floor_db": MAGNITUDE_FLOOR_DB, "magnitude_floor": MAGNITUDE_FLOOR,
              "magnitude_db": db.tolist(), "magnitude_floored": floored.tolist(),
              "phase_deg": degrees.tolist(), "phase_unwrapped": unwrap_phase}
    if include_group_delay:
        steps = np.diff(f)
        if not np.isfinite(steps).all():
            raise ValueError("Frequency steps are outside the finite display range")
        valid = ~floored[:-1] & ~floored[1:]
        delay = -np.diff(unwrapped, axis=0) / (2 * np.pi * steps[:, None, None])
        valid &= np.isfinite(delay)
        output["group_delay"] = {
            "freqs": (f[:-1] + steps / 2).tolist(), "frequency_step_hz": steps.tolist(),
            "seconds": np.where(valid, delay, None).tolist(), "valid": valid.tolist(),
            "method": DELAY_METHOD}

    def view(row, col):
        result = {"from_port": deepcopy(ports[col]), "to_port": deepcopy(ports[row]),
                  "s_parameter": f"S{row + 1}{col + 1}",
                  "real": s[:, row, col].real.tolist(), "imaginary": s[:, row, col].imag.tolist(),
                  "magnitude_db": db[:, row, col].tolist(),
                  "magnitude_floored": floored[:, row, col].tolist(),
                  "phase_deg": degrees[:, row, col].tolist()}
        if include_group_delay:
            result["group_delay"] = {
                **output["group_delay"],
                "seconds": [sample[row][col] for sample in output["group_delay"]["seconds"]],
                "valid": [sample[row][col] for sample in output["group_delay"]["valid"]]}
        return result

    output["views"] = {"transmission": view(len(ports) - 1, 0), "reflection": view(0, 0)}
    return output
