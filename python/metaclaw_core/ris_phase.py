"""Ideal single-target RIS phase design, independent of a propagation solver.

With exp(+j*omega*t) time dependence, propagation contributes exp(-j*k*d).
The phase below aligns the two straight free-space legs at the target, up to
one arbitrary common phase. It is not a unit-cell response or coverage solve.
"""
from __future__ import annotations

import math

SCHEMA = "metaclaw.ris-phase-design/1"
METHOD = "closed_form_focus_v1"
SPEED_OF_LIGHT_M_S = 299792458.0


def _number(value, name):
    if type(value) not in (int, float) or not math.isfinite(value):
        raise ValueError(name + " must be finite")
    return float(value)


def _vector(value, name):
    if not isinstance(value, (list, tuple)) or len(value) != 3:
        raise ValueError(name + " must contain three coordinates")
    return [_number(v, name) for v in value]


def _angle(center, normal, point):
    delta = [point[i] - center[i] for i in range(3)]
    length = math.hypot(*delta)
    if length <= 1e-12:
        raise ValueError("A transmitter or receiver coincides with the RIS")
    return math.degrees(math.acos(max(-1., min(1., sum(a*b for a, b in zip(delta, normal))/length))))


def design(definition, site=None):
    """Return row-major cell positions and continuous, centre-relative phases.

    The panel is upright: normal=(cos(yaw),sin(yaw),0), local horizontal tangent
    is (-normal.y,normal.x,0), and local up is global +z. Row zero is at the top,
    column zero at negative tangent. Cell centres have half-wavelength spacing;
    the physical aperture extends half a cell beyond the outermost centres.
    """
    if not isinstance(definition, dict) or not isinstance(definition.get("ris"), dict):
        raise ValueError("A RIS definition is required")
    ris = definition["ris"]
    site = ris if site is None else site
    if not isinstance(site, dict):
        raise ValueError("A RIS site is required")
    frequency = _number(definition.get("frequencyHz"), "frequencyHz")
    if frequency <= 0:
        raise ValueError("frequencyHz must be positive")
    rows, cols = ris.get("rows"), ris.get("columns")
    if any(type(v) is not int or not 1 <= v <= 128 for v in (rows, cols)):
        raise ValueError("RIS rows and columns must be integers from 1 to 128")
    center = _vector(site.get("positionM"), "RIS position")
    normal = _vector(site.get("normal"), "RIS normal")
    if abs(math.hypot(*normal)-1) > 1e-12 or abs(normal[2]) > 1e-12:
        raise ValueError("RIS normal must be an upright unit vector")
    tx = _vector(definition.get("transmitter", {}).get("positionM"), "transmitter")
    ue = _vector(definition.get("receiver", {}).get("positionM"), "receiver")
    limit = ris.get("angleLimitDeg", 45)
    if type(limit) not in (int, float) or limit not in (45, 60):
        raise ValueError("angleLimitDeg must be 45 or 60")
    wavelength = SPEED_OF_LIGHT_M_S/frequency
    spacing, wave_number = wavelength/2, 2*math.pi/wavelength
    if not math.isfinite(wave_number) or not math.isfinite(spacing) or spacing <= 0:
        raise ValueError("Frequency produces nonfinite geometry")
    size = ris.get("sizeM")
    if not isinstance(size, (list, tuple)) or len(size) != 2 or any(
        not math.isclose(_number(v, "RIS size"), expected, rel_tol=1e-12, abs_tol=1e-12)
        for v, expected in zip(size, (cols*spacing, rows*spacing))
    ):
        raise ValueError("RIS aperture must match its half-wavelength cell grid")
    tangent, up = [-normal[1], normal[0], 0.], [0., 0., 1.]
    reference = math.dist(tx, center)+math.dist(ue, center)
    incident, reflected = _angle(center, normal, tx), _angle(center, normal, ue)
    positions, phases, wrapped = [], [], []
    for row in range(rows):
        position_row, phase_row, wrapped_row = [], [], []
        for col in range(cols):
            horizontal = (col-(cols-1)/2)*spacing
            vertical = ((rows-1)/2-row)*spacing
            p = [center[i]+horizontal*tangent[i]+vertical*up[i] for i in range(3)]
            a, b = math.dist(tx, p), math.dist(ue, p)
            if min(a, b) <= 1e-12:
                raise ValueError("A transmitter or receiver coincides with a RIS cell")
            phase = wave_number*((a+b)-reference)
            if not math.isfinite(phase):
                raise ValueError("Phase design is nonfinite")
            position_row.append(p)
            phase_row.append(phase)
            wrapped_row.append(phase % (2*math.pi))
        positions.append(position_row)
        phases.append(phase_row)
        wrapped.append(wrapped_row)
    return {
        "schema": SCHEMA, "method": METHOD, "reference": "panel_center",
        "phaseConvention": "exp(+j*phase)", "phasorConvention": "exp(+j*omega*t)",
        "frequencyHz": frequency, "wavelengthM": wavelength, "wavenumberRadPerM": wave_number,
        "rows": rows, "cols": cols, "spacingM": spacing,
        "centerM": center, "normal": normal, "tangent": tangent, "up": up,
        "transmitterM": tx, "receiverM": ue, "referencePathLengthM": reference,
        "phaseProfileRad": [phases], "phaseWrappedRad": wrapped, "cellPositionsM": positions,
        "incidentAngleDeg": incident, "reflectionAngleDeg": reflected, "angleLimitDeg": limit,
    }


# --- Realizable-state layer -------------------------------------------------
# The closed-form profile above is an ideal design: continuous phase and unit
# amplitude. Anything presented as a device state must come from a qualified
# cell-response library whose declared domain covers this design; otherwise the
# realization stays explicitly ideal. Unit amplitude is never relabelled physical.

REALIZATION_SCHEMA = "metaclaw.ris-phase-realization/1"
LIBRARY_SCHEMA = "metaclaw.ris-cell-library/1"
IDEAL_STATE = "ideal_continuous_phase_unit_amplitude"
QUANTIZED_STATE = "quantized_phase_ideal_unit_amplitude"
PHYSICAL_STATE = "qualified_cell_library_states"
TAU = 2 * math.pi


def _wrap(value):
    return value % TAU


def _wrapped_difference(a, b):
    return abs(math.remainder(a - b, TAU))


def _profile_rows(profile):
    if not isinstance(profile, dict) or profile.get("schema") != SCHEMA or profile.get("method") != METHOD:
        raise ValueError("A closed-form phase design is required")
    rows = profile.get("phaseProfileRad")
    if not isinstance(rows, list) or len(rows) != 1 or not isinstance(rows[0], list) or not rows[0]:
        raise ValueError("Phase design must carry one unwrapped phase profile")
    for row in rows[0]:
        if not isinstance(row, list) or not row or any(type(v) not in (int, float) or not math.isfinite(v) for v in row):
            raise ValueError("Phase profile rows must be finite numbers")
    if any(len(row) != len(rows[0][0]) for row in rows[0]):
        raise ValueError("Phase profile rows must have equal length")
    return rows[0]


def ideal_realization(profile):
    """Explicit ideal state: the designed continuous phase with unit amplitude."""
    rows = _profile_rows(profile)
    return {
        "schema": REALIZATION_SCHEMA, "state": IDEAL_STATE, "realizable": False,
        "label": "Ideal response model: continuous phase, unit amplitude. No qualified unit-cell library is linked; no device loss, quantization or bandwidth is represented.",
        "amplitude": "unit (ideal)", "phase": "continuous (ideal)",
        "phaseProfileRad": [[list(row) for row in rows]],
        "phaseWrappedRad": [[_wrap(v) for v in row] for row in rows],
        "amplitudeProfile": [[1.0 for _ in row] for row in rows],
        "libraryIdentity": None,
    }


def quantize_phase(profile, bits):
    """Snap the relative design phase to 2**bits uniform levels; amplitude stays ideal.

    This is a quantized *design*, not a device: the levels are exact and the
    amplitude remains unit because no cell response is consulted.
    """
    rows = _profile_rows(profile)
    if type(bits) is not int or not 1 <= bits <= 8:
        raise ValueError("Quantization bits must be an integer from 1 to 8")
    levels = 2 ** bits
    step = TAU / levels
    indices, quantized, errors = [], [], []
    for row in rows:
        index_row, phase_row = [], []
        for value in row:
            wrapped = _wrap(value)
            index = int(round(wrapped / step)) % levels
            index_row.append(index)
            phase_row.append(index * step)
            errors.append(_wrapped_difference(index * step, wrapped))
        indices.append(index_row)
        quantized.append(phase_row)
    return {
        "schema": REALIZATION_SCHEMA, "state": QUANTIZED_STATE, "realizable": False,
        "label": "Quantized design: %d-bit (%d uniform phase levels), ideal unit amplitude. No qualified unit-cell library is linked; this is not a measured device state." % (bits, levels),
        "bits": bits, "levels": levels, "stepRad": step,
        "amplitude": "unit (ideal)", "phase": "%d-bit uniform levels (design quantization)" % bits,
        "phaseProfileRad": [quantized], "phaseWrappedRad": quantized, "levelIndices": indices,
        "amplitudeProfile": [[1.0 for _ in row] for row in rows],
        "maxQuantizationErrorRad": max(errors), "rmsQuantizationErrorRad": math.sqrt(sum(e * e for e in errors) / len(errors)),
        "libraryIdentity": None,
    }


def _library_states(library):
    states = library.get("states")
    if not isinstance(states, list) or len(states) < 2:
        raise ValueError("A qualified cell library needs at least two states")
    parsed, ids = [], set()
    for state in states:
        if not isinstance(state, dict) or not isinstance(state.get("id"), str) or not state["id"] or state["id"] in ids:
            raise ValueError("Cell library states need unique string ids")
        coefficient = state.get("coefficient")
        if not isinstance(coefficient, (list, tuple)) or len(coefficient) != 2:
            raise ValueError("Cell library states need a complex coefficient [re, im]")
        value = complex(_number(coefficient[0], "coefficient"), _number(coefficient[1], "coefficient"))
        if abs(value) > 1 + 1e-12 or abs(value) == 0:
            raise ValueError("Cell library coefficients must be passive and nonzero")
        if "phaseRad" in state and _wrapped_difference(_number(state["phaseRad"], "phaseRad"), math.atan2(value.imag, value.real)) > 1e-9:
            raise ValueError("Cell library state phase disagrees with its coefficient")
        ids.add(state["id"])
        parsed.append((state["id"], value))
    return parsed


def apply_physical_states(profile, library, *, polarization="V"):
    """Select the nearest qualified cell state per cell; refuse out-of-domain use."""
    rows = _profile_rows(profile)
    if not isinstance(library, dict) or library.get("schema") != LIBRARY_SCHEMA:
        raise ValueError("Cell library must declare " + LIBRARY_SCHEMA)
    if library.get("qualified") is not True:
        raise ValueError("Cell library is not marked qualified; ideal response retained")
    provenance = library.get("provenance")
    if not isinstance(provenance, dict) or not isinstance(provenance.get("source"), str) or not provenance["source"]:
        raise ValueError("Cell library requires provenance.source")
    frequency = _number(library.get("frequencyHz"), "library frequencyHz")
    if not math.isclose(frequency, profile["frequencyHz"], rel_tol=1e-9, abs_tol=0):
        raise ValueError("Cell library frequency %g Hz does not match the design frequency %g Hz" % (frequency, profile["frequencyHz"]))
    if library.get("polarization") != polarization:
        raise ValueError("Cell library polarization does not match the scene polarization " + str(polarization))
    spacing = _number(library.get("latticeSpacingM"), "library latticeSpacingM")
    if not math.isclose(spacing, profile["spacingM"], rel_tol=1e-9, abs_tol=0):
        raise ValueError("Cell library lattice spacing does not match the half-wavelength design lattice")
    domain = library.get("incidenceAngleDegRange")
    if not isinstance(domain, (list, tuple)) or len(domain) != 2 or not 0 <= _number(domain[0], "incidence") <= _number(domain[1], "incidence") <= 90:
        raise ValueError("Cell library needs incidenceAngleDegRange [low, high] in degrees")
    for name in ("incidentAngleDeg", "reflectionAngleDeg"):
        angle = profile[name]
        if not domain[0] - 1e-9 <= angle <= domain[1] + 1e-9:
            raise ValueError("Design %s %.3f lies outside the qualified library domain %g-%g degrees" % (name, angle, domain[0], domain[1]))
    states = _library_states(library)
    ids, coefficients, amplitudes, phases, errors = [], [], [], [], []
    for row in rows:
        id_row, coefficient_row, amplitude_row, phase_row = [], [], [], []
        for value in row:
            target = _wrap(value)
            state_id, coefficient = min(states, key=lambda item: (_wrapped_difference(math.atan2(item[1].imag, item[1].real), target), item[0]))
            applied = math.atan2(coefficient.imag, coefficient.real)
            id_row.append(state_id)
            coefficient_row.append([coefficient.real, coefficient.imag])
            amplitude_row.append(abs(coefficient))
            phase_row.append(_wrap(applied))
            errors.append(_wrapped_difference(applied, target))
        ids.append(id_row)
        coefficients.append(coefficient_row)
        amplitudes.append(amplitude_row)
        phases.append(phase_row)
    flat = [a for row in amplitudes for a in row]
    return {
        "schema": REALIZATION_SCHEMA, "state": PHYSICAL_STATE, "realizable": True,
        "label": "Qualified cell library %s applied: %d states, mean amplitude %.4f, max phase error %.4f rad. Domain %s Hz, %g-%g degrees, polarization %s." % (
            library.get("id", "unnamed"), len(states), sum(flat) / len(flat), max(errors), format(frequency, ".15g"), domain[0], domain[1], polarization),
        "amplitude": "per-state complex coefficient magnitude (library)", "phase": "per-state coefficient argument (library)",
        "phaseProfileRad": [phases], "phaseWrappedRad": phases, "coefficientProfile": coefficients,
        "amplitudeProfile": amplitudes, "stateIds": ids,
        "meanAmplitude": sum(flat) / len(flat), "minimumAmplitude": min(flat),
        "maxPhaseErrorRad": max(errors), "rmsPhaseErrorRad": math.sqrt(sum(e * e for e in errors) / len(errors)),
        "libraryIdentity": {"id": library.get("id"), "schema": LIBRARY_SCHEMA, "frequencyHz": frequency,
                            "incidenceAngleDegRange": [float(domain[0]), float(domain[1])], "polarization": polarization,
                            "latticeSpacingM": spacing, "stateCount": len(states), "provenance": dict(provenance)},
    }


def realize(profile, *, bits=None, library=None, polarization="V"):
    """Return the ideal, quantized-design or qualified-library realization; never a relabelled ideal."""
    if library is not None:
        return apply_physical_states(profile, library, polarization=polarization)
    if bits is not None:
        return quantize_phase(profile, bits)
    return ideal_realization(profile)
