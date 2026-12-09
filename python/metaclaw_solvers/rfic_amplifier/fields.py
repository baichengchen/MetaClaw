"""Coherent reconstruction from admitted native complex E/H basis fields.

No analytical dipole or behavioral amplifier field generator is used here.
"""
from __future__ import annotations
import math
import numpy as np
from .ports import PHASOR_CONVENTION, basis_coefficients, complex_array


def reconstruct_fields(raw_e_rms, raw_h_rms, raw_incident, circuit_incident, *,
                       native_binding, requested_binding, valid_mask=None):
    required = ("geometry_revision", "physical_parameters", "frequency_Hz", "port_order", "run_id", "phasor_convention")
    if not all(key in native_binding and native_binding[key] == requested_binding.get(key) for key in required):
        raise ValueError("Field basis geometry, frequency, ports and native run must match exactly")
    if native_binding["phasor_convention"] != PHASOR_CONVENTION:
        raise ValueError("Field basis must explicitly use RMS exp(+j omega t)")
    f = native_binding["frequency_Hz"]
    if isinstance(f, bool) or not isinstance(f, (float, int)) or not math.isfinite(f) or f <= 0:
        raise ValueError("A positive fundamental frequency is required")
    e, h = complex_array(raw_e_rms, "E basis"), complex_array(raw_h_rms, "H basis")
    if e.shape != h.shape or e.ndim < 3 or e.shape[-1] != 3:
        raise ValueError("Every excitation requires all complex Cartesian E and H components")
    coefficients = basis_coefficients(raw_incident, circuit_incident)
    if e.shape[0] != len(coefficients) or len(native_binding["port_order"]) != len(coefficients):
        raise ValueError("Every port requires one independent raw field basis")
    mask = np.ones(e.shape[1:-1], dtype=bool) if valid_mask is None else np.asarray(valid_mask)
    if mask.dtype != bool or mask.shape != e.shape[1:-1]:
        raise ValueError("Field mask must match the spatial grid")
    total_e = np.tensordot(coefficients, e, axes=(0, 0))
    total_h = np.tensordot(coefficients, h, axes=(0, 0))
    return {"E_rms": total_e, "H_rms": total_h, "coefficients": coefficients,
        "E_magnitude_V_m": np.linalg.norm(total_e, axis=-1),
        "H_magnitude_A_m": np.linalg.norm(total_h, axis=-1),
        "valid_mask": mask, "binding": dict(native_binding), "harmonic_scope": "fundamental_only"}


def instantaneous(rms_phasor, phase_rad):
    if not math.isfinite(phase_rad):
        raise ValueError("Phase must be finite")
    # Wrapping gives exact renderer identity at phase 0 and 2*pi.
    return np.sqrt(2)*np.real(complex_array(rms_phasor, "RMS field")*np.exp(1j*(phase_rad % (2*math.pi))))


# --- Circuit-driven overlay admission -------------------------------------
# The overlay is admitted for one die only. Any other geometry fails closed.
ROUTED_FIELD_DIE = "ihp-sg13g2-routed-candidate-20261130-grounded-substrate"
FIELD_EVIDENCE_SCHEMA = "metahz.rfic-amplifier-field-evidence/v1"
FIELD_OVERLAY_SCHEMA = "metahz.rfic-amplifier-field-overlay/v1"
CIRCUIT_SETTINGS = ("frequency_Hz", "temperature_C", "available_power_dBm", "collector_supply_V", "base_bias_supply_V")
_BINDING = ("geometry_revision", "physical_parameters", "frequency_Hz", "port_order", "run_id", "phasor_convention")
_MAX_SAMPLES = 20000


def _identity(value):
    return isinstance(value, str) and bool(value.strip())


def _number(value):
    return isinstance(value, (int, float)) and not isinstance(value, bool) and math.isfinite(value)


def _waves(rows, count):
    if not isinstance(rows, list) or len(rows) != count or not all(
            isinstance(row, dict) and set(row) == {"re", "im"} and _number(row["re"]) and _number(row["im"]) for row in rows):
        raise ValueError("Coupled circuit incident waves need one finite complex value per ordered port")
    return np.array([complex(row["re"], row["im"]) for row in rows])


def circuit_driven_overlay(manifest, columns, *, geometry_revision, physical_parameters, circuit_settings):
    """Reconstruct the coupled-circuit E/H overlay, or raise; never substitutes.

    ``manifest`` is the operator's field-evidence record: a native field basis
    (one retained column per port) and the coupled circuit run that supplies
    the incident waves at those same ports. ``columns`` holds the retained
    arrays of each basis column, in port order. The caller states the geometry
    and circuit settings it is about to display; all three must agree exactly.
    """
    if not isinstance(manifest, dict) or manifest.get("schema") != FIELD_EVIDENCE_SCHEMA:
        raise ValueError("Unsupported field-overlay evidence record")
    basis, coupled = manifest.get("basis"), manifest.get("coupled")
    if not isinstance(basis, dict) or not isinstance(coupled, dict):
        raise ValueError("Field-overlay evidence needs a native basis and a coupled circuit run")
    native = {key: basis.get(key) for key in _BINDING}
    ports = native["port_order"]
    if (not isinstance(ports, list) or not ports or len(set(map(str, ports))) != len(ports) or not all(map(_identity, ports))
            or not _identity(native["run_id"]) or not _identity(native["geometry_revision"])
            or not isinstance(native["physical_parameters"], dict)):
        raise ValueError("Field basis needs its geometry, native run and unique ordered ports")
    if geometry_revision != ROUTED_FIELD_DIE or native["geometry_revision"] != ROUTED_FIELD_DIE:
        raise ValueError(f"The circuit-driven overlay is admitted only on die {ROUTED_FIELD_DIE}; "
                         f"displayed {geometry_revision!r}, field basis {native['geometry_revision']!r}")
    if not _identity(coupled.get("run_id")) or coupled.get("network_qualified") is not True:
        raise ValueError("The coupled circuit run is not identified or its extracted network is not qualified")
    correspondence = coupled.get("circuit_terminal_correspondence")
    if not isinstance(correspondence, dict) or set(correspondence) != set(ports) or any(
            value != "qualified" for value in correspondence.values()):
        raise ValueError("Every field-basis port needs a qualified circuit terminal correspondence")
    settings = coupled.get("circuit_settings")
    if (not isinstance(settings, dict) or set(settings) != set(CIRCUIT_SETTINGS) or not all(map(_number, settings.values()))
            or settings != circuit_settings):
        raise ValueError("The coupled circuit run used different bias, drive, temperature or frequency settings")
    if settings["frequency_Hz"] != native["frequency_Hz"]:
        raise ValueError("The coupled fundamental differs from the field-basis frequency")
    # The coupled run names the extraction it was solved against. That name,
    # the die and the port order must equal the field basis exactly.
    requested = dict(geometry_revision=geometry_revision, physical_parameters=physical_parameters,
                     frequency_Hz=coupled.get("frequency_Hz"), port_order=coupled.get("port_order"),
                     run_id=coupled.get("field_basis_run_id"), phasor_convention=coupled.get("phasor_convention"))
    if coupled.get("geometry_revision") != geometry_revision:
        raise ValueError("The coupled circuit run was solved on a different die")
    if not isinstance(columns, (list, tuple)) or len(columns) != len(ports):
        raise ValueError("Every port requires one retained native field column")
    first = columns[0]
    coordinates = np.asarray(first["coordinates_m"], dtype=float)
    mask = np.asarray(first["valid_mask"])
    if (coordinates.shape != mask.shape + (3,) or mask.dtype != bool or not mask.any()
            or int(mask.sum()) > _MAX_SAMPLES or not np.isfinite(coordinates[mask]).all()):
        raise ValueError("Field basis sample grid is missing, nonfinite or too large")
    for column in columns:
        if (float(column["frequency_Hz"]) != native["frequency_Hz"]
                or not np.array_equal(np.asarray(column["valid_mask"]), mask)
                or not np.array_equal(np.asarray(column["coordinates_m"], dtype=float), coordinates, equal_nan=True)):
            raise ValueError("Field basis columns differ in frequency or sample grid")
    # Samples outside the declared mask carry no admitted value.
    stack = lambda key: np.stack([np.where(mask[..., None], np.asarray(column[key]), 0) for column in columns])
    raw_incident = np.stack([np.asarray(column["incident_sqrt_W"]) for column in columns], axis=1)
    incident = _waves(coupled.get("incident_sqrt_W"), len(ports))
    if not np.any(incident):
        raise ValueError("The coupled circuit run delivers no incident wave")
    result = reconstruct_fields(stack("E_rms_V_per_m"), stack("H_rms_A_per_m"), raw_incident, incident,
                                native_binding=native, requested_binding=requested, valid_mask=mask)
    e, h = result["E_rms"][mask], result["H_rms"][mask]
    if not (np.isfinite(e).all() and np.isfinite(h).all()):
        raise ValueError("Reconstructed field is nonfinite inside the declared mask")
    points = coordinates[mask]*1e6
    part = lambda values: {axis: {"re": values[:, k].real.tolist(), "im": values[:, k].imag.tolist()}
                           for k, axis in enumerate("xyz")}
    pair = lambda value: {"re": float(value.real), "im": float(value.imag)}
    return {
        "schema": FIELD_OVERLAY_SCHEMA,
        "binding": {"geometry_revision": geometry_revision, "physical_parameters": dict(physical_parameters),
                    "frequency_Hz": native["frequency_Hz"], "port_order": list(ports),
                    "field_basis_run_id": native["run_id"], "coupled_run_id": coupled["run_id"],
                    "phasor_convention": PHASOR_CONVENTION, "circuit_settings": dict(settings)},
        "harmonic_scope": result["harmonic_scope"],
        "sample_count": int(mask.sum()),
        "x_um": points[:, 0].tolist(), "y_um": points[:, 1].tolist(), "z_um": points[:, 2].tolist(),
        "E_rms_V_m": part(e), "H_rms_A_m": part(h),
        "incident_sqrt_W": [pair(value) for value in incident],
        "basis_coefficients": [pair(value) for value in result["coefficients"]],
    }


def load_field_evidence(directory):
    """Read the operator's manifest and its retained columns from one directory."""
    from pathlib import Path
    from metaclaw_core import yaml_io
    directory = Path(directory).resolve(strict=True)
    manifest = yaml_io.read_yaml(directory/"manifest.yaml", max_bytes=256*1024)
    names = manifest.get("basis", {}).get("columns") if isinstance(manifest, dict) else None
    if not isinstance(names, list) or not names or not all(_identity(name) for name in names):
        raise ValueError("Field-overlay evidence does not list its retained basis columns")
    columns = []
    for name in names:
        path = (directory/name).resolve(strict=True)
        if path.parent != directory or path.suffix != ".npz" or path.stat().st_size > 64*1024*1024:
            raise ValueError("A field basis column is outside the evidence directory or too large")
        with np.load(path, allow_pickle=False) as data:
            columns.append({key: data[key] for key in (
                "E_rms_V_per_m", "H_rms_A_per_m", "incident_sqrt_W", "coordinates_m", "valid_mask", "frequency_Hz")})
    return manifest, columns
