"""Exact source-sheet terminal flux and charge from retained unit-flux currents.

This is postprocessing, not an EM solve or scientific qualification. Positive
terminal currents point along material +u. Outward source-region flux is
therefore -I_left at u=-1 mm and +I_right at u=+1 mm. For exp(+jwt),
Q_t=-sum_n(B_tn*c_n)/(j*omega), so outward_flux+j*omega*Q_source=0.
Only physical conductor/source coefficients c participate; d/m are corrections.
"""
from __future__ import annotations

import numpy as np


SCHEMA = "metaclaw.flexible-surface-port-diagnostics/1"
FORMULATION = "contacted_direct_sheet_correction_efie_pmchwt_unit_flux_rwg_v2"
RELATIVE_IDENTITY_TOLERANCE = 1e-12
ABSOLUTE_IDENTITY_TOLERANCE_A = 1e-14


def _pair(value):
    return [float(np.real(value)), float(np.imag(value))]


def _integer_array(value, shape, label):
    array = np.asarray(value)
    if array.shape != shape or array.dtype.kind not in "iu":
        raise ValueError(f"invalid {label}")
    return array


def surface_port_diagnostics(result) -> dict:
    """Return SI peak-phasor terminal/source diagnostics without modifying result."""
    mesh, basis, diagnostics = result.mesh, result.basis, result.diagnostics
    frequency = diagnostics.get("frequency_hz")
    q = diagnostics.get("curvature_m_inv")
    if (diagnostics.get("formulation") != FORMULATION
            or diagnostics.get("phasor_time_convention") != "exp(+jwt)"
            or diagnostics.get("phasor_amplitude_convention") != "peak"
            or type(frequency) not in (int, float) or frequency != 2.4e9
            or type(q) not in (int, float) or not np.isfinite(q) or abs(q) > 40):
        raise ValueError("port diagnostics require the fixed printed physical convention")
    triangles = np.asarray(basis.triangles)
    vertices = np.asarray(basis.vertices_m)
    nt, nv, nb = len(triangles), len(vertices), basis.count
    triangles = _integer_array(triangles, (nt, 3), "triangles")
    if (vertices.shape != (nv, 3) or not np.isfinite(vertices).all()
            or np.any(triangles < 0) or np.any(triangles >= nv)
            or not np.array_equal(mesh.vertices_m, vertices)
            or not np.array_equal(mesh.triangles, triangles)):
        raise ValueError("port geometry and basis disagree")
    uv = np.asarray(mesh.material_uv_m)
    if uv.shape != (nv, 2) or not np.isfinite(uv).all():
        raise ValueError("invalid material coordinates")
    interfaces = _integer_array(mesh.interface_ids, (nt,), "interfaces")
    regions = _integer_array(mesh.metal_region_ids, (nt,), "physical regions")
    source = np.asarray(result.source_face_mask)
    uv_faces = uv[triangles]
    expected_source = ((interfaces == 0)
                       & np.all(np.abs(uv_faces) <= .001+1e-14, axis=(1, 2)))
    if (source.shape != (nt,) or source.dtype != np.bool_
            or not source.any() or not np.array_equal(source, expected_source)):
        raise ValueError("source mask differs from the physical 2 mm square")
    supports = _integer_array(basis.basis_triangles, (nb, 2), "basis supports")
    edges = _integer_array(basis.basis_edges, (nb, 2), "basis edges")
    local_basis = _integer_array(basis.triangle_basis, (nt, 3), "local basis")
    signs = np.asarray(basis.triangle_signs)
    if (np.any(supports < 0) or np.any(supports >= nt)
            or np.any(edges < 0) or np.any(edges >= nv)
            or np.any(local_basis < 0) or np.any(local_basis >= nb)
            or signs.shape != (nt, 3) or not np.isin(signs, (-1., 1.)).all()):
        raise ValueError("invalid closed unit-flux basis incidence")
    # Verify edge/support orientation rather than allowing one wrong sign to
    # cancel itself in both the reported flux and continuity-derived charge.
    for t in range(nt):
        for opposite in range(3):
            n = local_basis[t, opposite]
            expected_edge = np.sort(np.delete(triangles[t], opposite))
            if (not np.array_equal(edges[n], expected_edge)
                    or supports[n, 0 if signs[t, opposite] == 1 else 1] != t):
                raise ValueError("unit-flux edge orientation differs from its support")
    physical = (regions != 0) | source
    selected = np.asarray(result.conductor_basis_indices)
    expected_selected = np.flatnonzero(np.all(physical[supports], axis=1))
    if (selected.dtype.kind not in "iu" or selected.ndim != 1
            or not np.array_equal(selected, expected_selected)):
        raise ValueError("physical current indices differ from the conductor/source sheet")
    c = np.asarray(result.coefficients_c_a, dtype=np.complex128)
    if c.shape != selected.shape or not np.isfinite(c).all():
        raise ValueError("invalid physical source coefficients")
    full_c = np.zeros(nb, dtype=np.complex128)
    full_c[selected] = c
    local_flux = full_c[local_basis]*signs
    divergence_integral = np.sum(local_flux, axis=1)
    omega = 2*np.pi*frequency
    charges = -divergence_integral/(1j*omega)
    source_charge = np.sum(charges[source])

    boundary = {name: [] for name in ("left", "right", "lateral")}
    terminal_vertices = {"left": set(), "right": set()}
    for n, (plus, minus) in enumerate(supports):
        if source[plus] == source[minus]:
            continue
        flux = full_c[n]*(1 if source[plus] else -1)
        material_edge = uv[edges[n]]
        name = ("left" if np.all(np.abs(material_edge[:, 0]+.001) <= 1e-14) else
                "right" if np.all(np.abs(material_edge[:, 0]-.001) <= 1e-14) else "lateral")
        if name == "lateral" and not np.all(np.abs(np.abs(material_edge[:, 1])-.001) <= 1e-14):
            raise ValueError("source boundary is not the declared square")
        boundary[name].append((int(n), flux))
        if name != "lateral":
            terminal_vertices[name].update(map(int, edges[n]))
    for name, location in (("left", -.001), ("right", .001)):
        selected_edges = [edges[n] for n, _ in boundary[name]]
        if not selected_edges:
            raise ValueError("source terminal has no boundary edges")
        material_edges = uv[np.asarray(selected_edges)]
        lengths = np.abs(material_edges[:, 1, 1]-material_edges[:, 0, 1])
        if abs(lengths.sum()-.002) > 1e-14 or not np.all(np.abs(material_edges[:, :, 0]-location) <= 1e-14):
            raise ValueError("source terminal does not cover the full physical width")
    outward = {name: sum((value for _, value in entries), 0j) for name, entries in boundary.items()}
    if outward["lateral"] != 0 or any(value != 0 for _, value in boundary["lateral"]):
        raise ValueError("physical current flows off the source's lateral boundary")
    left_center, right_center = [vertices[sorted(terminal_vertices[name])].mean(axis=0) for name in ("left", "right")]
    tangent = (right_center-left_center)/.002
    source_triangles = vertices[triangles[source]]
    cross = np.cross(source_triangles[:, 1]-source_triangles[:, 0], source_triangles[:, 2]-source_triangles[:, 0])
    area = .5*np.linalg.norm(cross, axis=1)
    if abs(np.linalg.norm(tangent)-1) > 1e-12 or abs(area.sum()-4e-6) > 4e-18:
        raise ValueError("source sheet no longer has its rigid physical size")
    # Exact integral of each affine unit-flux basis: the triangle area cancels.
    integral_j = .5*np.sum(local_flux[source, :, None]
        *(source_triangles.mean(axis=1)[:, None, :]-source_triangles), axis=(0, 1))
    work_current = np.dot(integral_j, tangent)/.002
    recorded_work = complex(result.port_current_a)
    if not np.isfinite(recorded_work):
        raise ValueError("invalid recorded work current")
    scale = max(abs(recorded_work), sum(abs(value) for entries in boundary.values() for _, value in entries),
                omega*float(np.sum(np.abs(charges[source]))))
    tolerance = ABSOLUTE_IDENTITY_TOLERANCE_A+RELATIVE_IDENTITY_TOLERANCE*scale
    defect = outward["left"]+outward["right"]+outward["lateral"]+1j*omega*source_charge
    work_defect = work_current-recorded_work
    if abs(defect) > tolerance or abs(work_defect) > tolerance or omega*abs(charges.sum()) > tolerance:
        raise ValueError("retained source currents fail work/charge continuity")
    return {"schema": SCHEMA, "formulation": FORMULATION, "frequency_hz": frequency,
        "curvature_m_inv": q, "phasor_convention": "exp(+jwt);peak",
        "current_family": "physical_conductor_source_c_only", "terminal_direction": "+material_u",
        "source_region_outward_conormals": {"left": "-material_u", "right": "+material_u"},
        "left_outward_current_a": _pair(outward["left"]), "right_outward_current_a": _pair(outward["right"]),
        "left_plus_u_current_a": _pair(-outward["left"]), "right_plus_u_current_a": _pair(outward["right"]),
        "lateral_outward_current_a": _pair(outward["lateral"]),
        "source_charge_c": _pair(source_charge), "whole_physical_sheet_charge_c": _pair(charges.sum()),
        "source_triangle_ids": np.flatnonzero(source).tolist(),
        "source_triangle_charges_c": np.c_[charges[source].real, charges[source].imag].tolist(),
        "terminal_basis_indices": {name: [n for n, _ in boundary[name]] for name in ("left", "right")},
        "work_current_a": _pair(work_current), "recorded_work_current_a": _pair(recorded_work),
        "continuity_defect_a": _pair(defect), "work_current_defect_a": _pair(work_defect),
        "identity_scale_a": scale, "identity_absolute_tolerance_a": ABSOLUTE_IDENTITY_TOLERANCE_A,
        "identity_relative_tolerance": RELATIVE_IDENTITY_TOLERANCE,
        "continuity_passed": True, "work_current_identity_passed": True,
        "scientific_qualification": False}


def compare_surface_port_diagnostics(candidate, reference) -> dict:
    """Report refinement changes; no new antenna convergence gate is inferred."""
    actual, expected = surface_port_diagnostics(candidate), surface_port_diagnostics(reference)
    if actual["curvature_m_inv"] != expected["curvature_m_inv"]:
        raise ValueError("terminal comparison requires the same curvature")
    keys = ("left_plus_u_current_a", "right_plus_u_current_a", "work_current_a")
    scale = max(abs(complex(*expected[key])) for key in keys)
    if not np.isfinite(scale) or scale <= 0:
        raise ValueError("reference terminal current scale is unresolved")
    errors = {key.replace("_a", "_relative_change"): abs(complex(*actual[key])-complex(*expected[key]))/scale for key in keys}
    errors["source_charge_equivalent_current_relative_change"] = (
        2*np.pi*actual["frequency_hz"]*abs(complex(*actual["source_charge_c"])-complex(*expected["source_charge_c"])))/scale
    return {"schema": "metaclaw.flexible-surface-port-comparison/1", "candidate": actual,
        "reference": expected, "reference_current_scale_a": scale, "errors": errors,
        "normalization": "max absolute reference left/right/work peak current", "scientific_qualification": False}


def _family_inputs(campaign):
    """Validate the completed 31+31 inventory before any retained-current load."""
    if (not isinstance(campaign, dict)
            or campaign.get("schema") != "metaclaw.flexible-surface-numerical-campaign/1"
            or campaign.get("numerical_execution_completed") is not True
            or campaign.get("errors") != []
            or campaign.get("scheduling_result", {}).get("undispatched_jobs") != []
            or campaign.get("scheduling_result", {}).get("drained_after_worker_failure") is not False):
        raise ValueError("terminal report requires a completed, successful family campaign")
    rows = campaign.get("records")
    if not isinstance(rows, list) or len(rows) != 62 or any(not isinstance(row, dict) for row in rows):
        raise ValueError("terminal report requires exactly 31 candidate/reference pairs")
    selected = {}
    paths = set()
    from pathlib import Path
    for row in rows:
        kind, index, path = row.get("kind"), row.get("index"), row.get("receipt")
        if (kind not in ("candidate", "reference") or type(index) is not int or not 0 <= index <= 30
                or not isinstance(path, str) or not path or (kind, index) in selected):
            raise ValueError("terminal report has invalid or duplicate state records")
        resolved = Path(path).resolve()
        if resolved in paths:
            raise ValueError("terminal report cannot reuse one receipt as two solved states")
        paths.add(resolved)
        selected[kind, index] = resolved
    return selected


def report_surface_port_family(campaign_path, output_path) -> dict:
    """Read all 31 existing pairs once and append a standalone terminal report.

    No calls to EM or field routines, no current/receipt modifications, and no
    promotion of scientific qualification. The original arrays remain at their
    recorded paths; callers retain those immutable campaign artifacts separately.
    """
    from datetime import datetime, timezone
    import json
    import os
    from pathlib import Path
    from .surface_io import load_surface_solution
    campaign_path, output_path = Path(campaign_path).resolve(), Path(output_path).resolve()
    if output_path.exists():
        raise ValueError("terminal report refuses to overwrite existing evidence")
    campaign = json.loads(campaign_path.read_text(encoding="utf-8"))
    selected = _family_inputs(campaign)
    rows = []
    for index in range(31):
        q = 40*(index-15)/15
        candidate_path, reference_path = selected["candidate", index], selected["reference", index]
        results, provenance = [], []
        for path in (candidate_path, reference_path):
            original = json.loads(path.read_text(encoding="utf-8"))
            result = load_surface_solution(path)  # points_m=None: no field reconstruction.
            if result.diagnostics.get("curvature_m_inv") != q:
                raise ValueError("terminal source receipt differs from its canonical state")
            arrays = (path.parent/original["arrays_file"]).resolve()
            provenance.append({"receipt": str(path), "arrays": str(arrays),
                "recorded_at": original["recorded_at"], "original_total_s": original["diagnostics"]["total_s"],
                "triangle_count": len(result.basis.triangles)})
            results.append(result)
        rows.append({"index": index, "curvature_m_inv": q, "inputs": provenance,
                     **compare_surface_port_diagnostics(*results)})
    report = {"schema": "metaclaw.flexible-surface-port-family/1",
        "recorded_at": datetime.now(timezone.utc).isoformat(timespec="milliseconds"),
        "campaign": str(campaign_path), "campaign_recorded_at": campaign.get("recorded_at"),
        "states": rows, "new_electromagnetic_solves": 0, "new_field_reconstructions": 0,
        "scientific_qualification": False, "original_receipts_modified": False}
    encoded = json.dumps(report, indent=2, allow_nan=False)+"\n"
    # This is an append-only offline report, not a runtime frame manifest.
    # A failure never publishes a success file; exclusive creation guards reuse.
    with output_path.open("x", encoding="utf-8") as handle:
        handle.write(encoded)
        handle.flush()
        os.fsync(handle.fileno())
    return report


def main():
    import argparse
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--campaign", required=True)
    parser.add_argument("--output", required=True)
    args = parser.parse_args()
    report_surface_port_family(args.campaign, args.output)


if __name__ == "__main__":
    main()
