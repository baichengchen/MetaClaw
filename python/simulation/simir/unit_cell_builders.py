"""Versioned canonical unit-cell kinds v2 (UC-002 proposal M1a/M1b, structural part).

Builders here produce SimIR documents through the existing ``DesignDocument``
from ``design_builders`` (imported, never modified: the v1 hollow cube stays
byte-identical for the UC-001 route). They never import PyAEDT, probe a license
or launch a solver.

Kinds and versions:
- ``hollow_cube_unit_cell`` v2: explicit ``port_offset_lambda``, ``deembed_lambda``,
  ``modes``, ``adapt_policy`` and ``modes_calculator`` keys; R1 and R2 enforced
  against a caller-declared ``r2_floor_db`` (no default floor: owner decision 3).
- ``pec_ground_anchor`` v1: bare PEC ground at two owner-declared offsets.
- ``grounded_slab_anchor`` v1: declared eps_r / tan delta / thickness slab on PEC.
- ``strip_grating_anchor`` v1: thin PEC strips over an air spacer above ground,
  rotation 0 or 90 deg.
- ``printed_square_patch`` v1: zero-thickness PEC square patch on a declared
  grounded laminate (patch size, pitch, laminate eps_r / tan delta / thickness).

No family, band or laminate default is presented as approved: every request
must declare them. Native execution of these kinds is blocked until the shared
registry (canonical_design.py) and the bound support-asset list
(design_campaign.py) are patched by the lead and owner decisions 1, 3, 5 and 7
plus a seat allocation exist.
"""
from __future__ import annotations

from collections.abc import Mapping
import math

from metaclaw_core.unit_cell import critic

from .design_builders import C0, DesignDocument, digest, number, sweep_points
from .validate import validate_simir

KIND_VERSIONS = {
    "hollow_cube_unit_cell": 2,
    "pec_ground_anchor": 1,
    "grounded_slab_anchor": 1,
    "strip_grating_anchor": 1,
    "printed_square_patch": 1,
}
ADAPT_POLICIES = ("single_f0", "band_edges_reAdapt", "multi_frequency")
MULTI_FREQUENCY_ADAPTIVE_STATIC_CHECK = {
    "status": "not_established",
    "note": "Whether HFSS 2024.2 Multi-Frequencies adaptive meshing lowers with Floquet ports has not been checked "
            "natively or statically in this lane; adapt_policy 'multi_frequency' is refused until the M1a static check "
            "and one native case record it.",
}
_COMMON_KEYS = {"frequency_ghz", "band_fraction", "sweep_points", "modes", "port_offset_lambda", "deembed_lambda",
                "adapt_policy", "modes_calculator_ghz", "r2_floor_db"}


class BuilderRefusal(ValueError):
    """The request was refused before SimIR emission (validation or critic)."""


def _keys(request, required, optional, kind):
    if not isinstance(request, Mapping):
        raise BuilderRefusal(f"{kind} request must be a mapping")
    missing = sorted(required - set(request))
    unknown = sorted(set(request) - required - optional)
    if missing or unknown:
        raise BuilderRefusal(f"{kind} requires {', '.join(sorted(required))}; optional {', '.join(sorted(optional))}"
                             + (f"; missing {', '.join(missing)}" if missing else "") + (f"; unknown {', '.join(unknown)}" if unknown else ""))


def _common(request, kind):
    """Shared sweep, port and adapt keys; returns (cfg, f, lam, band) with critic-visible numbers."""
    points = sweep_points(request.get("sweep_points", 9))
    f = number(request["frequency_ghz"], "frequency_ghz", 1, 300)
    band = number(request.get("band_fraction", 0.1), "band_fraction", 0.0, 0.5)
    modes = request.get("modes", 2)
    if type(modes) is not int or not 1 <= modes <= 6:
        raise BuilderRefusal("modes must be an integer from 1 to 6")
    offset = number(request["port_offset_lambda"], "port_offset_lambda", 0.05, 5)
    deembed = number(request.get("deembed_lambda", offset), "deembed_lambda", 0.0, 5)
    adapt = request.get("adapt_policy", "single_f0")
    if adapt not in ADAPT_POLICIES:
        raise BuilderRefusal("adapt_policy must be one of " + ", ".join(ADAPT_POLICIES))
    if adapt == "multi_frequency":
        raise BuilderRefusal("adapt_policy multi_frequency is refused: " + MULTI_FREQUENCY_ADAPTIVE_STATIC_CHECK["note"])
    calculator = number(request.get("modes_calculator_ghz", f * (1 + band)), "modes_calculator_ghz", 1, 400)
    floor = request.get("r2_floor_db")
    if floor is not None:
        floor = number(floor, "r2_floor_db", 1, 200)
    lam = C0 / (f * 1e9) * 1000
    cfg = {**request, "sweep_points": points, "band_fraction": band, "modes": modes, "port_offset_lambda": offset,
           "deembed_lambda": deembed, "adapt_policy": adapt, "modes_calculator_ghz": calculator, "r2_floor_db": floor}
    return cfg, f, lam, band


def _material(request, prefix=""):
    er = number(request[prefix + "eps_r"], prefix + "eps_r", 1, 100)
    loss = number(request[prefix + "loss_tangent"], prefix + "loss_tangent", 0, 1)
    name = request[prefix + "material_name"]
    if not isinstance(name, str) or not name.strip() or len(name) > 64 or any(ord(c) < 32 for c in name):
        raise BuilderRefusal(prefix + "material_name must be 1-64 printable characters")
    provenance = request.get(prefix + "provenance_class", None)
    if provenance not in ("declared", "datasheet", "measured"):
        raise BuilderRefusal(prefix + "provenance_class must be declared, datasheet or measured")
    return name.strip(), er, loss, provenance


def _critic_gate(kind, cfg, f, lam, band, pitch_mm, laminate=None):
    """R1, R2 (declared floor), R7 (Discrete) and R4 for laminates; hard violations refuse emission."""
    f_max = f * (1 + band)
    verdicts = critic.presolve_verdicts(pitch_x_mm=pitch_mm, pitch_y_mm=pitch_mm, port_offset_mm=cfg["port_offset_lambda"] * lam,
                                        f_max_ghz=f_max, sweep_type="Discrete", floor_db=cfg["r2_floor_db"],
                                        floor_source="request r2_floor_db" if cfg["r2_floor_db"] is not None else None,
                                        laminate=laminate, frequencies_ghz=[f * (1 - band)])
    if cfg["r2_floor_db"] is None:
        verdicts["R2"]["note"] = "no r2_floor_db declared (owner decision 3 unresolved); R2 recorded as not_evaluable, not enforced"
    violations = critic.hard_violations(verdicts)
    if violations:
        raise BuilderRefusal(f"{kind} refused by critic rule(s) {', '.join(violations)}: "
                             + " | ".join(verdicts[rule]["explanation"] for rule in violations))
    return verdicts


def _excitation(design, f, lam, cfg):
    design.excitations.append({"id": "P1", "kind": "floquet_port", "frame": "world", "frequency": {"value": f, "unit": "GHz"},
                               "polarization": "TE",
                               "waveform": {"location": "top", "modes": cfg["modes"], "renormalize": False,
                                            "port_offset": {"value": cfg["port_offset_lambda"] * lam, "unit": "mm"},
                                            "deembed_distance": {"value": cfg["deembed_lambda"] * lam, "unit": "mm"}}})


def _periodic(design):
    design.boundaries.append({"id": "periodic_xy", "kind": "periodic", "target": "domain",
                              "properties": {"axes": ["x", "y"], "phase_delay": "UseScanAngle",
                                             "phase_delay_param1": "0deg", "phase_delay_param2": "0deg"}})


def _finish(design, kind, cfg, f, band, refinements, verdicts, extra):
    doc = design.finish(f, (1 - band) * f, (1 + band) * f, refinements, points=cfg["sweep_points"])
    hints = doc["studies"][0]["solver_hints"]
    hints["unit_cell_v2"] = {"kind_version": KIND_VERSIONS[kind], "adapt_policy": cfg["adapt_policy"],
                             "modes_calculator": {"frequency_ghz": cfg["modes_calculator_ghz"], "theta_deg": 0.0, "phi_deg": 0.0},
                             "port_policy": {"port_offset_lambda": cfg["port_offset_lambda"], "deembed_lambda": cfg["deembed_lambda"],
                                             "modes": cfg["modes"], "r2_floor_db": cfg["r2_floor_db"]},
                             "sweep_type": "Discrete"}
    doc["metadata"]["canonical_design"]["kind_version"] = KIND_VERSIONS[kind]
    errors = validate_simir(doc)
    if errors:
        raise BuilderRefusal("Canonical design is invalid: " + "; ".join(errors))
    return {"request": cfg, "kind": kind, "kind_version": KIND_VERSIONS[kind], "simir": doc, "request_sha256": digest(cfg),
            "simir_sha256": digest(doc), "critic": verdicts, "sampling": {"kind": "Discrete", "points": cfg["sweep_points"],
                                                                          "start_ghz": (1 - band) * f, "stop_ghz": (1 + band) * f},
            "solver_execution_verified": False, "native_registration": "blocked: canonical_design.py registry and design_campaign.py "
            "support-asset patches pending (lead); owner decisions 1, 3, 5, 7 and a seat allocation required", **extra}


def build_hollow_cube_unit_cell_v2(request, *, created_at):
    """Hollow cube v2: same geometry family as v1, with explicit port policy and adapt keys."""
    kind = "hollow_cube_unit_cell"
    required = {"frequency_ghz", "edge_lambda", "void_lambda", "pitch_lambda", "material_name", "eps_r", "loss_tangent",
                "provenance_class", "port_offset_lambda"}
    _keys(request, required, _COMMON_KEYS, kind)
    cfg, f, lam, band = _common(request, kind)
    edge = number(request["edge_lambda"], "edge_lambda", .05, .9)
    void = number(request["void_lambda"], "void_lambda", .001, .89)
    pitch = number(request["pitch_lambda"], "pitch_lambda", .05, 2)
    if void >= edge or pitch < edge:
        raise BuilderRefusal("Require 0 < void_lambda < edge_lambda <= pitch_lambda")
    name, er, loss, provenance = _material(request)
    a, v, p = edge * lam, void * lam, pitch * lam
    wall = (a - v) / 2
    verdicts = _critic_gate(kind, cfg, f, lam, band, p)
    design = DesignDocument(cfg, "Ground-backed periodic hollow dielectric cube (kind v2: explicit port policy); explicit material "
                                 "assumptions; normal-incidence Floquet reflection", created_at=created_at, design_kind=kind)
    material = design.material(name, er, loss)
    slabs = [([0, 0, wall / 2], [a, a, wall]), ([0, 0, a - wall / 2], [a, a, wall]),
             ([-(a + v) / 4, 0, a / 2], [wall, a, v]), ([(a + v) / 4, 0, a / 2], [wall, a, v]),
             ([0, -(a + v) / 4, a / 2], [v, wall, v]), ([0, (a + v) / 4, a / 2], [v, wall, v])]
    refinements = []
    for i, (center, size) in enumerate(slabs):
        node = design.node(f"dielectric_wall_{i}", center, size, material=material)
        refinements.append({"id": f"mesh_wall_{i}", "target": node, "max_cell_size": {"value": min(size) / 2, "unit": "mm"}})
    design.node("ground", [0, 0, 0], [p, p], orientation="XY", pec=True)
    _periodic(design)
    _excitation(design, f, lam, cfg)
    return _finish(design, kind, cfg, f, band, refinements, verdicts,
                   {"dimensions": {"units": "mm", "wavelength_mm": lam, "edge_mm": a, "void_mm": v, "wall_mm": wall, "pitch_mm": p,
                                   "port_offset_mm": cfg["port_offset_lambda"] * lam, "deembed_mm": cfg["deembed_lambda"] * lam},
                    "material_provenance_class": provenance,
                    "assumptions": ["Declared constant dielectric properties with a declared provenance class.",
                                    "Ideal zero-thickness PEC backing at z=0; vacuum background and centered void.",
                                    "Infinite periodic XY array; normal incidence; Floquet modal reflection, not an isolated measurement."]})


def build_pec_ground_anchor(request, *, created_at):
    """Bare PEC ground under a Floquet port: expected R = -1 at the ground plane (proposal Q2)."""
    kind = "pec_ground_anchor"
    _keys(request, {"frequency_ghz", "pitch_lambda", "port_offset_lambda"}, _COMMON_KEYS, kind)
    cfg, f, lam, band = _common(request, kind)
    pitch = number(request["pitch_lambda"], "pitch_lambda", .05, 2)
    p = pitch * lam
    verdicts = _critic_gate(kind, cfg, f, lam, band, p)
    design = DesignDocument(cfg, "PEC ground anchor: known-answer R = -1 at the ground plane for de-embed sign and reference-plane "
                                 "qualification", created_at=created_at, design_kind=kind)
    design.node("ground", [0, 0, 0], [p, p], orientation="XY", pec=True)
    _periodic(design)
    _excitation(design, f, lam, cfg)
    expected = [{"frequency_ghz": round(f * (1 - band) + 2 * band * f * i / (cfg["sweep_points"] - 1), 12),
                 "expected_reflection_at_ground": [-1.0, 0.0]} for i in range(cfg["sweep_points"])]
    return _finish(design, kind, cfg, f, band, [], verdicts,
                   {"dimensions": {"units": "mm", "wavelength_mm": lam, "pitch_mm": p, "port_offset_mm": cfg["port_offset_lambda"] * lam,
                                   "deembed_mm": cfg["deembed_lambda"] * lam},
                    "expected": expected,
                    "sign_error_signature_deg": [(4.0 * 360.0 * cfg["deembed_lambda"] * ratio) % 360.0 for ratio in (1 - band, 1.0, 1 + band)],
                    "assumptions": ["Ideal zero-thickness PEC ground; vacuum above; infinite periodic XY array; normal incidence."]})


def build_grounded_slab_anchor(request, *, created_at):
    """Declared dielectric slab on PEC: compared with Z_in = j eta tan(beta h) (proposal Q3)."""
    kind = "grounded_slab_anchor"
    required = {"frequency_ghz", "pitch_lambda", "port_offset_lambda", "thickness_mm", "material_name", "eps_r", "loss_tangent",
                "provenance_class"}
    _keys(request, required, _COMMON_KEYS, kind)
    cfg, f, lam, band = _common(request, kind)
    pitch = number(request["pitch_lambda"], "pitch_lambda", .05, 2)
    h = number(request["thickness_mm"], "thickness_mm", 1e-3, 100)
    name, er, loss, provenance = _material(request)
    p = pitch * lam
    verdicts = _critic_gate(kind, cfg, f, lam, band, p, laminate=(h, er))
    design = DesignDocument(cfg, "Grounded dielectric slab anchor: closed-form reflection reference for interpretation qualification",
                            created_at=created_at, design_kind=kind)
    material = design.material(name, er, loss)
    slab = design.node("slab", [0, 0, h / 2], [p, p, h], material=material)
    design.node("ground", [0, 0, 0], [p, p], orientation="XY", pec=True)
    _periodic(design)
    _excitation(design, f, lam, cfg)
    refinements = [{"id": "mesh_slab", "target": slab, "max_cell_size": {"value": min(h, lam / math.sqrt(er) / 6) / 2, "unit": "mm"}}]
    return _finish(design, kind, cfg, f, band, refinements, verdicts,
                   {"dimensions": {"units": "mm", "wavelength_mm": lam, "pitch_mm": p, "thickness_mm": h,
                                   "port_offset_mm": cfg["port_offset_lambda"] * lam, "deembed_mm": cfg["deembed_lambda"] * lam},
                    "material_provenance_class": provenance,
                    "assumptions": ["Declared eps_r and loss tangent with a declared provenance class; ideal PEC backing; "
                                    "normal incidence; reference at the slab top when deembed_lambda reaches it."]})


def build_strip_grating_anchor(request, *, created_at):
    """Thin PEC strips over an air spacer above ground at rotation 0 or 90 deg (proposal Q4 mode-identity anchor)."""
    kind = "strip_grating_anchor"
    required = {"frequency_ghz", "pitch_lambda", "strip_width_lambda", "spacer_lambda", "rotation_deg", "port_offset_lambda"}
    _keys(request, required, _COMMON_KEYS, kind)
    cfg, f, lam, band = _common(request, kind)
    pitch = number(request["pitch_lambda"], "pitch_lambda", .05, 2)
    width = number(request["strip_width_lambda"], "strip_width_lambda", .001, 1.99)
    spacer = number(request["spacer_lambda"], "spacer_lambda", .01, 2)
    rotation = request["rotation_deg"]
    if rotation not in (0, 90):
        raise BuilderRefusal("rotation_deg must be 0 or 90 (45 deg is deferred until a non-C4 family is admitted)")
    if width >= pitch:
        raise BuilderRefusal("strip_width_lambda must be smaller than pitch_lambda")
    p, w, h = pitch * lam, width * lam, spacer * lam
    if cfg["port_offset_lambda"] * lam <= h:
        raise BuilderRefusal("port_offset_lambda must place the port above the strip plane")
    verdicts = _critic_gate(kind, cfg, f, lam, band, p)
    design = DesignDocument(cfg, f"Anisotropic strip-grating anchor at rotation {rotation} deg: identifies which native mode is "
                                 "x-polarized", created_at=created_at, design_kind=kind)
    size = [w, p] if rotation == 0 else [p, w]
    design.node("strip", [0, 0, h], size, orientation="XY", pec=True)
    design.node("ground", [0, 0, 0], [p, p], orientation="XY", pec=True)
    _periodic(design)
    _excitation(design, f, lam, cfg)
    return _finish(design, kind, cfg, f, band, [], verdicts,
                   {"dimensions": {"units": "mm", "wavelength_mm": lam, "pitch_mm": p, "strip_width_mm": w, "spacer_mm": h,
                                   "rotation_deg": rotation, "port_offset_mm": cfg["port_offset_lambda"] * lam,
                                   "deembed_mm": cfg["deembed_lambda"] * lam},
                    "strip_axis": "y" if rotation == 0 else "x",
                    "assumptions": ["Zero-thickness PEC strips in vacuum over a PEC ground; normal incidence; the E-parallel "
                                    "polarization sees an inductive grid (Luukkonen et al. 2008)."]})


def build_printed_square_patch(request, *, created_at):
    """Zero-thickness PEC square patch on a declared grounded laminate (proposal M1b; family is owner decision 1)."""
    kind = "printed_square_patch"
    required = {"frequency_ghz", "patch_mm", "pitch_mm", "laminate_material_name", "laminate_eps_r", "laminate_loss_tangent",
                "laminate_thickness_mm", "laminate_provenance_class", "port_offset_lambda"}
    _keys(request, required, _COMMON_KEYS, kind)
    cfg, f, lam, band = _common(request, kind)
    patch = number(request["patch_mm"], "patch_mm", 1e-3, 1e3)
    p = number(request["pitch_mm"], "pitch_mm", 1e-3, 1e3)
    h = number(request["laminate_thickness_mm"], "laminate_thickness_mm", 1e-3, 100)
    if patch >= p:
        raise BuilderRefusal("patch_mm must be smaller than pitch_mm")
    name, er, loss, provenance = _material(request, "laminate_")
    verdicts = _critic_gate(kind, cfg, f, lam, band, p, laminate=(h, er))
    design = DesignDocument(cfg, "Printed square patch on a declared grounded laminate (family, band and laminate declared by the "
                                 "request; none approved by default)", created_at=created_at, design_kind=kind)
    material = design.material(name, er, loss)
    laminate = design.node("laminate", [0, 0, h / 2], [p, p, h], material=material)
    design.node("patch", [0, 0, h], [patch, patch], orientation="XY", pec=True)
    design.node("ground", [0, 0, 0], [p, p], orientation="XY", pec=True)
    _periodic(design)
    _excitation(design, f, lam, cfg)
    refinements = [{"id": "mesh_laminate", "target": laminate, "max_cell_size": {"value": min(h, lam / math.sqrt(er) / 6) / 2, "unit": "mm"}},
                   {"id": "mesh_patch", "target": "patch", "max_cell_size": {"value": patch / 8, "unit": "mm"}}]
    return _finish(design, kind, cfg, f, band, refinements, verdicts,
                   {"dimensions": {"units": "mm", "wavelength_mm": lam, "patch_mm": patch, "pitch_mm": p, "laminate_thickness_mm": h,
                                   "port_offset_mm": cfg["port_offset_lambda"] * lam, "deembed_mm": cfg["deembed_lambda"] * lam},
                    "material_provenance_class": provenance,
                    "assumptions": ["Zero-thickness PEC patch and ground; declared laminate constants with a declared provenance "
                                    "class; no copper roughness or thickness; infinite periodic array at normal incidence."]})


BUILDERS = {
    ("hollow_cube_unit_cell", 2): build_hollow_cube_unit_cell_v2,
    ("pec_ground_anchor", 1): build_pec_ground_anchor,
    ("grounded_slab_anchor", 1): build_grounded_slab_anchor,
    ("strip_grating_anchor", 1): build_strip_grating_anchor,
    ("printed_square_patch", 1): build_printed_square_patch,
}


def build(kind, kind_version, request, *, created_at):
    """Dispatch by (kind, version); unknown pairs are refused (never silently defaulted)."""
    builder = BUILDERS.get((kind, kind_version))
    if builder is None:
        raise BuilderRefusal(f"unknown canonical unit-cell kind/version {kind}/{kind_version}")
    return builder(request, created_at=created_at)


def structural_audit(document):
    """Pre-solve structural audit of a v2 SimIR against the aedt_templates hfss_periodic_floquet obligations.

    Reuses the recipe's ``requires`` list when ``metaclaw_solvers.aedt_templates.policy`` imports; otherwise
    the same six obligations are checked from a local copy and the source is reported.
    """
    try:
        from metaclaw_solvers.aedt_templates.policy import RECIPES
        requires = list(RECIPES["hfss_periodic_floquet"]["requires"])
        source = "metaclaw_solvers.aedt_templates.policy:RECIPES['hfss_periodic_floquet']"
    except Exception:  # noqa: BLE001 - optional reuse; the fallback lists the same obligations
        requires = ["unit_cell_geometry", "lattice_vectors", "periodic_pairing", "materials", "floquet_planes", "mode_roster",
                    "incidence_angles_and_polarization", "frequency_band", "reference_planes", "field_storage"]
        source = "local copy of the hfss_periodic_floquet obligations"
    nodes = document.get("nodes", [])
    boundaries = document.get("boundaries", [])
    excitations = [e for e in document.get("excitations", []) if e.get("kind") == "floquet_port"]
    periodic = [b for b in boundaries if b.get("kind") == "periodic"]
    study = (document.get("studies") or [{}])[0]
    hints = study.get("solver_hints", {})
    waveform = excitations[0].get("waveform", {}) if excitations else {}
    checks = {
        "unit_cell_geometry": bool(nodes),
        "lattice_vectors": bool(periodic) and set(periodic[0].get("properties", {}).get("axes", [])) == {"x", "y"}
        and any(n.get("id") == "ground" for n in nodes),
        "periodic_pairing": bool(periodic) and periodic[0].get("target") == "domain",
        "materials": bool(document.get("materials")) or all(n.get("geometry", {}).get("kind") == "plane" for n in nodes),
        "floquet_planes": len(excitations) == 1 and waveform.get("location") == "top",
        "mode_roster": isinstance(waveform.get("modes"), int) and waveform.get("modes", 0) >= 1,
        "incidence_angles_and_polarization": bool(periodic) and periodic[0].get("properties", {}).get("phase_delay") == "UseScanAngle"
        and excitations[0].get("polarization") in ("TE", "TM") if excitations else False,
        "frequency_band": bool(study.get("sweeps")) and study["sweeps"][0].get("sweep_type") == "Discrete",
        "reference_planes": "deembed_distance" in waveform and "port_offset" in waveform,
        "field_storage": "unit_cell_v2" in hints,
    }
    missing = [name for name in requires if not checks.get(name, False)]
    return {"schema": "metaclaw.unit-cell-structural-audit/1", "source": source, "requires": requires, "checks": checks,
            "missing": missing, "passed": not missing,
            "note": "structural obligations only; not a native, convergence or interpretation claim"}


__all__ = ["ADAPT_POLICIES", "BUILDERS", "BuilderRefusal", "KIND_VERSIONS", "MULTI_FREQUENCY_ADAPTIVE_STATIC_CHECK", "build",
           "build_grounded_slab_anchor", "build_hollow_cube_unit_cell_v2", "build_pec_ground_anchor", "build_printed_square_patch",
           "build_strip_grating_anchor", "structural_audit"]
