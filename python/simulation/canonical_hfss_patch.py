"""Canonical edge-fed patch to ordinary procedural HFSS SimIR; no native calls.

Uses the existing four-box/lumped-port construction and shared owned project
preparation. The canonical AirDomain is realized once by the existing explicit
padding radiation-region helper, rather than as a body plus a second air region.
"""
from __future__ import annotations

from copy import deepcopy
import math
from typing import Any, Mapping

from metaclaw_core.canonical_patch import (
    ASSUMPTIONS, describe_rectangular_patch, request_from_canonical,
)
from . import canonical_hfss_projection as core


OPTIONS_SCHEMA = "metaclaw.canonical-hfss-patch-options/1"
PROJECTION_SCHEMA = "metaclaw.canonical-hfss-patch-projection/1"
NUMERIC_KEYS = {"max_delta_s", "minimum_passes", "minimum_converged_passes", "maximum_passes", "percent_refinement", "basis_order"}
OPTION_KEYS = {"schema", "adaptive_study_id", "sweep_study_id", "setup_name", "sweep_name", "renormalize", "deembed", "conductor_model", "numerics"}
CONDUCTOR_MODEL = "finite_conductivity_surface_current"


def require(ok, message):
    if not ok:
        raise ValueError(message)


def default_options():
    return {"schema": OPTIONS_SCHEMA, "adaptive_study_id": "AdaptiveStudy", "sweep_study_id": "SweepStudy",
            "setup_name": "Setup1", "sweep_name": "Sweep1", "renormalize": True, "deembed": False,
            "conductor_model": CONDUCTOR_MODEL,
            "numerics": {"max_delta_s": .01, "minimum_passes": 2, "minimum_converged_passes": 2,
                         "maximum_passes": 12, "percent_refinement": 30, "basis_order": 1}}


def _options(options, model):
    require(isinstance(options, Mapping) and set(options) == OPTION_KEYS and options["schema"] == OPTIONS_SCHEMA,
            "Closed versioned HFSS patch options required")
    require(options["adaptive_study_id"] == "AdaptiveStudy" and options["sweep_study_id"] == "SweepStudy",
            "Patch options must bind the actual canonical studies")
    for name in ("setup_name", "sweep_name"):
        require(isinstance(options[name], str) and core._ID_PATTERN.fullmatch(options[name]), "Invalid native setup/sweep name")
    require(options["renormalize"] is True and options["deembed"] is False,
            "Patch port requires its explicit renormalized50ohm reference with deembedding disabled")
    require(options["conductor_model"] == CONDUCTOR_MODEL,
            "Only the explicit pinned finite-conductivity surface-current representation is admitted")
    numerics = options["numerics"]
    require(isinstance(numerics, Mapping) and set(numerics) == NUMERIC_KEYS, "Complete closed patch numerical definitions required")
    require(all(type(v) in (int, float) and math.isfinite(v) for v in numerics.values()), "Finite native numerical definitions required")
    require(0 < numerics["max_delta_s"] <= .1 and 1 <= numerics["minimum_passes"] <= numerics["maximum_passes"] <= 50
            and 1 <= numerics["minimum_converged_passes"] <= numerics["maximum_passes"]
            and 1 <= numerics["percent_refinement"] <= 100 and numerics["basis_order"] in (1, 2), "Unsupported patch numerical definitions")
    require(all(type(numerics[k]) is int for k in NUMERIC_KEYS - {"max_delta_s"}), "Native pass/refinement/order definitions must be integers")
    adaptive = next(s for s in model["studies"] if s["id"] == "AdaptiveStudy")
    require(adaptive["mesh"]["adaptivePasses"] == numerics["maximum_passes"]
            and adaptive["mesh"]["convergenceDelta"] == numerics["max_delta_s"], "Canonical mesh definitions conflict with native options")


def project_patch_canonical(model: Mapping[str, Any], options: Mapping[str, Any]) -> dict[str, Any]:
    core.validate_canonical_v1(model, capability_checks=False)
    p = request_from_canonical(model)
    _options(options, model)
    facts = describe_rectangular_patch(model)
    geometry = facts["geometry"]
    physical, air = geometry["bounds_mm"], geometry["air_region"]["bounds_mm"]
    expected_air = [physical[i] - p["air_padding_mm"] for i in range(3)] + [physical[i + 3] + p["air_padding_mm"] for i in range(3)]
    require(all(math.isclose(a, b, rel_tol=1e-13, abs_tol=1e-12) for a, b in zip(air, expected_air)),
            "Canonical AirDomain does not equal physical union plus explicit padding")
    canonical_nodes = {g["id"]: g for g in model["geometry"]}
    frames = [{"id": "world", "parent": None, "transform": {"translation": [0., 0., 0.], "rotation": {"kind": "euler_xyz", "value": [0., 0., 0.]}, "scale": [1., 1., 1.]}}]
    nodes = []
    for solid in geometry["solids"]:
        node = canonical_nodes[solid["name"]]
        center = [core._value(model, v) for v in node["transforms"][0]["vector"]]
        size = [core._value(model, v) for v in node["definition"]["size"]]
        frame = "frame_" + node["id"]
        frames.append({"id": frame, "parent": "world", "transform": {"translation": center, "rotation": {"kind": "euler_xyz", "value": [0., 0., 0.]}, "scale": [1., 1., 1.]}})
        nodes.append({"id": node["id"], "label": node["id"], "kind": "object", "frame": frame,
                      "geometry": {"kind": "box", "parameters": {"size": size}}, "material_slots": [{"slot": "body", "material_id": node["materialId"]}], "semantic_tags": [solid["role"]]})
    port = geometry["port"]
    source, = model["excitations"]
    sheet = canonical_nodes[source["sheetGeometryId"]]
    center = [core._value(model, v) for v in sheet["transforms"][1]["vector"]]
    width, height = [core._value(model, v) for v in sheet["definition"]["size"]]
    frames.append({"id": "frame_P1Sheet", "parent": "world", "transform": {"translation": center, "rotation": {"kind": "euler_xyz", "value": [0., 0., 0.]}, "scale": [1., 1., 1.]}})
    nodes.append({"id": source["sheetGeometryId"], "label": source["sheetGeometryId"], "kind": "fixture", "frame": "frame_P1Sheet",
                  "geometry": {"kind": "plane", "parameters": {"orientation": "ZX", "size": [height, width]}}, "material_slots": [], "semantic_tags": ["lumped_port_sheet"]})
    # The procedural helper's ZX size order is (Z,X), independently checked
    # against the canonical XY sheet's admitted +90deg rotation about X.
    material_policy = {"representation": CONDUCTOR_MODEL, "finite_conductivity_retained": True,
                       "perfect_electric_conductor": False, "metal_solve_inside": False,
                       "substrate_solve_inside": True, "native_policy": "pyaedt_1_0_1_is_conductor_sigma_greater_than_or_equal_100000"}
    projection = {"schema": PROJECTION_SCHEMA, "canonical_study_ids": ["AdaptiveStudy", "SweepStudy"],
                  "canonical_domain_id": "AirDomain", "native_domain_realization": "single_existing_explicit_padding_open_region",
                  "canonical_domain_bounds_mm": list(air), "padding_mm": p["air_padding_mm"],
                  "native_domain_material": {"material_id": "Air", "native_name": "air",
                                             "binding": "source_bound_project_material_definition",
                                             "canonical_properties": deepcopy(facts["materials"]["air"]),
                                             "independent_native_constitutive_readback_required": True},
                  "source_object_names": {s["name"]: s["name"] for s in geometry["solids"]},
                  "source_port_sheet": "P1Sheet", "native_air_region_name": "read_from_open_region_boundaries_receipt",
                  "material_policy": material_policy, "adapter_options": deepcopy(dict(options)), "launch_authorized": False}
    adaptive = next(s for s in model["studies"] if s["id"] == "AdaptiveStudy")
    sweep = next(s for s in model["studies"] if s["id"] == "SweepStudy")
    f = core._value(model, adaptive["frequencies"]["value"])
    fs = sweep["frequencies"]
    excitations = [{"id": source["id"], "kind": "lumped_port", "frame": "world", "target_node": source["sheetGeometryId"],
                    "frequency": {"value": f, "unit": "GHz"}, "power": {"value": port["power_w"], "unit": "W"}, "modal_contract": {"phase": {"value": port["phase_deg"], "unit": "deg"}},
                    "waveform": {"impedance": {"value": port["reference_impedance_ohm"], "unit": "ohm"}, "renormalize": port["renormalize"], "deembed": port["deembed"],
                                 "integration_line": {"start": port["integration_line_mm"][0], "end": port["integration_line_mm"][1]}, "signal_node": port["signal"], "reference_node": port["reference"]}}]
    targets = [s["name"] for s in geometry["solids"]]
    mesh_length = core._value(model, adaptive["mesh"]["maxElementSize"]["value"])
    local = [{"id": "mesh_" + name, "target": name, "inside_selection": name == "substrate",
              "max_cell_size": {"value": min(mesh_length, min(core._value(model, v) for v in canonical_nodes[name]["definition"]["size"]) / 2), "unit": "mm"}}
             for name in targets]
    projection["mesh_definition_policy"] = {"rule": "minimum of canonical maximum length and each actual box minimum dimension/2",
                                           "definitions_only": True, "mesh_generated": False,
                                           "per_object_mm": {r["target"]: r["max_cell_size"]["value"] for r in local}}
    materials = [core._material_to_simir(model, m) for m in model["materials"]]
    # The existing region helper uses this exact native name. Keep the full
    # canonical exterior definition so its owner can construct and independently
    # read the project material even though AirDomain is lowered by the boundary.
    next(m for m in materials if m["id"] == "Air")["backend_names"]["hfss"] = "air"
    simir = {"schema": {"name": "metaclaw.simir", "version": "0.1"},
             "metadata": {"id": model["id"], "created_at": core.DETERMINISTIC_CREATED_AT,
                          "intent": {"task_type": "custom", "summary": "Canonical analytical rectangular-patch seed; unsolved project preparation", "audience": "engineer", "metrics": ["s_parameters"]},
                          "source_refs": [{"id": "source_canonical_projection", "kind": "generated", "label": "Canonical rectangular-patch projection; retained section5 initializer equations"}],
                          "procedural_generation": {"category": "antenna-radiation", "family": "printed_patch", "version": PROJECTION_SCHEMA, "analytical_seed_unqualified": True},
                          "canonical_patch_projection": projection},
             "units": {"length": "mm", "frequency": "GHz", "angle": "deg", "time": "ns", "temperature": "K", "coordinate_system": "right_handed_z_up"},
             "parameters": core._simir_parameters(model), "frames": frames,
             "materials": materials,
             "nodes": nodes, "relations": [], "sensors": [], "excitations": excitations,
             "boundaries": [{"id": model["boundaries"][0]["id"], "kind": "radiation", "target": "domain", "properties": {"all_sides": True, "padding": {"value": p["air_padding_mm"], "unit": "mm"}}}],
             "studies": [{"id": options["setup_name"], "kind": "fem_frequency_domain", "target_nodes": targets, "frequency": {"value": f, "unit": "GHz"},
                          "mesh": {"resolution": "adaptive", "local_refinements": local}, "solver_hints": {"hfss_solution_type": "Modal", "evidence_policy": {**dict(options["numerics"]), "current_adapter_applies_setup_policy": True}},
                          "sweeps": [{"name": options["sweep_name"], "start": {"value": core._value(model, fs["start"]), "unit": "GHz"}, "stop": {"value": core._value(model, fs["stop"]), "unit": "GHz"},
                                      "points": fs["points"], "sweep_type": "Discrete", "save_fields": False, "save_rad_fields": False}],
                          "outputs": [{"kind": "s_parameters", "target": "full_network", "format": "touchstone", "properties": {"sweep": options["sweep_name"]}}]}],
             "adapter_policy": {"preferred_targets": ["hfss"], "accuracy_mode": "engineering", "require_loss_report": True, "allow_surrogates": False}}
    from .adapters.hfss_adapter import HfssPyaedtAdapter
    assessment = HfssPyaedtAdapter().assess(simir)
    require(assessment.compatible, "HFSS adapter refused canonical patch projection: " + str(assessment.to_dict()))
    return {"schema": PROJECTION_SCHEMA, "canonical": deepcopy(dict(model)), "adapter_options": deepcopy(dict(options)),
            "simir": simir, "assessment": assessment.to_dict(), "native_launches": 0, "analyze_calls": 0,
            "limitations": list(ASSUMPTIONS) + [
                "Finite conductivity is retained; the pinned native conductor policy uses Solve Inside=false (surface-current representation), not PEC. Skin-depth/current/field accuracy is unqualified.",
                "AirDomain is realized once by the existing explicitly padded radiation-region helper; native name and measured bounds must come from the preparation receipt.",
                "The exterior must use the source-bound Air project definition under native name air; independent constitutive readback must confirm it before and after reopening. A material name alone is insufficient.",
                "Adaptive mesh and sweep definitions are configured only; preview/preparation does not generate a mesh, Analyze, solve or qualify RF performance."]}
