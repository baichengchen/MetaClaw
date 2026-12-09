"""Deterministic physical EM descriptions; no Desktop, solver, or source scripts.

Twelve geometry families generate 400 Floquet, 400 antenna, and 200 PCB cases.
Dimensions follow explicit wavelength-scaled construction rules, not claims of
resonance, impedance matching, convergence, or manufactured-device accuracy.
Manufacturer material references are caller-supplied and retained verbatim.
"""
from __future__ import annotations

import argparse
from collections import Counter
import copy
import hashlib
import math
from pathlib import Path
import time

from .preparation import _reject_links
from .mesh_policy import plan as plan_initial_mesh
from . import data_protocol

C0 = 299792458.0
VERSION = "metaclaw.procedural-em-families/2"
STORAGE_SCHEMA = "metaclaw.generated-em-dataset/2"
PREFLIGHT_SCHEMA = "metaclaw.generated-em-static-preflight/2"
MATERIAL_SCHEMA = "metaclaw.generated-em-material-catalog/2"
COPPER = {"id": "copper_nominal", "conductivity_S_per_m": 5.8e7,
          "source_url": "https://ansyshelp.ansys.com/public/Views/Secured/Electronics/v251/en/Subsystems/Q3DExtractor/Content/Q3D/ACvsDCAnalysis.htm",
          "source_title": "Ansys Q3D AC versus DC Analysis",
          "notes": "Nominal room-temperature copper, mu_r=1; constant Ohmic conductivity 5.8e7 S/m. No surface roughness, temperature dependence, or frequency-dependent correction."}
CHANNELS = [axis + "_" + component for axis in ("Ex", "Ey", "Ez", "Hx", "Hy", "Hz") for component in ("real", "imag")]
FAMILIES = {
    "floquet": ("ceramic_post", "ceramic_dimer", "printed_split_ring", "printed_cut_wire"),
    "antenna-radiation": ("printed_patch", "ceramic_resonator", "free_space_dipole", "finite_ground_monopole"),
    "pcb-network": ("microstrip_line", "stepped_impedance_line", "open_stub_line", "edge_coupled_lines"),
}
COUNTS = {"floquet": 100, "antenna-radiation": 100, "pcb-network": 50}
REFERENCES = [
    {"id": "ansys_microstrip_geometry", "kind": "vendor_library", "label": "Ansys microstrip physical geometry example",
     "uri": "https://optics.ansys.com/hc/en-us/articles/360042051394-Microstrip-transmission-line"},
    {"id": "ansys_patch_geometry", "kind": "vendor_library", "label": "Ansys rectangular patch geometry example",
     "uri": "https://optics.ansys.com/hc/en-us/articles/360042538213-Coaxial-fed-rectangular-patch-antenna"},
    {"id": "nist_dipole_scale", "kind": "paper", "label": "NBS Special Publication 559: half-wavelength dipole scale",
     "uri": "https://nvlpubs.nist.gov/nistpubs/Legacy/SP/nbsspecialpublication559.pdf"},
    {"id": "procedural_geometry_rules", "kind": "assumption", "label": "Versioned wavelength-scaled construction rules; no tuned response promised"},
]


def canonical_bytes(value):
    """Current named identity preimage, distinct from retained original cases."""
    return data_protocol.canonical_bytes(value)


def digest(value): return hashlib.sha256(canonical_bytes(value)).hexdigest()


def quantity(value, unit): return {"value": float(value), "unit": unit}


def _uniform(seed, family, index, key, lower, upper):
    integer = int(hashlib.sha256(f"{VERSION}/{seed}/{family}/{index}/{key}".encode()).hexdigest()[:13], 16)
    return lower + (upper - lower) * integer / float(16**13 - 1)


def _frame(identity, center, parent="world"):
    return {"id": identity, "parent": parent, "transform": {"translation": list(center),
            "rotation": {"kind": "euler_xyz", "value": [0.0, 0.0, 0.0]}, "scale": [1.0, 1.0, 1.0]}}


def _constant(value, unit="1", source="procedural_geometry_rules"):
    return {"kind": "constant", "value": float(value), "unit": unit, "source_ref": source}


def _material(record):
    identity = "mat_" + record["id"]
    return {"id": identity, "name": record["name"], "backend_names": {"hfss": identity, "ansys_aedt": identity},
            "composition": [], "domains": {"em": {
                "relative_permittivity": _constant(record["epsilon_r"], source=record["id"]),
                "relative_permeability": _constant(1), "loss_tangent": _constant(record["loss_tangent"], source=record["id"]),
                "conductivity": _constant(record["conductivity_S_per_m"], "S/m", record["id"])}},
            "provenance": [{"id": record["id"], "kind": "vendor_library", "label": record["source_title"], "uri": record["source_url"]}]}


def validate_catalog(catalog):
    records = catalog.get("materials", [])
    if not records or not isinstance(records, list):
        raise ValueError("An explicit nominal material catalog is required")
    ids = set()
    for item in records:
        identity = item.get("id")
        if not isinstance(identity, str) or not identity.replace("_", "").isalnum() or identity in ids:
            raise ValueError("Catalog material IDs must be unique safe identifiers")
        ids.add(identity)
        for name in ("epsilon_r", "loss_tangent", "conductivity_S_per_m"):
            value = item.get(name)
            if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value) or value < 0:
                raise ValueError("Material constants must be explicit finite nonnegative values")
        if item["epsilon_r"] < 1:
            raise ValueError("These nominal dielectric families require epsilon_r >= 1")
        band = item.get("applicable_frequency_hz")
        if not isinstance(band, list) or len(band) != 2 or not 0 < band[0] <= band[1] < 1e15:
            raise ValueError("Every material must declare a finite ordered frequency interval")
        if not band[0] <= item.get("measurement_frequency_hz", -1) <= band[1]:
            raise ValueError("Material reference frequency is outside its declared interval")
        if not all(isinstance(item.get(k), str) and item[k].strip() for k in ("name", "source_url", "source_title", "notes")):
            raise ValueError("Material provenance and approximation notes are mandatory")
        if not item["source_url"].startswith("https://"):
            raise ValueError("Material catalog requires explicit HTTPS primary references")
    return copy.deepcopy(records), copy.deepcopy(COPPER)


class Scene:
    def __init__(self, category, family, index, seed, material, conductor, frequency, bounds):
        self.category, self.family, self.index = category, family, index
        self.f, self.wavelength = frequency, C0 * 1e3 / frequency
        self.material_record = material
        self.bounds = bounds
        self.seed = seed
        self.rules = []
        self.contact_pairs = []
        self.simir = {
            "schema": {"name": "metaclaw.simir", "version": "0.1"},
            "units": {"length": "mm", "frequency": "GHz", "time": "ns", "temperature": "K", "angle": "deg", "coordinate_system": "right_handed_z_up"},
            "frames": [_frame("world", [0.0, 0.0, 0.0], None)],
            "materials": [{"id": "mat_vacuum", "name": "vacuum", "composition": [],
                           "backend_names": {"hfss": "vacuum", "ansys_aedt": "vacuum"}, "domains": {"em": {}},
                           "provenance": [{"id": "vacuum_exact", "kind": "assumption", "label": "Ideal vacuum exterior, epsilon_r=mu_r=1 and conductivity=0"}]}],
            "nodes": [], "relations": [], "boundaries": [], "excitations": [], "sensors": [], "studies": [],
            "adapter_policy": {"accuracy_mode": "engineering", "allow_surrogates": True,
                               "preferred_targets": ["hfss", "ansys_aedt"], "require_loss_report": True}}
        copper = {"id": "mat_copper", "name": "Nominal smooth isotropic Ohmic copper", "composition": [],
                  "backend_names": {"hfss": "mc_copper_nominal", "ansys_aedt": "mc_copper_nominal"},
                  "domains": {"em": {"relative_permittivity": _constant(1), "relative_permeability": _constant(1),
                      "loss_tangent": _constant(0), "conductivity": _constant(conductor["conductivity_S_per_m"], "S/m", "copper_nominal")}},
                  "provenance": [{"id": "copper_nominal", "kind": "vendor_library", "label": conductor.get("source_title", "Nominal copper model"), "uri": conductor["source_url"]}]}
        self.simir["materials"].append(copper)
        if material: self.simir["materials"].append(_material(material))
        self.conductor = conductor

    def u(self, key, lo, hi): return _uniform(self.seed, self.family, self.index, key, lo, hi)

    def box(self, identity, center, size, material="mat_copper", tags=()):
        self.simir["frames"].append(_frame("frame_" + identity, center))
        self.simir["nodes"].append({"id": identity, "label": identity, "kind": "object", "frame": "frame_" + identity,
            "geometry": {"kind": "box", "parameters": {"size": list(size)}},
            "material_slots": [{"slot": "body", "material_id": material}], "semantic_tags": list(tags)})

    def sheet(self, identity, center, size, orientation):
        self.simir["frames"].append(_frame("frame_" + identity, center))
        self.simir["nodes"].append({"id": identity, "label": identity, "kind": "fixture", "frame": "frame_" + identity,
            "geometry": {"kind": "plane", "parameters": {"orientation": orientation, "size": list(size)}},
            "material_slots": [], "semantic_tags": ["lumped_port_sheet"]})

    def port(self, identity, center, size, orientation, start, end, signal, reference, active):
        self.sheet(identity + "_sheet", center, size, orientation)
        self.simir["excitations"].append({"id": identity, "kind": "lumped_port", "frame": "world",
            "target_node": identity + "_sheet", "frequency": quantity(self.f / 1e9, "GHz"), "power": quantity(1 if active else 0, "W"),
            "modal_contract": {"phase": quantity(0, "deg")},
            "waveform": {"impedance": quantity(50, "ohm"), "renormalize": True, "deembed": False,
                         "integration_line": {"start": list(start), "end": list(end)},
                         "signal_node": signal, "reference_node": reference}})

    def radiation(self):
        self.simir["boundaries"].append({"id": "outer_radiation", "kind": "radiation", "target": "domain",
            "properties": {"all_sides": True, "quarter_wavelength_padding_requested": True}})

    def finish(self):
        simir = self.simir
        family_index = FAMILIES[self.category].index(self.family)
        split = ("train", "train", "validation", "test")[family_index]
        sources = copy.deepcopy(REFERENCES)
        records = [self.material_record] if self.material_record else []
        sources.extend({"id": rec["id"], "kind": "vendor_library", "label": rec["source_title"], "uri": rec["source_url"]} for rec in records)
        sources.append({"id": "copper_nominal", "kind": "vendor_library", "label": self.conductor.get("source_title", "Nominal copper model"), "uri": self.conductor["source_url"]})
        models = {node["material_slots"][0]["material_id"] for node in simir["nodes"] if node["material_slots"]}
        simir["materials"] = [item for item in simir["materials"] if item["id"] in models]
        target_nodes = [node["id"] for node in simir["nodes"] if node["kind"] == "object"]
        bounds = self.bounds
        origin = [bounds[0][axis] - (0 if self.category == "floquet" else self.wavelength / 8) for axis in range(3)]
        upper = [bounds[1][axis] + (0 if self.category == "floquet" else self.wavelength / 8) for axis in range(3)]
        grid = {"origin": origin, "spacing": [(upper[i]-origin[i])/32 for i in range(3)], "counts": [33, 33, 33], "unit": "mm"}
        lo, hi = self.f * .85, self.f * 1.15
        if self.material_record:
            band = self.material_record["applicable_frequency_hz"]
            lo, hi = max(lo, band[0]), min(hi, band[1])
        sweep = [] if lo == hi else [{"name": "Sweep1", "start": quantity(lo / 1e9, "GHz"), "stop": quantity(hi / 1e9, "GHz"),
                    "points": 31, "sweep_type": "Discrete", "save_fields": True, "save_rad_fields": self.category == "antenna-radiation"}]
        outputs = [{"kind": "s_parameters", "format": "touchstone", "target": "full_network",
                    "properties": {"sweep": "Sweep1" if sweep else "LastAdaptive"}},
                   {"kind": "near_field", "format": "volume", "target": "study_target_nodes", "properties": {
                    "quantity": "ComplexVector_EH", "field_contract": "complex_vector_eh_ri_v1", "channel_order": CHANNELS,
                    "canonical_grid": grid, "coordinate_system": "Global", "grid_type": "Cartesian", "is_vector": False,
                    "export_field_in_reference": True, "export_in_si_system": True, "export_with_sample_points": True}}]
        if self.category == "antenna-radiation":
            outputs.append({"kind": "far_field", "format": "csv", "target": "directivity_pattern", "properties": {
                "expression": "db(DirectivityTotal)", "report_name": "Directivity", "setup_sweep": "LastAdaptive", "source_context": "port1:1",
                "sphere": {"name": "FarFieldSphere", "definition": "Theta-Phi", "coordinate_system": "Global",
                           "theta": {"start": quantity(0, "deg"), "stop": quantity(180, "deg"), "step": quantity(5, "deg")},
                           "phi": {"start": quantity(-180, "deg"), "stop": quantity(180, "deg"), "step": quantity(5, "deg")}}}})
        refinements = []
        for node in simir["nodes"]:
            if node["kind"] != "object" or node["material_slots"][0]["material_id"] == "mat_vacuum": continue
            dielectric = node["material_slots"][0]["material_id"] != "mat_copper"
            size = node["geometry"]["parameters"]["size"]
            cell = min(min(size)/2, self.wavelength/40)
            refinements.append({"id": "mesh_" + node["id"], "target": node["id"], "inside_selection": dielectric,
                                "max_cell_size": quantity(cell, "mm")})
        simir["studies"] = [{"id": "Setup1", "kind": "fem_frequency_domain", "frequency": quantity(self.f / 1e9, "GHz"),
            "target_nodes": target_nodes, "mesh": {"resolution": "adaptive", "local_refinements": refinements}, "sweeps": sweep, "outputs": outputs,
            "solver_hints": {"hfss_solution_type": "modal", "evidence_policy": {"max_delta_s": .02, "maximum_passes": 12,
                "minimum_passes": 2, "minimum_converged_passes": 2, "percent_refinement": 30.0, "basis_order": 1,
                "current_adapter_applies_setup_policy": True}}}]
        mesh_policy = plan_initial_mesh(simir)
        mesh_changes = {item['id']: item['candidate_mm'] for item in mesh_policy['operations']}
        for operation in refinements:
            if operation['id'] in mesh_changes:
                operation['max_cell_size'] = quantity(mesh_changes[operation['id']], 'mm')
        frequencies = sorted(set([self.f] + ([lo + (hi-lo)*i/30 for i in range(31)] if sweep else [])))
        basis = [{"excitation_id": ex["id"], "mode": mode, "incident_power_W": 1.0, "phase_deg": 0.0,
                  "all_other_incident_mode_powers_W": 0.0}
                 for ex in simir["excitations"] for mode in range(1, ex.get("waveform", {}).get("modes", 1)+1)]
        near_feeds = [{"target_node": node["id"], "maximum_sample_spacing_mm": min(node["geometry"]["parameters"]["size"])/8,
                       "boundary_side_labels_required": True}
                      for node in simir["nodes"] if node["kind"] == "fixture"]
        label_plan = {"schema": "metaclaw.full-em-label-generation-plan/1", "status": "pending_native_labels",
            "required_frequency_hz": frequencies, "required_unit_incident_mode_basis": basis,
            "required_field_snapshots": len(frequencies)*len(basis),
            "complex_fields": {"channels": CHANNELS, "E_unit": "V/m", "H_unit": "A/m", "coordinates": "Cartesian global, metres",
                "phasor_convention": "Must be retained from the native export and verified before any sign/conjugation normalization",
                "normalization": "One incident watt in the selected native port mode, zero in every other incident mode",
                "coarse_grid": grid, "coarse_grid_role": "Global overview only; does not resolve conductor thickness or feed gaps",
                "near_feed_oversampling": near_feeds, "interface_sampling": "Retain labelled samples on both sides; never average discontinuous normal components",
                "feature_refinement_requirements": [{"target_node": node["id"], "maximum_sample_spacing_mm": min(node["geometry"]["parameters"]["size"])/8,
                    "scope": "Local interface/edge ROI, not the full global box"} for node in simir["nodes"]
                    if node["kind"] == "object" and node["material_slots"][0]["material_id"] != "mat_vacuum"],
                "domain_masks_required": ["vacuum", "dielectric material ID", "conductor", "port", "outer truncation boundary", "valid field support"]},
            "complex_s_matrix": {"all_port_modes": True, "frequency_hz": frequencies, "representation": "real/imaginary",
                "reference_planes_and_impedances": "Retain exact native reference planes, modal impedance and renormalization flags"},
            "complex_far_field": {"required": self.category == "antenna-radiation", "components": ["Etheta_real", "Etheta_imag", "Ephi_real", "Ephi_imag"],
                "normalization": "Retain native phase centre, observation-radius scaling, and the same one-watt source basis",
                "angular_grid": {"theta_deg": [0, 180, 5], "phi_deg": [-180, 180, 5]},
                "directivity_is_not_a_substitute": True},
            "currently_configured_outputs": {"S_matrix": "Full discrete sweep or LastAdaptive when material has one frequency reference",
                "complex_EH": "33-cubed coarse grid at adaptive frequency for the constructed source state only",
                "antenna_pattern": "Scalar directivity at adaptive frequency; not complex far-field components"},
            "pending_cohort_export_routes": ["All requested frequency/basis field snapshots", "Feature and feed refinement grids",
                "Native material and domain masks"] + (["Complex Etheta/Ephi with radius/phase/source normalization"] if self.category == "antenna-radiation" else []),
            "acceptance_gates": ["Saved/reopened geometry, materials, boundaries and source semantics verified",
                "Adaptive convergence and mesh independence retained for each required frequency", "Power balance and passive-network checks retained",
                "No missing, duplicate or nonfinite field channels; coordinate/mask/frequency/source bindings verified"],
            "reference_content_hashes_retained": False, "training_material_provenance_admitted": False,
            "reference_provenance_pending": "Manufacturer URLs and nominal-model notes are retained; downloaded primary-reference hashes and rights/evidence admission remain pending"}
        recipe = {"version": VERSION, "identity_encoding": data_protocol.ENCODING,
                  "seed": self.seed, "category": self.category, "family": self.family, "variant": self.index,
                  "operating_frequency_hz": self.f, "vacuum_wavelength_mm": self.wavelength, "rules": self.rules,
                  "material_records": records, "conductor": self.conductor,
                  "family_split_group": self.category + "/" + self.family, "split": split,
                  "split_policy": "All geometry, frequency, and material variants of a parent family remain in one split"}
        case_id = digest({"physics": simir, "recipe": recipe})
        simir["metadata"] = {"id": "generated_em_" + case_id, "created_at": "2026-09-06T00:00:00Z",
            "intent": {"task_type": "custom", "audience": "engineer", "summary": self.family.replace("_", " ") + " nominal Maxwell construction case",
                       "metrics": ["S11", "full complex S matrix", "12-channel complex E/H Cartesian field"] + (["far-field directivity"] if self.category == "antenna-radiation" else [])},
            "source_refs": sources, "procedural_generation": recipe, "label_generation_plan": label_plan,
            "mesh_policy": mesh_policy,
            "assumption_ledger": {"geometry": "Wavelength-scaled parameter exploration; no resonance, matching, or optimized performance guaranteed",
                "materials": records, "conductor": self.conductor, "relative_permeability": "Nonmagnetic isotropic mu_r=1 assumed",
                "ports": "Ideal 50-ohm lumped ports; first port 1 W, remaining lumped ports 0 W; no connector or feed cable",
                "periodic": "Normal incidence, two fundamental Floquet modes per face, no deembedding or renormalization" if self.category == "floquet" else None,
                "mesh": "Tangential conductor feature/gap/material-wavelength controls; original dielectric refinement and Delta-S .02 preserved. Initial mesh heuristic; field and mesh convergence remain unverified",
                "radiation": "Radiation domain requests quarter-wavelength padding; finite outer boundary accuracy unverified" if self.category != "floquet" else None,
                "fields": "33 cubed grid at the adaptive frequency; requested output is not a solved field label"},
            "claims": {"aedt_materialized": False, "solver_verified": False, "converged": False, "scientifically_validated": False,
                       "field_results_stored": False, "source_script_executed": False, "material_broadband_measurement": False}}
        return {"case_id": case_id, "identity_encoding": data_protocol.ENCODING,
                "category": self.category, "family": self.family, "variant": self.index, "split": split,
                "family_split_group": recipe["family_split_group"], "geometry_sha256": digest({"frames": simir["frames"], "nodes": simir["nodes"]}),
                "simir": simir}


def _choose_material(records, family, index):
    if family in {"free_space_dipole", "finite_ground_monopole"}: return None
    ceramic = family in {"ceramic_post", "ceramic_dimer", "ceramic_resonator"}
    selected = sorted((item for item in records if (item["applicable_frequency_hz"][0] == item["applicable_frequency_hz"][1]) == ceramic), key=lambda x: x["id"])
    if not selected: raise ValueError("Both single-reference ceramic and band-limited laminate materials are required")
    return selected[index % len(selected)]


def _frequency(material, index):
    if material is None: return (0.9e9, 2.4e9, 5.8e9, 10e9, 24e9, 30e9)[index % 6]
    lo, hi = material["applicable_frequency_hz"]
    if lo == hi: return float(lo)
    options = [value for value in (8e9, 10e9, 16e9, 24e9, 30e9, 38e9) if lo <= value <= hi]
    if not options: raise ValueError("Material interval has no supported dataset operating frequency")
    return options[(index // 4) % len(options)]


def _floquet(scene):
    s, lam = scene, scene.wavelength
    eps = s.material_record["epsilon_r"]
    period = lam * s.u("period", .22, .36)
    height = lam / math.sqrt(eps) * s.u("height", .08, .16)
    thickness, buffer = .035, lam / 4
    material = "mat_" + s.material_record["id"]
    s.box("base", [0, 0, height/2], [period, period, height], material)
    top = height
    if s.family in {"ceramic_post", "ceramic_dimer"}:
        post_h = lam/math.sqrt(eps)*s.u("post_h", .12, .25)
        width = period*s.u("post_width", .23, .42)
        if s.family == "ceramic_post":
            s.box("post", [0, 0, height+post_h/2], [width, width*s.u("aspect", .7, 1.2), post_h], material)
        else:
            width *= .65
            distance = period*.42
            for name, x in (("post_left", -distance/2), ("post_right", distance/2)):
                s.box(name, [x, 0, height+post_h/2], [width, width*s.u(name, .8, 1.15), post_h], material)
        top += post_h
    elif s.family == "printed_cut_wire":
        length, width = period*s.u("length", .52, .78), period*s.u("width", .05, .13)
        s.box("cut_wire", [0, 0, height+thickness/2], [length, width, thickness])
        top += thickness
    else:
        side, width, gap = period*s.u("side", .55, .78), period*s.u("strip", .04, .065), period*s.u("gap", .05, .12)
        inner = side-2*width
        for name, x in (("ring_left", -(side-width)/2), ("ring_right", (side-width)/2)):
            s.box(name, [x, 0, height+thickness/2], [width, side, thickness])
        s.box("ring_bottom", [0, -(side-width)/2, height+thickness/2], [inner, width, thickness])
        segment = (inner-gap)/2
        for name, x in (("ring_top_left", -(gap+segment)/2), ("ring_top_right", (gap+segment)/2)):
            s.box(name, [x, (side-width)/2, height+thickness/2], [segment, width, thickness])
        top += thickness
    s.box("air_bottom", [0, 0, -buffer/2], [period, period, buffer], "mat_vacuum")
    s.box("air_top", [0, 0, top+buffer/2], [period, period, buffer], "mat_vacuum")
    s.bounds = [[-period/2, -period/2, -buffer], [period/2, period/2, top+buffer]]
    s.simir["boundaries"] = [{"id": "periodic_xy", "kind": "periodic", "target": "domain", "properties": {
        "axes": ["x", "y"], "phase_delay": "UseScanAngle", "phase_delay_param1": "0deg", "phase_delay_param2": "0deg", "reverse_v": False}}]
    s.simir["excitations"] = [{"id": "Floquet_"+side, "kind": "floquet_port", "frame": "world", "frequency": quantity(s.f/1e9, "GHz"),
        "polarization": "TE", "waveform": {"location": side, "modes": 2, "renormalize": False,
        "deembed_distance": quantity(0, "mm"), "port_offset": quantity(.001, "mm")}} for side in ("top", "bottom")]
    s.rules = [f"lambda0=c0/f={lam:.17g} mm; period/lambda0={period/lam:.17g}; normal incidence",
               "Period remains below lambda0/2 at the highest requested sweep frequency; only fundamental orders requested",
               "Dielectric bodies or printed disconnected conductor bars form an explicit unit cell; periodic responses remain unsolved"]


def _antenna(scene):
    s, lam = scene, scene.wavelength
    tc = .035
    if s.family == "free_space_dipole":
        arm, width, gap = lam*s.u("arm", .19, .28), lam*s.u("width", .006, .02), lam*s.u("gap", .002, .008)
        for name, x in (("arm_negative", -(gap+arm)/2), ("arm_positive", (gap+arm)/2)):
            s.box(name, [x, 0, 0], [arm, width, tc])
        s.port("port1", [0, 0, 0], [gap, width], "XY", [-gap/2, 0, 0], [gap/2, 0, 0], "arm_positive", "arm_negative", True)
        s.bounds = [[-arm-gap/2, -width/2, -tc/2], [arm+gap/2, width/2, tc/2]]
        s.rules = ["Two approximately quarter-wave rectangular arms, center-fed across a nonzero gap; no thin-wire resonance correction assumed"]
    elif s.family == "finite_ground_monopole":
        length, width, gap = lam*s.u("length", .18, .30), lam*s.u("width", .006, .02), lam*s.u("gap", .002, .008)
        ground = lam*s.u("ground", .65, 1.1)
        s.box("ground", [0, 0, -tc/2], [ground, ground, tc])
        s.box("radiator", [0, 0, gap+length/2], [width, width, length])
        s.port("port1", [0, 0, gap/2], [gap, width], "ZX", [0, 0, 0], [0, 0, gap], "radiator", "ground", True)
        s.bounds = [[-ground/2, -ground/2, -tc], [ground/2, ground/2, gap+length]]
        s.rules = ["Vertical approximately quarter-wave rectangular monopole over finite copper ground; explicit ideal feed gap"]
    elif s.family == "ceramic_resonator":
        guided = lam/math.sqrt(s.material_record["epsilon_r"])
        width, depth, height = (guided*s.u(key, lo, hi) for key, lo, hi in (("width", .32, .55), ("depth", .3, .55), ("height", .17, .35)))
        board, gap, fw = max(width, depth)*2.6, height*.06, width*.06
        feedh = height*s.u("feed_h", .25, .5)
        y = -depth/2-tc/2
        s.box("ground", [0, 0, -tc/2], [board, board, tc])
        s.box("resonator", [0, 0, height/2], [width, depth, height], "mat_"+s.material_record["id"])
        s.box("feed", [0, y, gap+feedh/2], [fw, tc, feedh])
        s.port("port1", [0, y, gap/2], [gap, fw], "ZX", [0, y, 0], [0, y, gap], "feed", "ground", True)
        s.bounds = [[-board/2, -board/2, -tc], [board/2, board/2, height]]
        s.rules = ["Block dimensions scale with lambda0/sqrt(epsilon_r); this is a mode-exploration geometry, not a solved DRA resonance formula",
                   "Finite ground, ceramic block contacting ground, side ribbon feed with explicit ground-to-feed gap"]
    else:
        eps = s.material_record["epsilon_r"]
        h = lam*s.u("substrate_h", .01, .026)
        effective = (eps+1)/2
        patch_l, patch_w = lam/math.sqrt(effective)*s.u("patch_l", .40, .52), lam/math.sqrt(effective)*s.u("patch_w", .45, .70)
        feed_l, feed_w = lam*.14, h*s.u("feed_width", 1.6, 2.8)
        board_x, board_y = patch_w+lam*.25, patch_l+2*feed_l
        y = -patch_l/2-feed_l
        s.box("ground", [0, 0, -tc/2], [board_x, board_y, tc])
        s.box("substrate", [0, 0, h/2], [board_x, board_y, h], "mat_"+s.material_record["id"])
        s.box("patch", [0, 0, h+tc/2], [patch_w, patch_l, tc])
        s.box("feed", [0, -patch_l/2-feed_l/2, h+tc/2], [feed_w, feed_l, tc])
        s.port("port1", [0, y, h/2], [h, feed_w], "ZX", [0, y, 0], [0, y, h], "feed", "ground", True)
        s.bounds = [[-board_x/2, -board_y/2, -tc], [board_x/2, board_y/2, h+tc]]
        s.rules = ["Exploratory patch length 0.40..0.52 lambda0/sqrt((epsilon_r+1)/2); fringing and actual effective permittivity are not fitted",
                   "Copper patch and feed share a face; 50-ohm port is a reference impedance, not a claim of 50-ohm line matching"]
    s.radiation()


def _pcb(scene):
    s, lam = scene, scene.wavelength
    h, tc = lam*s.u("substrate_h", .008, .018), .035
    guided = lam/math.sqrt((s.material_record["epsilon_r"]+1)/2)
    length, width = guided*s.u("length", .35, .75), h*s.u("line_width", 1.4, 3.0)
    board_y = max(lam*.45, width*8)
    s.box("ground", [0, 0, -tc/2], [length, board_y, tc])
    s.box("substrate", [0, 0, h/2], [length, board_y, h], "mat_"+s.material_record["id"])
    lines = []
    if s.family == "stepped_impedance_line":
        center_l, center_w = length*s.u("center_l", .25, .5), width*s.u("width_ratio", .35, .7)
        side_l = (length-center_l)/2
        s.box("center_trace", [0, 0, h+tc/2], [center_l, center_w, tc])
        for name, x in (("input_trace", -(center_l+side_l)/2), ("output_trace", (center_l+side_l)/2)):
            s.box(name, [x, 0, h+tc/2], [side_l, width, tc])
        lines = [(0.0, "input_trace", "output_trace")]
    elif s.family == "edge_coupled_lines":
        gap = h*s.u("coupling_gap", .4, 1.6)
        for name, y in (("trace_lower", -(width+gap)/2), ("trace_upper", (width+gap)/2)):
            s.box(name, [0, y, h+tc/2], [length, width, tc]); lines.append((y, name, name))
    else:
        s.box("trace", [0, 0, h+tc/2], [length, width, tc]); lines = [(0.0, "trace", "trace")]
        if s.family == "open_stub_line":
            stub_l = min(guided*s.u("stub_length", .1, .23), board_y/2-width)
            stub_w = width*s.u("stub_width", .6, 1.4)
            s.box("open_stub", [0, width/2+stub_l/2, h+tc/2], [stub_w, stub_l, tc])
    portindex = 0
    for y, left, right in lines:
        for sign, target in ((-1, left), (1, right)):
            portindex += 1; x = sign*length/2
            s.port(f"port{portindex}", [x, y, h/2], [width, h], "YZ", [x, y, 0], [x, y, h], target, "ground", portindex == 1)
    s.bounds = [[-length/2, -board_y/2, -tc], [length/2, board_y/2, h+tc]]
    s.radiation()
    s.rules = ["Physical 35-um copper traces and ground on a finite nominal laminate; no circuit-only substitute",
               "Line length scales with lambda0/sqrt((epsilon_r+1)/2); varied widths/gaps explore impedance and coupling without matching claims",
               "Ideal ground-to-trace lumped ports at board ends; open surrounding radiation region represents unshielded PCB leakage"]


def generate_specs(material_catalog, *, seed=20260906):
    if isinstance(seed, bool) or not isinstance(seed, int) or not 0 <= seed < 2**63:
        raise ValueError("seed must be an explicit nonnegative 63-bit integer")
    records, conductor = validate_catalog(material_catalog)
    cases = []
    for category, families in FAMILIES.items():
        for family in families:
            for index in range(COUNTS[category]):
                material = _choose_material(records, family, index)
                scene = Scene(category, family, index, seed, material, conductor, _frequency(material, index), None)
                {"floquet": _floquet, "antenna-radiation": _antenna, "pcb-network": _pcb}[category](scene)
                cases.append(scene.finish())
    if len(cases) != 1000 or len({c["case_id"] for c in cases}) != 1000 or len({c["geometry_sha256"] for c in cases}) != 1000:
        raise ValueError("Generator produced duplicate physical geometry or wrong case count")
    return cases


def preflight(cases, *, review_initial_mesh=False):
    """Schema, active adapter and geometry/source contracts; no native execution."""
    from ...simir.validate import validate_simir
    from ..hfss_adapter import HfssPyaedtAdapter
    from .backend import load_backend
    from .ports import check_line_on_sheet
    from .mesh_policy import verify_applied_policy
    began = time.perf_counter()
    helper, adapter = load_backend(), HfssPyaedtAdapter()
    results = []
    for case in cases:
        simir = case["simir"]
        problems = validate_simir(simir)
        assessment = adapter.assess(simir).to_dict()
        losses = assessment["losses"]
        reviewed_mesh_warnings = []
        for loss in losses:
            if loss["severity"] not in {"error", "warning"}:
                continue
            if review_initial_mesh and loss["severity"] == "warning" and loss["code"] == "hfss_mesh_policy_recommendations":
                try:
                    verify_applied_policy(simir)
                    reviewed_mesh_warnings.append(loss)
                    continue
                except (ValueError, KeyError, TypeError) as error:
                    problems.append("Initial mesh review failed: " + str(error))
            problems.append(loss["code"] + ": " + loss["message"])
        frames = {frame["id"]: frame for frame in simir["frames"]}
        bounds = {node["id"]: helper.node_bounds(node, frames, simir, "mm") for node in simir["nodes"]}
        try:
            for node in simir["nodes"]:
                box = bounds[node["id"]]
                if box is None or not all(math.isfinite(v) for point in box for v in point):
                    raise ValueError("Unresolved nonfinite geometry bounds")
                dims = [box[1][i]-box[0][i] for i in range(3)]
                if sum(v > 0 for v in dims) != (2 if node["geometry"]["kind"] == "plane" else 3):
                    raise ValueError("Degenerate geometry")
            solids = [node for node in simir["nodes"] if node["kind"] == "object" and node["material_slots"][0]["material_id"] != "mat_vacuum"]
            for i, a in enumerate(solids):
                for b in solids[i+1:]:
                    aa, bb = bounds[a["id"]], bounds[b["id"]]
                    if all(min(aa[1][axis], bb[1][axis])-max(aa[0][axis], bb[0][axis]) > 1e-9 for axis in range(3)):
                        raise ValueError("Overlapping physical solids: " + a["id"] + "/" + b["id"])
            for excitation in simir["excitations"]:
                if excitation["kind"] == "lumped_port":
                    spec = helper.lumped_port_spec(excitation, simir, frames, "mm")
                    if spec is None: raise ValueError("Lumped port cannot lower")
                    sheet = bounds[spec["target_node"]]
                    line = check_line_on_sheet(spec["integration_line"], sheet[0]+sheet[1], name=excitation["id"])
                    for point, target in zip(line, (spec["reference_node"], spec["signal_node"])):
                        bound = bounds[target]
                        if any(not bound[0][axis]-1e-9 <= point[axis] <= bound[1][axis]+1e-9 for axis in range(3)):
                            raise ValueError("Feed endpoint does not contact its declared conductor")
                elif not helper.is_lowerable_floquet_excitation(excitation, simir, frames, "mm"):
                    raise ValueError("Floquet excitation cannot lower")
            record = simir["metadata"]["procedural_generation"]
            study = simir["studies"][0]
            frequencies = [study["frequency"]["value"]*1e9]
            for sweep in study["sweeps"]: frequencies.extend((sweep["start"]["value"]*1e9, sweep["stop"]["value"]*1e9))
            for material in record["material_records"]:
                if min(frequencies) < material["applicable_frequency_hz"][0] or max(frequencies) > material["applicable_frequency_hz"][1]:
                    raise ValueError("Requested frequency exceeds material reference interval")
            if not math.isclose(record["vacuum_wavelength_mm"]*frequencies[0]/1000, C0, rel_tol=1e-14):
                raise ValueError("Frequency/length SI scaling mismatch")
        except (ValueError, TypeError, KeyError) as error:
            problems.append(str(error))
        results.append({"case_id": case["case_id"], "family": case["family"], "passed": not problems, "problems": problems,
                        "adapter_compatible": assessment["compatible"], "adapter_losses": losses,
                        "reviewed_initial_mesh_warnings": reviewed_mesh_warnings,
                        "scientific_mesh_adequacy_verified": False})
    return {"schema": PREFLIGHT_SCHEMA, "encoding": data_protocol.ENCODING,
            "passed": all(row["passed"] for row in results),
            "case_count": len(results), "failed": sum(not row["passed"] for row in results), "results": results,
            "helper_sha256": helper.__source_sha256__, "elapsed_seconds": time.perf_counter()-began,
            "native_launched": False, "solve_performed": False, "field_labels_created": False}


def write_dataset(output_root, material_catalog, *, seed=20260906):
    """Explicit create-only dataset generation, after all pure preflights pass."""
    root = Path(output_root)
    if not root.is_absolute() or ".." in root.parts:
        raise ValueError("An explicit absolute dataset output root is required")
    _reject_links(root, allow_missing=True)
    if root.exists() and any(root.iterdir()): raise FileExistsError("Dataset output must be absent or empty")
    cases = generate_specs(material_catalog, seed=seed)
    checked = preflight(cases, review_initial_mesh=True)
    if checked.get('schema') != PREFLIGHT_SCHEMA or checked.get('encoding') != data_protocol.ENCODING:
        raise ValueError('Current generated preflight format differs')
    if not checked["passed"]:
        failures = [row for row in checked["results"] if not row["passed"]]
        raise ValueError("Static preflight failed: " + data_protocol.dumps(failures[:3]))
    root.mkdir(parents=True, exist_ok=True)
    index = []
    def create_raw(relative, raw):
        target = root / relative
        _reject_links(target, allow_missing=True)
        target.parent.mkdir(parents=True, exist_ok=True)
        with target.open("xb") as stream: stream.write(raw)
        return {"path": relative, "sha256": hashlib.sha256(raw).hexdigest(), "size": len(raw)}
    def create(relative, value):
        return create_raw(relative, data_protocol.document_bytes(value))
    for case in cases:
        relative = f"{case['category']}/{case['family']}/{case['case_id'][:20]}/simir_input.yaml"
        index.append({k: v for k, v in case.items() if k != "simir"} | {"input": create(relative, case["simir"])})
    catalog = create("material-catalog.yaml", {"schema": MATERIAL_SCHEMA, "encoding": data_protocol.ENCODING, "payload": material_catalog})
    audit = create("static-preflight.yaml", checked)
    generator = create_raw("_provenance/scene_families.py", Path(__file__).read_bytes())
    mesh_source = create_raw("_provenance/mesh_policy.py", Path(__file__).with_name("mesh_policy.py").read_bytes())
    from metaclaw_hfss.runtime import native_protocol
    protocol_source = create_raw("_provenance/native_protocol.py", Path(native_protocol.__file__).read_bytes())
    manifest = {"schema": STORAGE_SCHEMA, "encoding": data_protocol.ENCODING, "generator_version": VERSION, "seed": seed,
                "case_count": len(cases), "category_counts": dict(Counter(row["category"] for row in cases)),
                "split_counts": dict(Counter(row["split"] for row in cases)), "family_counts": dict(Counter(row["family"] for row in cases)),
                "material_catalog": catalog, "static_preflight": audit, "generator_source": generator,
                "mesh_policy_source": mesh_source, "protocol_source": protocol_source, "cases": index,
                "native_launched": False, "field_labels_created": False, "active_hfss_index_modified": False,
                "claims": "Nominal physical input descriptions only; native construction, convergence and scientific labels require separate evidence"}
    create("generation-manifest.yaml", manifest)
    return manifest


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--material-catalog", type=Path, required=True)
    parser.add_argument("--seed", type=int, default=20260906)
    parser.add_argument("--generate", type=Path, help="Explicit new dataset root; omitted means pure preflight only")
    args = parser.parse_args(argv)
    data_protocol.require_yaml_path(args.material_catalog)
    catalog = data_protocol.object_bytes(args.material_catalog.read_bytes(), "Material catalog")
    if catalog.get("schema") == MATERIAL_SCHEMA:
        if catalog.get("encoding") != data_protocol.ENCODING or set(catalog) != {"schema", "encoding", "payload"}:
            raise ValueError("Current material catalog envelope differs")
        catalog = catalog["payload"]
    result = write_dataset(args.generate, catalog, seed=args.seed) if args.generate else preflight(generate_specs(catalog, seed=args.seed), review_initial_mesh=True)
    print(data_protocol.dumps({key: value for key, value in result.items() if key not in {"cases", "results"}}), end="")
    return 0 if result.get("passed", True) else 1


if __name__ == "__main__":
    raise SystemExit(main())
