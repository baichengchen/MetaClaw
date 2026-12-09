"""Explicit, deterministic design inputs for the canonical HFSS adapter.

These builders generate geometry and declared material models, not RF results.
They never import PyAEDT, probe a license, or launch a solver.
"""
from __future__ import annotations

import hashlib
from metaclaw_hfss.runtime import native_protocol
import math
from pathlib import Path
from datetime import datetime
from collections.abc import Mapping

from .models import build_simir_document, make_frame, material_from_em_properties
from .validate import validate_simir

C0 = 299792458.0
DEFAULT_SWEEP_POINTS = 21


def digest(value):
    return native_protocol.canonical_sha256(value)


def number(value, name, low, high):
    if isinstance(value, bool) or not isinstance(value, (int, float)) or not low <= value <= high or not math.isfinite(value):
        raise ValueError(f"{name} must be a finite number in [{low}, {high}]")
    return float(value)


def sweep_points(value):
    if type(value) is not int or not 3 <= value <= 101 or value % 2 != 1:
        raise ValueError("sweep_points must be an odd integer from 3 to 101 (including the center frequency)")
    return value


class DesignDocument:
    def __init__(self, request, summary, *, created_at, design_kind):
        if not isinstance(created_at, str):
            raise ValueError("created_at must be an explicit ISO-8601 timestamp")
        parsed = datetime.fromisoformat(created_at.replace("Z", "+00:00"))
        if parsed.tzinfo is None:
            raise ValueError("created_at must include a timezone")
        self.request = request
        self.created_at, self.design_kind = created_at, design_kind
        self.frames, self.nodes, self.boundaries, self.materials = [], [], [], []
        self.excitations = []
        self.summary = summary

    def material(self, name, er, loss_tangent):
        material = material_from_em_properties(name, {"eps_r": er, "mu_r": 1.0, "loss_tangent": loss_tangent, "sigma_S_m": 0.0}, source_ref="source_user")
        material["provenance"] = [{"id": "source_user", "kind": "user", "label": "Explicit design material constants; not measured or vendor certified"}]
        self.materials.append(material)
        return material["id"]

    def node(self, name, center, size, *, material=None, orientation=None, pec=False):
        frame = f"frame_{name}"
        self.frames.append(make_frame(frame, translation=center))
        parameters = {"size": size}
        if orientation:
            parameters["orientation"] = orientation
        self.nodes.append({"id": name, "kind": "object", "label": name, "semantic_tags": [], "frame": frame,
                           "geometry": {"kind": "plane" if orientation else "box", "parameters": parameters},
                           "material_slots": [{"slot": "surface" if orientation else "body", "material_id": material}] if material else []})
        if pec:
            self.boundaries.append({"id": f"pec_{name}", "kind": "pec", "target": name, "properties": {"assignment": "object"}})
        return name

    def finish(self, frequency_ghz, start_ghz, stop_ghz, refinements, *, points=DEFAULT_SWEEP_POINTS, frequencies_hz=None, hfss_setup=None):
        if frequencies_hz is None:
            points = sweep_points(points)
        study = {"id": "study_design", "kind": "fem_frequency_domain", "target_nodes": [n["id"] for n in self.nodes],
                 "frequency": {"value": frequency_ghz, "unit": "GHz"},
                 "mesh": {"resolution": "adaptive", "local_refinements": refinements},
                 "solver_hints": {"hfss_solution_type": "modal", "evidence_policy": {"max_delta_s": 0.02, "minimum_passes": 2, "minimum_converged_passes": 2, "maximum_passes": 12, "percent_refinement": 30, "basis_order": 1, "current_adapter_applies_setup_policy": True}},
                 "sweeps": [{"name": "DesignSweep", "start": {"value": start_ghz, "unit": "GHz"}, "stop": {"value": stop_ghz, "unit": "GHz"}, "points": points, "sweep_type": "Discrete"}],
                 "outputs": [{"kind": "s_parameters", "target": "full_network", "format": "touchstone", "properties": {"sweep": "DesignSweep"}},
                             {"kind": "s_parameters", "target": "S11", "format": "csv", "properties": {"report_name": "Design_S11", "expression": "dB(S(1,1))", "setup_sweep": "DesignSweep"}}]}
        if frequencies_hz is not None:
            study["sweeps"] = [{"name": "DesignSweep", "frequencies": [{"value": f, "unit": "Hz"} for f in frequencies_hz],
                                "sweep_type": "Discrete", "save_fields": False, "save_rad_fields": False}]
        if hfss_setup is not None:
            from metaclaw_core.antenna_scene import validate_hfss_setup
            setup = validate_hfss_setup(hfss_setup, frequencies_hz=frequencies_hz)
            study['frequency'] = {'value': setup['adaptive_frequency_hz']/1e9, 'unit': 'GHz'}
            study['solver_hints']['evidence_policy'] = {
                key: value for key, value in setup.items() if key != 'adaptive_frequency_hz'}
            study['solver_hints']['evidence_policy']['current_adapter_applies_setup_policy'] = True
        doc = build_simir_document(document_id="design_" + digest(self.request)[:24], task_type="custom", summary=self.summary,
            units={"length": "mm", "frequency": "GHz", "angle": "deg", "time": "ns", "temperature": "K"}, frames=self.frames, materials=self.materials, nodes=self.nodes,
            studies=[study], excitations=self.excitations, boundaries=self.boundaries,
            source_refs=[{"id": "source_user", "kind": "user", "label": "Explicit design request " + digest(self.request)}],
            adapter_policy={"preferred_targets": ["hfss"], "accuracy_mode": "engineering", "require_loss_report": True, "allow_surrogates": False})
        doc["metadata"]["created_at"] = self.created_at
        doc["metadata"]["canonical_design"] = {"kind": self.design_kind, "request": self.request, "request_sha256": digest(self.request), "request_encoding": native_protocol.ENCODING}
        policy_raw = (Path(__file__).parents[1] / "adapters/assets/resource-policy-v1.yaml").read_bytes()
        doc["studies"][0]["solver_hints"]["resource_policy"] = {
            "policy_id": "hfss-acquisition-resource-ramp-v1",
            "policy_uri": "python/simulation/adapters/assets/resource-policy-v1.yaml",
            "policy_sha256": hashlib.sha256(policy_raw).hexdigest(), "policy_byte_count": len(policy_raw),
            "requested_tasks": 1, "requested_cores": 4, "requested_gpus": 0,
            "require_vendor_actual_equals_requested": True, "require_configuration_restoration": True,
        }
        errors = validate_simir(doc)
        if errors:
            raise ValueError("Canonical design is invalid: " + "; ".join(errors))
        return doc


def build_hollow_cube_unit_cell(request, *, created_at):
    """Ground-backed hollow dielectric cube, periodic XY, normal-incidence Floquet.

    Lambda always means free-space wavelength at frequency_ghz. Material values
    are mandatory user declarations: a PLA name alone is insufficient evidence.
    """
    keys = {"frequency_ghz", "edge_lambda", "void_lambda", "pitch_lambda", "material_name", "eps_r", "loss_tangent"}
    if not isinstance(request, Mapping) or not keys <= set(request) or set(request) - keys - {"sweep_points"}:
        raise ValueError("Unit cell requires: " + ", ".join(sorted(keys)) + "; optional sweep_points")
    points = sweep_points(request.get("sweep_points", DEFAULT_SWEEP_POINTS))
    f = number(request["frequency_ghz"], "frequency_ghz", 1, 100)
    edge = number(request["edge_lambda"], "edge_lambda", .05, .9)
    void = number(request["void_lambda"], "void_lambda", .001, .89)
    pitch = number(request["pitch_lambda"], "pitch_lambda", .05, 2)
    if void >= edge or pitch < edge:
        raise ValueError("Require 0 < void_lambda < edge_lambda <= pitch_lambda")
    er = number(request["eps_r"], "eps_r", 1, 100)
    loss = number(request["loss_tangent"], "loss_tangent", 0, 1)
    name = request["material_name"]
    if not isinstance(name, str) or not name.strip() or len(name) > 64 or any(ord(c) < 32 for c in name):
        raise ValueError("material_name must be 1–64 printable characters")
    cfg = {**request, "sweep_points": points}
    lam = C0 / (f * 1e9) * 1000
    a, v, p = edge * lam, void * lam, pitch * lam
    wall = (a - v) / 2
    design = DesignDocument(cfg, "Ground-backed periodic hollow dielectric cube; explicit material assumptions; normal-incidence two-mode Floquet S11", created_at=created_at, design_kind="hollow_cube_unit_cell")
    material = design.material(name.strip(), er, loss)
    # Six disjoint slabs exactly partition outer cube minus the centered void.
    slabs = [([0, 0, wall / 2], [a, a, wall]), ([0, 0, a - wall / 2], [a, a, wall]),
             ([-(a + v) / 4, 0, a / 2], [wall, a, v]), ([(a + v) / 4, 0, a / 2], [wall, a, v]),
             ([0, -(a + v) / 4, a / 2], [v, wall, v]), ([0, (a + v) / 4, a / 2], [v, wall, v])]
    refinements = []
    for i, (center, size) in enumerate(slabs):
        node = design.node(f"dielectric_wall_{i}", center, size, material=material)
        refinements.append({"id": f"mesh_wall_{i}", "target": node, "max_cell_size": {"value": min(size) / 2, "unit": "mm"}})
    design.node("ground", [0, 0, 0], [p, p], orientation="XY", pec=True)
    design.boundaries.append({"id": "periodic_xy", "kind": "periodic", "target": "domain", "properties": {"axes": ["x", "y"], "phase_delay": "UseScanAngle", "phase_delay_param1": "0deg", "phase_delay_param2": "0deg"}})
    design.excitations.append({"id": "P1", "kind": "floquet_port", "frame": "world", "frequency": {"value": f, "unit": "GHz"}, "polarization": "TE",
        "waveform": {"location": "top", "modes": 2, "renormalize": False, "port_offset": {"value": lam / 4, "unit": "mm"}, "deembed_distance": {"value": lam / 4, "unit": "mm"}}})
    doc = design.finish(f, .9 * f, 1.1 * f, refinements, points=points)
    ops = [{"op": "box", "name": f"wall_{i}", "center": center, "size": size, "material": name, "eps_r": er} for i, (center, size) in enumerate(slabs)]
    ops.append({"op": "ground_plane", "z": 0, "size": [p, p], "material": "PEC", "thickness": 0})
    return {"request": cfg, "simir": doc, "geometry_ir": ops, "request_sha256": digest(cfg), "simir_sha256": digest(doc),
            "dimensions": {"units": "mm", "wavelength_mm": lam, "edge_mm": a, "void_mm": v, "wall_mm": wall, "pitch_mm": p, "port_offset_mm": lam / 4},
            "sampling": {"kind": "Discrete", "points": points, "start_ghz": .9 * f, "stop_ghz": 1.1 * f},
            "assumptions": ["Declared constant dielectric properties; PLA is a label, not measured material provenance.", "Ideal zero-thickness PEC backing at z=0; vacuum background and centered void.", "Infinite periodic XY array; normal incidence. S11 is a Floquet modal response, not an isolated antenna measurement."],
            "solver_execution_verified": False}
