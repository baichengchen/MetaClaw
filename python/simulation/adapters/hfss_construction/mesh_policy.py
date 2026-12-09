"""Versioned initial mesh correction for the generated, axis-aligned EM boxes.

This changes numerical mesh controls only. It is an initial-mesh heuristic,
not a field-accuracy certificate, and never launches or edits native projects.
"""
from __future__ import annotations

import copy
import math

from . import data_protocol

POLICY_ID = "hfss-generated-tangential-feature-v2"
SCHEMA = "metaclaw.generated-initial-mesh-policy/3"
ORIGINAL_SCHEMA = "metaclaw.generated-initial-mesh-policy/2"
C0 = 299792458.0


def _positive(value, label):
    if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value) or value <= 0:
        raise ValueError(f"{label} must be finite and positive")
    return float(value)


def _digest(value):
    return data_protocol.canonical_sha256(value)


def _frequency(q):
    scale = {"Hz": 1, "kHz": 1e3, "MHz": 1e6, "GHz": 1e9}.get(q.get("unit"))
    if scale is None:
        raise ValueError("Unsupported frequency unit")
    return _positive(q["value"], "frequency") * scale


def plan(simir, *, refinement=1.0):
    """Plan conductor lengths using tangential features, gaps and wavelength.

    Dielectric controls, exact geometry and all solve/output settings are kept.
    `refinement >= 1` produces progressively finer comparison meshes.
    Only the generated scalar, nondispersive, axis-aligned box scope is supported.
    """
    refinement = _positive(refinement, "refinement")
    if refinement < 1:
        raise ValueError("Refinement cannot coarsen the declared candidate")
    if simir["units"]["length"] != "mm":
        raise ValueError("Generated mesh policy requires explicit mm geometry")
    materials = {}
    for item in simir["materials"]:
        em = item["domains"]["em"]
        if em == {} and item.get("id") == "mat_vacuum" and item.get("name") == "vacuum" and item.get("backend_names") == {"hfss": "vacuum", "ansys_aedt": "vacuum"}:
            # Explicit generated native-vacuum binding, not missing material data.
            materials[item["id"]] = {"relative_permittivity": 1.0, "relative_permeability": 1.0, "conductivity": 0.0}
            continue
        values = {}
        for key in ("relative_permittivity", "relative_permeability", "conductivity"):
            prop = em[key]
            if prop["kind"] != "constant":
                raise ValueError("Resolve dispersive/tensor materials before mesh planning")
            value = prop["value"]
            if key == "conductivity" and value == 0 and not isinstance(value, bool):
                values[key] = 0.0
            else:
                values[key] = _positive(value, key)
        materials[item["id"]] = values
    frames = {f["id"]: f for f in simir["frames"]}
    boxes, fixture_lengths, dielectric_lengths = {}, [], []
    for node in simir["nodes"]:
        frame = frames[node["frame"]]
        transform = frame["transform"]
        if frame.get("parent") != "world" or transform["rotation"] != {"kind": "euler_xyz", "value": [0.0, 0.0, 0.0]} or transform["scale"] != [1.0, 1.0, 1.0]:
            raise ValueError("Mesh policy requires direct axis-aligned generated frames")
        size = [_positive(x, "geometry size") for x in node["geometry"]["parameters"]["size"]]
        if node["kind"] == "fixture" and node["geometry"]["kind"] == "plane":
            fixture_lengths.append(min(size)); continue
        if node["kind"] != "object" or node["geometry"]["kind"] != "box" or len(size) != 3 or len(node["material_slots"]) != 1:
            raise ValueError("Mesh policy supports generated material boxes and port planes only")
        material = materials[node["material_slots"][0]["material_id"]]
        center = transform["translation"]
        if len(center) != 3 or not all(isinstance(x, (float, int)) and not isinstance(x, bool) and math.isfinite(x) for x in center):
            raise ValueError("Invalid frame translation")
        lo, hi = [center[i]-size[i]/2 for i in range(3)], [center[i]+size[i]/2 for i in range(3)]
        boxes[node["id"]] = {"size": size, "lo": lo, "hi": hi, "material": material}
        if material["conductivity"] == 0:
            dielectric_lengths.append(min(size))
    gaps = []
    rows = list(boxes.values())
    for i, first in enumerate(rows):
        for second in rows[i+1:]:
            for axis in range(3):
                others = [j for j in range(3) if j != axis]
                if all(min(first["hi"][j], second["hi"][j]) - max(first["lo"][j], second["lo"][j]) > 1e-10 for j in others):
                    gap = max(first["lo"][axis]-second["hi"][axis], second["lo"][axis]-first["hi"][axis])
                    if gap > 1e-10:
                        gaps.append(gap)
    max_index = max([1.0] + [math.sqrt(m["relative_permittivity"]*m["relative_permeability"]) for m in materials.values() if m["conductivity"] == 0])
    operations = []
    for study in simir["studies"]:
        maximum_frequency = max([_frequency(study["frequency"])] + [_frequency(s[edge]) for s in study.get("sweeps", []) for edge in ("start", "stop")])
        wavelength_mm = C0 * 1000 / maximum_frequency / max_index
        for op in study["mesh"]["local_refinements"]:
            box = boxes[op["target"]]
            if box["material"]["conductivity"] == 0:
                continue
            if op["inside_selection"] is not False or op["max_cell_size"]["unit"] != "mm":
                raise ValueError("Conductor surface policy cannot replace solve-inside controls")
            dims = sorted(box["size"])
            thin_plate = dims[1] >= 4*dims[0]
            candidates = {"material_wavelength_over_20": wavelength_mm/20,
                          "in_plane_feature_over_8" if thin_plate else "rod_cross_section_over_4": dims[1]/8 if thin_plate else dims[0]/4}
            for name, lengths in (("dielectric_thickness", dielectric_lengths), ("projected_gap", gaps), ("port_feature", fixture_lengths)):
                if lengths:
                    candidates[name+"_over_4"] = min(lengths)/4
            value = min(candidates.values())/refinement
            operations.append({"study": study["id"], "id": op["id"], "target": op["target"],
                "previous_mm": _positive(op["max_cell_size"]["value"], "previous length"), "candidate_mm": value,
                "thin_plate": thin_plate, "limits_mm": candidates, "maximum_frequency_hz": maximum_frequency})
    return {"schema": SCHEMA, "encoding": data_protocol.ENCODING, "policy_id": POLICY_ID,
            "source_canonical_sha256": _digest(simir), "refinement": refinement, "operations": operations,
            "dielectric_controls_preserved": True, "element_ceiling_added": False,
            "native_verified": False, "accuracy_verified": False,
            "limitations": ["Whole-object surface lengths; no edge-local mesh operator is claimed.",
                "Thin conductor geometry is retained; tangential edge length is not its thickness resolution.",
                "Require field/S, mesh and boundary convergence comparisons before accepting training labels."]}


def derive(simir, *, refinement=1.0):
    """Return a new source derivative and an exact change receipt; input is untouched."""
    receipt = plan(simir, refinement=refinement)
    result = copy.deepcopy(simir)
    updates = {(op["study"], op["id"]): op["candidate_mm"] for op in receipt["operations"]}
    for study in result["studies"]:
        for op in study["mesh"]["local_refinements"]:
            key = (study["id"], op["id"])
            if key in updates:
                op["max_cell_size"] = {"value": updates[key], "unit": "mm"}
    metadata = result.setdefault("metadata", {})
    metadata["mesh_policy"] = receipt
    if "id" in metadata:
        metadata["id"] = metadata["id"] + "_mesh_" + _digest(receipt)[:12]
    if "assumption_ledger" in metadata:
        metadata["assumption_ledger"]["mesh"] = "Versioned tangential feature/gap/material-wavelength initial mesh; dielectric controls preserved; scientific convergence remains required."
    return result, receipt


def verify_applied_policy(simir):
    """Recompute current geometric limits before reviewing an adapter warning.

    This verifies the declared heuristic only, never its scientific adequacy.
    Metadata alone cannot exempt a changed mesh from the ordinary warning gate.
    """
    receipt = simir.get("metadata", {}).get("mesh_policy", {})
    if (receipt.get("schema") != SCHEMA or receipt.get("encoding") != data_protocol.ENCODING
            or receipt.get("policy_id") != POLICY_ID):
        raise ValueError("Missing versioned initial mesh policy")
    return _verify_geometry(simir, receipt)


def inspect_original_policy(simir):
    """Read original heuristic metadata without promoting it to current authority."""
    receipt = simir.get("metadata", {}).get("mesh_policy", {})
    if (receipt.get("schema") != ORIGINAL_SCHEMA or "encoding" in receipt
            or receipt.get("policy_id") != POLICY_ID):
        raise ValueError("Expected original initial mesh policy")
    _verify_geometry(simir, receipt)
    return {"schema": "metaclaw.original-initial-mesh-inspection/2", "encoding": data_protocol.ENCODING,
            "geometric_limits_verified": True, "current_authorization_granted": False,
            "native_verified": False, "accuracy_verified": False}


def verify_original_source_binding(source, receipt):
    """Exact original preimage verifier; never emits a replacement receipt."""
    import hashlib
    import json
    if receipt.get("schema") != ORIGINAL_SCHEMA or "encoding" in receipt:
        raise ValueError("Expected original initial mesh policy")
    original = hashlib.sha256(json.dumps(source, sort_keys=True, separators=(",", ":"), allow_nan=False).encode()).hexdigest()
    if receipt.get("source_canonical_sha256") != original:
        raise ValueError("Original initial mesh source binding differs")
    return True


def _verify_geometry(simir, receipt):
    current = plan(simir, refinement=receipt.get("refinement"))
    expected = {(op["study"], op["id"]): op for op in current["operations"]}
    declared = {(op["study"], op["id"]): op for op in receipt.get("operations", [])}
    if len(declared) != len(receipt.get("operations", [])) or set(expected) != set(declared):
        raise ValueError("Initial mesh policy target roster changed")
    for key, op in expected.items():
        if op["previous_mm"] != op["candidate_mm"]:
            raise ValueError("Applied mesh differs from recomputed geometric limits")
        for field in ("target", "candidate_mm", "thin_plate", "limits_mm", "maximum_frequency_hz"):
            if op[field] != declared[key].get(field):
                raise ValueError("Initial mesh policy receipt differs from current geometry")
    return current
