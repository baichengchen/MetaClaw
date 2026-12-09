"""Explicit source-bound opt-in for exact planar STEP construction pilots.

The ordinary CAD importer remains the default. This initial scope accepts only
untransformed, independently bounded single sheets without later Booleans.
"""
from __future__ import annotations

import hashlib
from pathlib import Path
import re

from .planar_step import extract_planar_step
from . import planar_protocol


def prepare_nodes(simir, input_dir, selected_nodes, *, backend, contraction_nodes=None):
    """Validate selected node/hash pairs before any native geometry mutation."""
    contractions = [] if contraction_nodes is None else contraction_nodes
    if (not isinstance(contractions, list) or any(not isinstance(name, str) or not name for name in contractions)
            or len(set(contractions)) != len(contractions)):
        raise ValueError("Contraction selection must be an explicit unique node-ID list")
    if selected_nodes is None and not contractions:
        return {}
    if not isinstance(selected_nodes, dict):
        raise ValueError("Planar STEP selection must map node IDs to exact source asset hashes")
    if any(not isinstance(key, str) or not isinstance(value, str)
           or re.fullmatch(r"[a-f0-9]{64}", value) is None for key, value in selected_nodes.items()):
        raise ValueError("Planar STEP selection has an invalid node ID or SHA-256")
    if not set(contractions) <= set(selected_nodes):
        raise ValueError("Contraction nodes must be explicitly selected source-bound STEP sheets")
    nodes = {node["id"]: node for node in simir.get("nodes", [])}
    if len(nodes) != len(simir.get("nodes", [])) or not set(selected_nodes) <= set(nodes):
        raise ValueError("Planar STEP selection has missing or ambiguous source nodes")
    frames = {frame["id"]: frame for frame in simir.get("frames", [])}
    directory = Path(input_dir).resolve(strict=True)
    result = {}
    for node_id, expected_sha in selected_nodes.items():
        node = nodes[node_id]
        geometry = node.get("geometry", {})
        asset = geometry.get("asset", {})
        if (geometry.get("kind") != "imported_asset" or asset.get("format") != "step"
                or geometry.get("asset_sha256") != expected_sha
                or type(geometry.get("expected_imported_object_count")) is not int
                or geometry.get("expected_imported_object_count") != 1
                or geometry.get("expected_imported_object_types") != ["sheet"]):
            raise ValueError("Planar STEP selection lacks the exact source single-sheet/hash contract")
        translation = asset.get("import_transform", {})
        if (not isinstance(translation, dict) or set(translation) - {"translation"}
                or translation.get("translation", [0, 0, 0]) != [0, 0, 0]
                or backend.frame_transform_operations(frames, node.get("frame"), simir)):
            raise ValueError("Planar STEP pilot requires identity source and import transforms")
        if any(relation.get("kind", "").startswith("boolean_")
               and node_id in (relation.get("source"), relation.get("target"))
               for relation in simir.get("relations", [])):
            raise ValueError("Planar STEP pilot does not support later Boolean changes to its sheet")
        path = Path(asset.get("path", ""))
        if path.is_absolute():
            raise ValueError("Planar STEP asset must be relative to its bound input directory")
        path = (directory / path).resolve(strict=True)
        if not path.is_relative_to(directory) or path.suffix.casefold() not in {".step", ".stp"}:
            raise ValueError("Planar STEP asset escapes its input directory or has the wrong suffix")
        raw = path.read_bytes()
        if type(geometry.get("asset_byte_count")) is not int or geometry.get("asset_byte_count") != len(raw):
            raise ValueError("Planar STEP asset size differs from the source")
        plan = extract_planar_step(raw, expected_sha256=expected_sha, model_unit=simir["units"]["length"])
        result[node_id] = {"node_id": node_id, "asset_path": str(path), "plan": plan,
                           "readback_policy": {"schema": "metaclaw.planar-native-readback-policy/2", "encoding": planar_protocol.ENCODING,
                               "allow_source_uncertainty_contractions": node_id in contractions,
                               "source_asset_sha256": expected_sha,
                               "position_budget_model_decimal": plan["source_uncertainty_model_decimal"]},
                           "external_transforms": [], "later_booleans": [],
                           "source_description_modified": False}
    return result


def _allow_contractions(binding):
    planar_protocol.require_current(binding["plan"], planar_protocol.PLAN_SCHEMA)
    policy = binding.get("readback_policy")
    if (not isinstance(policy, dict) or set(policy) != {"schema", "encoding", "allow_source_uncertainty_contractions",
            "source_asset_sha256", "position_budget_model_decimal"}
            or policy.get("schema") != "metaclaw.planar-native-readback-policy/2"
            or policy.get("encoding") != planar_protocol.ENCODING
            or type(policy.get("allow_source_uncertainty_contractions")) is not bool
            or policy["source_asset_sha256"] != binding["plan"]["asset_sha256"]
            or policy["position_budget_model_decimal"] != binding["plan"]["source_uncertainty_model_decimal"]):
        raise ValueError("Readback policy changed the source-bound geometry budget")
    return policy["allow_source_uncertainty_contractions"]


def capture_rejected_sheet(hfss, name, output_dir):
    """Retain geometry for a rejected native readback; never grant acceptance.

    Export only the named already-created sheet. Failure of this secondary
    diagnostic must not replace the original native geometry error.
    """
    from .planar_native import _inventory, _name
    result = {"schema": "metaclaw.rejected-planar-step-export/1", "assignment": name,
              "status": "failed", "verified": False, "geometry_acceptance_granted": False,
              "solve_performed": False, "project_saved": False}
    try:
        _name(name)
        before = _inventory(hfss.modeler.oeditor)
        if before.get(name) != "Sheets":
            raise ValueError("Rejected export requires the original named sheet")
        root = Path(output_dir).resolve(strict=True)
        folder = root / "rejected-planar" / name
        folder.mkdir(parents=True, exist_ok=False)
        path = folder / "native.step"
        result["path"] = str(path)
        exported = hfss.modeler.export_3d_model("native", str(folder), ".step",
                                              assignment_to_export=[name])
        if exported is not True:
            raise ValueError("Native STEP export did not return success")
        if not path.is_file() or path.is_symlink() or not 0 < path.stat().st_size <= 2 * 1024 * 1024:
            raise ValueError("Native STEP export is absent or exceeds the diagnostic bound")
        with path.open("rb") as stream:
            if not stream.read(128).lstrip().startswith(b"ISO-10303-21;"):
                raise ValueError("Native export lacks a STEP exchange header")
        if _inventory(hfss.modeler.oeditor) != before:
            raise ValueError("Native object inventory changed during diagnostic export")
        result.update(status="captured_unverified", bytes=path.stat().st_size,
                      native_inventory_unchanged=True)
    except Exception as exc:
        result["error"] = {"type": type(exc).__name__, "message": str(exc)}
    return result


def make_importer(binding, *, backend, output_dir=None):
    """Return a code callback for the existing material/body registration path."""
    def create(hfss, node, asset_path, import_call):
        from .planar_native import create_sheet
        if (node.get("id") != binding["node_id"]
                or Path(asset_path).resolve(strict=True) != Path(binding["asset_path"])
                or hashlib.sha256(Path(asset_path).read_bytes()).hexdigest() != binding["plan"]["asset_sha256"]):
            raise RuntimeError("Selected planar STEP asset changed before native construction")
        try:
            receipt = create_sheet(hfss, binding["plan"], name=backend.safe_name(binding["node_id"]),
                allow_source_uncertainty_contractions=_allow_contractions(binding))
        except Exception as exc:
            diagnostic = getattr(exc, "native_geometry_diagnostic", None)
            if (output_dir is not None and isinstance(diagnostic, dict)
                    and diagnostic.get("reason") in {"bounds_mismatch", "edge_count_mismatch"}):
                diagnostic["rejected_native_step"] = capture_rejected_sheet(
                    hfss, backend.safe_name(binding["node_id"]), output_dir)
            raise
        return {**receipt, "planar_step_binding": binding,
                "source_import_options": import_call, "native_cad_import_called": False}
    return create


def verify_reopened(project, geometry_records):
    """Check the actual freshly reopened sheet boundary, area and hole geometry."""
    selected = []
    for record in geometry_records:
        alternate = record.get("import_registration", {}).get("alternate_construction")
        if alternate is not None:
            if isinstance(alternate,dict) and 'original_cad_binding' in alternate:
                from .original_cad import SCHEMA
                if alternate.get('schema') != SCHEMA or alternate.get('verified') is not True:
                    raise RuntimeError('Unexpected original analytic CAD receipt')
                # Whole analytic boundary exports are checked independently after reopening.
                continue
            if isinstance(alternate, dict) and "stl_facet_binding" in alternate:
                from .stl_recovery import SCHEMA
                if alternate.get("schema") != SCHEMA or alternate.get("verified") is not True:
                    raise RuntimeError("Unexpected alternate STL geometry receipt")
                # Independently checked by stl_recovery.verify_reopened in the same worker.
                continue
            if not isinstance(alternate, dict) or "planar_step_binding" not in alternate:
                raise RuntimeError("Unexpected alternate geometry receipt")
            planar_protocol.require_current(alternate, "metaclaw.native-planar-sheet-construction/2")
            _allow_contractions(alternate["planar_step_binding"])
            selected.append(alternate)
    if not selected:
        return {"schema":"metaclaw.reopened-planar-sheets/2","encoding":planar_protocol.ENCODING,"verified": True, "selected_count": 0, "sheets": [], "solve_performed": False}
    from .planar_native import verify_native_sheet
    designs = list(project.GetDesigns())
    if len(designs) != 1 or str(designs[0].GetDesignType()) != "HFSS":
        raise RuntimeError("Planar verification requires exactly one reopened HFSS design")
    editor = designs[0].SetActiveEditor("3D Modeler")
    records = [verify_native_sheet(editor, row["planar_step_binding"]["plan"], name=row["assignment"],
                   allow_source_uncertainty_contractions=_allow_contractions(row["planar_step_binding"]))
               for row in selected]
    return {"schema":"metaclaw.reopened-planar-sheets/2","encoding":planar_protocol.ENCODING,"verified": True, "boundary_samples_verified": True,
            "spatial_geometry_verified": all(row.get("spatial_geometry_verified") is True for row in records),
            "native_curve_type_verified": all(row.get("native_curve_type_verified") is True for row in records),
            "continuous_edge_shape_verified": all(row.get("continuous_edge_shape_verified") is True for row in records),
            "native_face_orientation_verified": False, "orientation_observation_gap": True,
            "selected_count": len(records), "sheets": records,
            "scope": "fresh_native_sheet_endpoints_connectivity_lengths_area_bounds_and_holes", "solve_performed": False}
