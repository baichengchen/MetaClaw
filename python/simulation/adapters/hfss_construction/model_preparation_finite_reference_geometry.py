"""Retain verified finite guard bodies in the existing preparation lowering.

Only the two declared guard-stock families are admitted.  The caller opens a
distinct mutable stock copy and supplies the EM preflight taken before any
physical deletion.  This helper never opens, closes, solves, repairs or joins a
project.  Saved/reopened full connected-volume verification remains mandatory.
"""
from __future__ import annotations

from collections.abc import Mapping
from copy import deepcopy
from pathlib import Path

from . import model_preparation_geometry as geometry
from .batch_worker import no_reparse


SCHEMA = "metaclaw.hfss.finite-reference-geometry/1"
PREFLIGHT_SCHEMA = "metaclaw.hfss.finite-reference-preflight/1"
GUARD_IDS = ("NE_LOWER", "NE_UPPER", "SW_LOWER", "SW_UPPER",
             "NW_LOWER", "NW_UPPER", "SE_LOWER", "SE_UPPER")
FAMILIES = {
    "FINITE_BASELINE": frozenset(f"FINITE_STB{index:02d}" for index in range(7)),
    "FINITE_DMP00": frozenset([*(f"FINITE_DMP{index:02d}" for index in range(7)),
                               *(f"FINITE_CLD{index:02d}" for index in range(1, 7))]),
}


def _require(condition, message):
    if not condition:
        raise ValueError("HFSS finite guard reference: " + message)


def _asset_map(canonical):
    assets = canonical.get("geometry_assets")
    _require(isinstance(assets, list) and len(assets) >= len(GUARD_IDS)
             and all(isinstance(asset, Mapping) for asset in assets), "complete finite asset roster required")
    ids = [asset.get("asset_id") for asset in assets]
    _require(all(isinstance(asset_id, str) for asset_id in ids) and len(set(ids)) == len(ids)
             and tuple(ids[:len(GUARD_IDS)]) == GUARD_IDS,
             "the eight ordered guard asset identities are required")
    return {asset["asset_id"]: asset for asset in assets}


def validate_guard_reuse_contract(canonical, source_canonical):
    """Pure family, source declaration, role and installed-pose admission."""
    for spec in (canonical, source_canonical):
        _require(spec.get("schema") == "metaclaw.hfss_model_preparation/1"
                 and spec.get("model_kind") == "finite_four_rotor_guard_static_scattering",
                 "only the declared finite guard contract is supported")
    _require(canonical.get("model_id") in FAMILIES.get(source_canonical.get("model_id"), ()),
             "target does not belong to the declared source guard-stock family")
    target, source = _asset_map(canonical), _asset_map(source_canonical)
    for role in ("conductive_pla", "air"):
        _require(role in canonical.get("materials", {})
                 and canonical["materials"][role] == source_canonical.get("materials", {}).get(role),
                 "inherited guard or air material declarations differ")
    for asset_id in GUARD_IDS:
        requested, donor = target[asset_id], source[asset_id]
        _require({key: value for key, value in requested.items() if key != "path"}
                 == {key: value for key, value in donor.items() if key != "path"},
                 "guard geometry, role or one-time installed transform differs: " + asset_id)
        _require(requested.get("format") == "stl" and requested.get("length_unit") == "mm"
                 and requested.get("material_role") == "conductive_pla"
                 and requested.get("model") is True and requested.get("solve_inside") is True
                 and type(requested.get("transform_application_count")) is int
                 and requested["transform_application_count"] == 1,
                 "guard inheritance requires original millimetre cPLA modeled solids")
        geometry.matrix_operations(requested["transform_matrix4x4"])
    return {"source_model_id": source_canonical["model_id"], "target_model_id": canonical["model_id"],
            "guard_asset_ids": list(GUARD_IDS),
            "target_additional_asset_ids": [key for key in target if key not in GUARD_IDS],
            "source_additional_asset_ids": [key for key in source if key not in GUARD_IDS]}


def _identity(path):
    stat = path.stat()
    return [stat.st_dev, stat.st_ino, stat.st_size, stat.st_mtime_ns, stat.st_ctime_ns]


def _bound_stl(path):
    _require(isinstance(path, (str, Path)) and Path(path).is_absolute(), "bound guard STL path must be absolute")
    path = no_reparse(Path(path)).resolve(strict=True)
    _require(path.is_file() and path.suffix.casefold() == ".stl" and path.stat().st_nlink == 1
             and 0 < path.stat().st_size <= geometry.MAX_STL_BYTES, "bound guard STL must be a bounded regular file")
    return path


def _compare_guard_bytes(source_path, target_path):
    source, target = _bound_stl(source_path), _bound_stl(target_path)
    before = {str(path): _identity(path) for path in (source, target)}
    _require(before[str(source)][2] == before[str(target)][2], "guard source byte lengths differ")
    compared = 0
    with source.open("rb") as donor, target.open("rb") as requested:
        while True:
            left, right = donor.read(1024 * 1024), requested.read(1024 * 1024)
            _require(left == right, "guard source bytes differ")
            compared += len(left)
            if not left:
                break
    _require(all(_identity(_bound_stl(path)) == identity for path, identity in before.items()),
             "guard source identity changed during complete byte comparison")
    return {"donor_bound_source_path": str(source), "target_bound_source_path": str(target),
            "compared_bytes": compared, "complete_byte_equality_verified": True,
            "source_file_identities": before, "source_geometry_modified": False}


def _mapping_rows(envelope):
    _require(isinstance(envelope, Mapping) and isinstance(envelope.get("assets"), list), "asset mapping envelope required")
    return envelope["assets"]


def _names(rows):
    result = []
    for row in rows:
        names = row.get("object_names")
        _require(isinstance(names, list) and names and all(isinstance(name, str) and name for name in names),
                 "every source asset must retain all mapped native names")
        result.extend(names)
    _require(len(result) == len(set(result)), "native source objects are duplicated across assets")
    return result


def _verify_preflight(canonical, reference, preflight):
    _require(isinstance(reference, Mapping) and isinstance(preflight, Mapping)
             and preflight.get("schema") == PREFLIGHT_SCHEMA
             and preflight.get("target_model_id") == canonical.get("model_id"), "target-bound finite EM preflight required")
    source, receipt = reference.get("canonical"), reference.get("preparation_receipt")
    _require(isinstance(source, Mapping) and isinstance(receipt, Mapping)
             and preflight.get("source_canonical") == source
             and preflight.get("source_preparation_receipt") == receipt, "preflight differs from the bound source evidence")
    contract = validate_guard_reuse_contract(canonical, source)
    _require(receipt.get("case_id") == source["model_id"] and all(receipt.get(key) is True for key in
             ("accepted", "native_saved", "native_reopened", "retained_native_saved", "retained_native_reopen_verified")),
             "source lacks accepted retained native save/reopen evidence")
    source_mapping = receipt.get("construction_geometry", {}).get("asset_mapping")
    rows = _mapping_rows(source_mapping)
    _require([row.get("asset_id") for row in rows] == list(_asset_map(source)), "complete ordered donor asset mapping required")
    guard = [row for row in rows if row["asset_id"] in GUARD_IDS]
    deletion = [row for row in rows if row["asset_id"] not in GUARD_IDS]
    _require(all(type(row.get("applied_transform_count")) is int and row["applied_transform_count"] == 1
                 and row.get("asset_path") == _asset_map(source)[row["asset_id"]]["path"] for row in guard),
             "inherited guard history requires the original source identity and exactly one recorded transform")
    _require(_mapping_rows(preflight.get("guard_asset_mapping")) == guard
             and _mapping_rows(preflight.get("deletion_asset_mapping")) == deletion,
             "preflight guard/deletion mapping differs from receipt-mapped physical objects")
    guards, deletes = _names(guard), _names(deletion)
    _require(preflight.get("guard_names") == guards and preflight.get("deletion_names") == deletes
             and not set(guards).intersection(deletes), "preflight guard/deletion name coverage differs")
    # Historical connectivity is inherited from an accepted donor; current
    # construction observations explicitly defer it to the final saved reopen.
    geometry.verify_geometry_readback(source, source_mapping, receipt.get("retained_geometry", {}))
    current = preflight.get("copied_source_geometry_readback", {})
    geometry.verify_geometry_readback(source, source_mapping, current, require_connected_components=False)
    inventory = preflight.get("source_native_inventory")
    nonphysical = preflight.get("nonphysical_names")
    from .model_preparation_em import expected_nonphysical_object_names
    expected_nonphysical = expected_nonphysical_object_names(source)
    _require(expected_nonphysical == expected_nonphysical_object_names(canonical)
             and nonphysical == expected_nonphysical and isinstance(inventory, dict)
             and inventory == current.get("native_inventory")
             and set(inventory) == set(guards + deletes + nonphysical)
             and len(inventory) == len(guards) + len(deletes) + len(nonphysical),
             "exact donor physical and nonphysical inventory coverage required")
    observations = [body for asset in current["assets"] if asset["asset_id"] in GUARD_IDS for body in asset["objects"]]
    _require(preflight.get("guard_native_observations") == observations, "preflight guard native observations differ")
    proof = preflight.get("copied_source_em_readback", {})
    _require(all(proof.get(key) is True for key in ("native_registry_verified", "saved_boundary_source_values_verified",
             "setup_mesh_semantics_verified"))
             and proof.get("saved_report_expression_source_semantics_require_additional_readback") is False
             and isinstance(preflight.get("loss_definition_removal_events"), list),
             "source EM definitions must be verified before deleting physical parts")
    return source, receipt, contract, guard, deletes, observations


def prepare_finite_reference_geometry(hfss, canonical, reference, *, preflight, backend=None,
                                      asset_paths=None, geometry_checkpoint_path=None,
                                      component_probe_strategy="clipboard_clone"):
    """Keep source-identical guards, replace only mapped donor attachments.

    The ordinary geometry helper imports target attachments and applies their
    declared transforms once.  Guard trace fields remain the original donor
    proof, explicitly marked inherited rather than newly executed.
    """
    diagnostic = {"schema": SCHEMA, "target_model_id": canonical.get("model_id"), "accepted": False,
                  "stage": "validate_preflight", "analyze_calls": 0, "guard_transform_calls_performed": 0}
    try:
        geometry._component_probe_options(component_probe_strategy)
        source, receipt, contract, guard_rows, deletion_names, originals = _verify_preflight(canonical, reference, preflight)
        diagnostic["contract"] = contract
        additional = deepcopy(canonical)
        additional["geometry_assets"] = [asset for asset in additional["geometry_assets"] if asset["asset_id"] not in GUARD_IDS]
        _require(additional["geometry_assets"], "target finite attachment roster is empty")
        _require(isinstance(asset_paths, Mapping), "staged target asset paths are required for reference inheritance")
        geometry.preflight_stl_imports(additional["geometry_assets"], asset_paths)
        _require(hfss.modeler.oeditor.GetModelUnits() == "mm", "native finite reference units must remain millimetres")
        from .model_preparation_saved_attributes import native_project_path
        current_path = native_project_path(hfss, preflight.get("current_project_path"))
        _require(Path(preflight.get("current_project_path", "")).resolve() == current_path.resolve(),
                 "preflight native project identity changed")
        for key in ("project_path", "retained_project_path", "retained_native_project_path"):
            recorded = receipt.get(key)
            if recorded is not None:
                _require(isinstance(recorded, (str, Path)) and Path(recorded).is_absolute(),
                         "source project provenance must be absolute")
                original = no_reparse(Path(recorded))
                _require(original.resolve() != current_path.resolve()
                         and (not original.exists() or not current_path.samefile(original)),
                         "refusing to replace geometry in an original source project")
        inventory_before = geometry._native_inventory(hfss)
        _require(inventory_before == preflight["source_native_inventory"], "native donor inventory changed after EM preflight")
        guard_names = _names(guard_rows)
        _require([geometry._observe_object(hfss, name, inventory_before) for name in guard_names] == originals,
                 "native guard identities, roles or geometry changed after preflight")
        donor_paths = reference.get("guard_source_paths")
        required_paths = {source_asset["path"] for source_asset in source["geometry_assets"] if source_asset["asset_id"] in GUARD_IDS}
        _require(isinstance(donor_paths, Mapping) and set(donor_paths) == required_paths,
                 "exact frozen donor guard source path mapping required")
        source_assets, target_assets = _asset_map(source), _asset_map(canonical)
        proofs, summaries, file_states, pairs = [], {}, {}, {}
        diagnostic["stage"] = "verify_guard_source_bytes"
        inherited = []
        for row in guard_rows:
            asset_id = row["asset_id"]
            donor, target = source_assets[asset_id], target_assets[asset_id]
            _require(target["path"] in asset_paths, "target guard source is absent from staged paths")
            pair = (str(donor_paths[donor["path"]]), str(asset_paths[target["path"]]))
            diagnostic["current_guard_asset_id"] = asset_id
            diagnostic["current_guard_source_paths"] = {"donor": pair[0], "target": pair[1]}
            if pair not in pairs:
                pairs[pair] = len(proofs)
                proof = _compare_guard_bytes(*pair)
                proofs.append(proof)
                file_states.update(proof["source_file_identities"])
            proof_index = pairs[pair]
            target_path = proofs[proof_index]["target_bound_source_path"]
            if target_path not in summaries:
                summaries[target_path] = geometry.source_stl_summary(target_path)
            _require(summaries[target_path] == row.get("source_geometry"),
                     "frozen target guard topology differs from the inherited original source proof")
            inherited_row = deepcopy(row)
            inherited_row.update(asset_path=target["path"], source_geometry=deepcopy(summaries[target_path]),
                inheritance={"source_case_id": source["model_id"], "source_asset_path": donor["path"],
                    "source_retained_project_path": receipt.get("retained_project_path"),
                    "bound_donor_asset_path": proofs[proof_index]["donor_bound_source_path"],
                    "bound_target_asset_path": target_path, "byte_equality_evidence_index": proof_index,
                    "native_import_registration_origin": "inherited_source_receipt",
                    "native_transform_trace_origin": "inherited_source_receipt",
                    "native_import_calls_performed_in_this_transaction": False,
                    "native_transform_calls_performed_in_this_transaction": False,
                    "cumulative_transform_application_count": 1,
                    "original_guard_native_ids_preserved": True})
            inherited.append(inherited_row)
        diagnostic["guard_byte_equality_evidence"] = proofs
        _require(all(_identity(_bound_stl(path)) == identity for path, identity in file_states.items()),
                 "bound guard source changed before native geometry replacement")
        diagnostic.update(stage="delete_mapped_donor_attachments", deleted_source_object_names=[])
        if deletion_names:
            _require(hfss.modeler.delete(deletion_names) is True, "mapped donor attachment deletion failed")
        expected_remaining = {name: kind for name, kind in inventory_before.items() if name not in deletion_names}
        _require(geometry._native_inventory(hfss) == expected_remaining, "deleting mapped donor attachments changed other native objects")
        diagnostic["deleted_source_object_names"] = list(deletion_names)
        _require([geometry._observe_object(hfss, name, expected_remaining) for name in guard_names] == originals,
                 "native guard identity or geometry changed while deleting attachments")
        diagnostic["stage"] = "import_target_attachments"
        added = geometry.prepare_geometry(hfss, additional, backend=backend, asset_paths=asset_paths,
            geometry_checkpoint_path=geometry_checkpoint_path, defer_connected_component_verification=True,
            component_probe_strategy=component_probe_strategy)
        new_rows = _mapping_rows(added["asset_mapping"])
        _require([row.get("asset_id") for row in new_rows] == contract["target_additional_asset_ids"],
                 "target attachment mapping is incomplete or reordered")
        final_inventory = geometry._native_inventory(hfss)
        new_names = _names(new_rows)
        _require(set(final_inventory) == set(expected_remaining).union(new_names)
                 and not set(new_names).intersection(expected_remaining), "attachment import changed inherited inventory or introduced extras")
        _require([geometry._observe_object(hfss, name, final_inventory) for name in guard_names] == originals,
                 "native guard identity, role or installed pose changed during attachment imports")
        _require(all(_identity(_bound_stl(path)) == identity for path, identity in file_states.items()),
                 "bound guard source changed during native geometry replacement")
        mapping_by_id = {row["asset_id"]: row for row in inherited + new_rows}
        mapping = {"schema": geometry.SCHEMA, "assets": [mapping_by_id[asset["asset_id"]] for asset in canonical["geometry_assets"]],
                   "inventory_before": deepcopy(inventory_before), "inventory_after": final_inventory,
                   "source_stock_inheritance": {"schema": SCHEMA, **contract,
                       "guard_native_transform_calls_performed": 0, "guard_native_import_calls_performed": 0}}
        diagnostic["stage"] = "combined_deferred_native_readback"
        observed = geometry.readback_geometry(hfss, canonical, mapping, backend=backend,
            project_path=geometry_checkpoint_path, verify_connected_components=False,
            component_probe_strategy=component_probe_strategy)
        _require(observed.get("accepted") is True and observed.get("full_geometry_verified") is False
                 and observed.get("connected_components_verified") is False
                 and observed.get("connected_component_verification_pending") is True
                 and observed.get("unmapped_native_objects") == sorted(preflight["nonphysical_names"]),
                 "complete combined geometry requires exact physical coverage and explicit pending connectivity")
        post_geometry_path = native_project_path(hfss, (added.get("geometry_checkpoint") or {}).get("project_path", current_path))
        diagnostic.update(stage="complete", accepted=True, guard_native_identities_preserved=True,
                          post_geometry_project_path=str(post_geometry_path),
                          final_saved_reopen_full_connectivity_required=True)
        return {"schema": geometry.SCHEMA, "asset_mapping": mapping, "geometry_readback": observed,
                "geometry_checkpoint": deepcopy(added.get("geometry_checkpoint")),
                "material_readback": observed["material_readback"], "full_geometry_verified": False,
                "connected_component_verification_pending": True, "accepted": True, "analyze_calls": 0,
                "finite_reference_geometry": diagnostic}
    except Exception as error:
        diagnostic["error"] = str(error)
        error.hfss_finite_reference_geometry_diagnostic = deepcopy(diagnostic)
        raise
