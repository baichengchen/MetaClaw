"""No-launch guard-stock inheritance through the existing geometry lowerer."""
from copy import deepcopy
from pathlib import Path
import struct
import tempfile
from types import SimpleNamespace

import pytest

from simulation.adapters.hfss_construction import model_preparation_finite_reference_geometry as reuse
from simulation.adapters.hfss_construction import model_preparation_geometry as geometry
from simulation.adapters.hfss_construction import model_preparation_saved_attributes as saved
from simulation.adapters.hfss_construction.model_preparation_em import expected_nonphysical_object_names


IDENTITY = [[1., 0., 0., 0.], [0., 1., 0., 0.], [0., 0., 1., 0.], [0., 0., 0., 1.]]
PLA = {"eps_r_real": 3., "mu_r": 1., "conductivity_s_m": 10., "additional_dielectric_loss_tangent": 0.}
AIR = {"eps_r_real": 1., "mu_r": 1., "conductivity_s_m": 0., "loss_tangent": 0.}


def tetra(label):
    triangles = [((0, 0, 0), (0, 1, 0), (1, 0, 0)), ((0, 0, 0), (1, 0, 0), (0, 0, 1)),
                 ((0, 0, 0), (0, 0, 1), (0, 1, 0)), ((1, 0, 0), (0, 1, 0), (0, 0, 1))]
    data = label.encode().ljust(80, b"\0") + struct.pack("<I", len(triangles))
    for triangle in triangles:
        data += struct.pack("<12fH", 0., 0., 0., *(v for point in triangle for v in point), 0)
    return data


def material_records(_, canonical):
    records = {}
    for role, props in canonical["materials"].items():
        pending = role == "tpu"
        values = {**props, "additional_dielectric_loss_tangent": props.get("additional_dielectric_loss_tangent", props.get("loss_tangent"))}
        records[role] = {"native_name": geometry._native_material_name(role, pending), "wrapper_cache_used": False,
            "properties": {native: values[key] for key, native in geometry._PROPERTIES.items()},
            "readiness": "pending_geometry_only" if pending else "declared_assumption", "physical_values_asserted": not pending}
    return records


class Object:
    def __init__(self, modeler, name):
        self.row = modeler.objects[name]

    @property
    def solve_inside(self): return self.row["solve_inside"]

    @solve_inside.setter
    def solve_inside(self, value):
        self.row["solve_inside"] = value
        self.row["model"] = True  # Installed PyAEDT's promotion side effect.

    @property
    def is_model(self): return self.row["model"]

    @is_model.setter
    def is_model(self, value): self.row["model"] = value


class Modeler:
    def __init__(self):
        self.objects, self.events = {}, []
        self.oeditor = self

    def GetModelUnits(self): return "mm"
    def GetObjectsInGroup(self, group):
        kind = {"Solids": "solid", "Sheets": "sheet", "Lines": "line", "Unclassified": "unclassified"}[group]
        return [name for name, body in self.objects.items() if body["object_type"] == kind]

    def GetObjectBoundingBox(self, name): return sum(self.objects[name]["bounds_mm"], [])
    def GetObjectVolume(self, name): return self.objects[name]["volume_mm3"]
    def GetObjectIDByName(self, name): return self.objects[name]["object_id"]
    def GetFaceIDs(self, name): return list(range(1, self.objects[name]["face_count"] + 1))
    def GetPropertyValue(self, tab, name, key):
        body = self.objects[name]
        return body[{"Model": "model", "Material": "material", "Solve Inside": "solve_inside"}[key]]

    def __getitem__(self, name): return Object(self, name)
    def delete(self, names):
        self.events.append(("delete", list(names)))
        for name in names: del self.objects[name]
        return True


class Backend:
    def __init__(self): self.events = []
    def ensure_material(self, *args): pass
    def create_imported_cad(self, hfss, node, _, materials, units, simir, directory):
        self.events.append(("import", node["id"]))
        name = "New_" + node["id"]
        summary = geometry.source_stl_summary(node["geometry"]["asset"]["path"])
        role = node["material_slots"][0]["material_id"]
        hfss.modeler.objects[name] = {"object_name": name, "object_id": 1000 + len(self.events), "object_type": "solid",
            "bounds_mm": summary["bounds_mm"], "volume_mm3": summary["volume_mm3"], "face_count": 4,
            "face_id_roster_retained": False, "material": geometry._native_material_name(role, role == "tpu"),
            "model": True, "solve_inside": True, "wrapper_cache_used": False, "face_count_readback_api": "oeditor.GetFaceIDs"}
        return {"imported_names": [name], "verified": True}

    def apply_transform_operations(self, hfss, names, operations, units):
        self.events.append(("transform", list(names), deepcopy(operations)))
        for op in operations:
            assert op["operation"] == "move"
            for name in names:
                hfss.modeler.objects[name]["bounds_mm"] = [[point[i] + op["vector"][i] for i in range(3)]
                                                          for point in hfss.modeler.objects[name]["bounds_mm"]]
        return [{**deepcopy(operation), "return_value": True} for operation in operations]


def asset(asset_id, path, matrix, role="conductive_pla"):
    summary = geometry.source_stl_summary(path)
    return {"asset_id": asset_id, "path": str(path), "format": "stl", "length_unit": "mm", "material_role": role,
        "source_bounds_mm": summary["bounds_mm"], "expected_bounds_mm": geometry.transformed_bounds(summary["bounds_mm"], matrix),
        "expected_connected_solids": 1, "expected_native_object_count": None, "expected_volume_mm3": summary["volume_mm3"],
        "source_triangle_count": 4, "transform_matrix4x4": deepcopy(matrix), "transform_application_count": 1,
        "bounds_tolerance_mm": 1e-4, "volume_relative_tolerance": 1e-4, "model": role != "tpu", "solve_inside": True}


def observation(hfss, canonical, mapping, *, connected):
    rows = []
    for spec, mapped in zip(canonical["geometry_assets"], mapping["assets"]):
        body = deepcopy(hfss.modeler.objects[mapped["object_names"][0]])
        pieces = [{key: deepcopy(body[key]) for key in ("object_name", "object_id", "object_type", "bounds_mm", "volume_mm3")}]
        rows.append({"asset_id": spec["asset_id"], "objects": [body], "bounds_mm": body["bounds_mm"], "volume_mm3": body["volume_mm3"],
                     "component_probes": [{"components": pieces, "component_count": 1, "cleanup_verified": True,
                                            "originals_modified": False}] if connected else None,
                     "connected_solid_count": 1 if connected else None})
    raw = {"schema": geometry.SCHEMA, "units": "mm", "analyze_calls": 0, "native_inventory": geometry._native_inventory(hfss),
           "assets": rows, "material_readback": material_records(hfss, canonical), "connected_components_verified": connected,
           "connected_component_verification_pending": not connected}
    return geometry.verify_geometry_readback(canonical, mapping, raw, require_connected_components=connected)


@pytest.fixture
def scenario(monkeypatch):
    scratch = Path(__file__).parents[2] / "tmp"
    scratch.mkdir(exist_ok=True)
    with tempfile.TemporaryDirectory(prefix="hfss-finite-stock-", dir=scratch) as folder:
        root = Path(folder)
        monkeypatch.setattr(geometry, "readback_materials", material_records)
        monkeypatch.setattr(geometry, "_components", lambda *a, **k: pytest.fail("construction must not repeat connected probes"))
        monkeypatch.setattr(saved, "saved_attribute_context", lambda hfss, project_path=None: {"project_path": project_path})
        def read_attributes(hfss, name, context):
            body = hfss.modeler.objects[name]
            return {"saved_geometry_identity_verified": True, "saved_nonmodel_flag_verified": True,
                "native_object_id": body["object_id"], "material": body["material"], "solve_inside": body["solve_inside"],
                "native_setters_used": False}
        monkeypatch.setattr(saved, "read_saved_object_attributes", read_attributes)
        def build(source_id="FINITE_BASELINE", target_id="FINITE_STB00", pending=False):
            paths, donor_paths, donor_guards, target_guards = {}, {}, [], []
            for index, asset_id in enumerate(reuse.GUARD_IDS):
                donor = root / f"guard-donor-{index % 4}.stl"
                target = root / f"guard-target-{index % 4}.stl"
                donor.write_bytes(tetra(str(index % 4))); target.write_bytes(donor.read_bytes())
                matrix = deepcopy(IDENTITY); matrix[0][3] = index * 3.
                donor_guards.append(asset(asset_id, donor, matrix)); target_guards.append(asset(asset_id, target, matrix))
                donor_paths[str(donor)] = str(donor); paths[str(target)] = str(target)
            source = {"schema": "metaclaw.hfss_model_preparation/1", "model_id": source_id,
                "model_kind": "finite_four_rotor_guard_static_scattering", "materials": {"conductive_pla": deepcopy(PLA), "air": deepcopy(AIR)},
                "geometry_assets": donor_guards, "interior_field_sampling": {"regions": [{}, {}, {}, {}], "diagnostic_z_planes_mm": [20, 30, 40]}}
            canonical = deepcopy(source); canonical.update(model_id=target_id, geometry_assets=target_guards)
            for key in (["GASKETS", "SLEEVES", "WASHERS"] if source_id == "FINITE_DMP00" else []):
                path = root / ("donor-" + key + ".stl"); path.write_bytes(tetra(key))
                source["geometry_assets"].append(asset(key, path, IDENTITY))
            for key in (["GASKETS", "SLEEVES", "WASHERS"] if source_id == "FINITE_DMP00" else ["STOCKBRIDGE"]):
                path = root / ("target-" + key + ".stl"); path.write_bytes(tetra(key)); paths[str(path)] = str(path)
                canonical["geometry_assets"].append(asset(key, path, IDENTITY, "tpu" if pending else "conductive_pla"))
            if pending: canonical["materials"]["tpu"] = dict.fromkeys(PLA)
            modeler = Modeler()
            project = root / "working.aedt"; project.write_text("owned mutable test project")
            native_project = SimpleNamespace(GetName=lambda: project.stem, GetPath=lambda: str(project.parent))
            hfss = SimpleNamespace(modeler=modeler, oproject=native_project,
                materials=SimpleNamespace(exists_material=lambda name: True, add_material=lambda name: True))
            def save(path):
                destination = Path(path); destination.write_text("owned saved geometry checkpoint")
                native_project.GetName = lambda: destination.stem
                native_project.GetPath = lambda: str(destination.parent)
                return True
            hfss.save_project = save
            rows = []
            for index, spec in enumerate(source["geometry_assets"]):
                name = "Guard_" + spec["asset_id"] if spec["asset_id"] in reuse.GUARD_IDS else "Donor_" + spec["asset_id"]
                modeler.objects[name] = {"object_name": name, "object_id": index + 1, "object_type": "solid",
                    "bounds_mm": spec["expected_bounds_mm"], "volume_mm3": spec["expected_volume_mm3"], "face_count": 4,
                    "face_id_roster_retained": False, "face_count_readback_api": "oeditor.GetFaceIDs", "wrapper_cache_used": False,
                    "material": "mh81_conductive_pla", "model": True, "solve_inside": True}
                rows.append({"asset_id": spec["asset_id"], "asset_path": spec["path"], "imported_asset_path": spec["path"],
                    "object_names": [name], "material_role": "conductive_pla", "transform_matrix4x4": deepcopy(spec["transform_matrix4x4"]),
                    "applied_transform_count": 1, "native_transform_trace": [{**op, "return_value": True} for op in geometry.matrix_operations(spec["transform_matrix4x4"])],
                    "source_geometry": geometry.source_stl_summary(spec["path"]), "import_registration": {"historical_original_import": True}})
            for index, name in enumerate(expected_nonphysical_object_names(source)):
                modeler.objects[name] = {"object_name": name, "object_id": 9000 + index, "object_type": "solid"}
            mapping = {"schema": geometry.SCHEMA, "assets": rows}
            current = observation(hfss, source, mapping, connected=False)
            retained = observation(hfss, source, mapping, connected=True)
            receipt = {"case_id": source_id, "accepted": True, "native_saved": True, "native_reopened": True,
                "retained_native_saved": True, "retained_native_reopen_verified": True, "retained_project_path": str(root / "immutable-donor.aedt"),
                "construction_geometry": {"asset_mapping": mapping}, "retained_geometry": retained}
            reference = {"canonical": source, "preparation_receipt": receipt, "guard_source_paths": donor_paths}
            guards, deletes = rows[:8], rows[8:]
            preflight = {"schema": reuse.PREFLIGHT_SCHEMA, "source_canonical": deepcopy(source), "source_preparation_receipt": deepcopy(receipt),
                "target_model_id": target_id, "source_native_inventory": geometry._native_inventory(hfss),
                "guard_asset_mapping": {"assets": deepcopy(guards)}, "deletion_asset_mapping": {"assets": deepcopy(deletes)},
                "guard_names": [row["object_names"][0] for row in guards], "deletion_names": [row["object_names"][0] for row in deletes],
                "guard_native_observations": [deepcopy(row["objects"][0]) for row in current["assets"][:8]],
                "nonphysical_names": expected_nonphysical_object_names(source), "copied_source_geometry_readback": current,
                "copied_source_em_readback": {"native_registry_verified": True, "saved_boundary_source_values_verified": True,
                    "setup_mesh_semantics_verified": True, "saved_report_expression_source_semantics_require_additional_readback": False},
                "loss_definition_removal_events": [], "current_project_path": str(project)}
            return SimpleNamespace(root=root, canonical=canonical, reference=reference, preflight=preflight,
                                   paths=paths, hfss=hfss, backend=Backend(), checkpoint=root / "checkpoint.aedt")
        yield build


def run(case, **kwargs):
    return reuse.prepare_finite_reference_geometry(case.hfss, case.canonical, case.reference, preflight=case.preflight,
        backend=case.backend, asset_paths=case.paths, geometry_checkpoint_path=case.checkpoint, **kwargs)


def test_stockbridge_keeps_all_guards_and_never_replays_their_transforms(scenario):
    case = scenario(); before = deepcopy(case.hfss.modeler.objects)
    canonical_before, reference_before = deepcopy(case.canonical), deepcopy(case.reference)
    result = run(case, component_probe_strategy="native_duplicate_translate")
    assert case.backend.events == [("import", "STOCKBRIDGE"), ("transform", ["New_STOCKBRIDGE"], [])]
    assert case.hfss.modeler.events == []
    for name in case.preflight["guard_names"]: assert case.hfss.modeler.objects[name] == before[name]
    assert result["full_geometry_verified"] is False and result["connected_component_verification_pending"] is True
    assert result["geometry_readback"]["component_probe_strategy"] == "native_duplicate_translate"
    assert result["finite_reference_geometry"]["final_saved_reopen_full_connectivity_required"] is True
    assert Path(result["finite_reference_geometry"]["post_geometry_project_path"]) == Path(case.preflight["current_project_path"])
    assert result["geometry_readback"]["unmapped_native_objects"] == sorted(case.preflight["nonphysical_names"])
    for inherited in result["asset_mapping"]["assets"][:8]:
        original = next(row for row in reference_before["preparation_receipt"]["construction_geometry"]["asset_mapping"]["assets"] if row["asset_id"] == inherited["asset_id"])
        assert inherited["native_transform_trace"] == original["native_transform_trace"]
        assert inherited["applied_transform_count"] == 1
        assert inherited["inheritance"]["native_transform_calls_performed_in_this_transaction"] is False
        assert inherited["imported_asset_path"] == original["imported_asset_path"]
    assert case.canonical == canonical_before and case.reference == reference_before


@pytest.mark.parametrize("target_id,pending", [("FINITE_DMP00", False), ("FINITE_DMP01", True), ("FINITE_CLD06", True)])
def test_mapped_donor_attachments_replaced_with_target_material_roles(scenario, target_id, pending):
    case = scenario("FINITE_DMP00", target_id, pending)
    result = run(case)
    assert case.hfss.modeler.events == [("delete", ["Donor_GASKETS", "Donor_SLEEVES", "Donor_WASHERS"])]
    assert [entry[1] for entry in case.backend.events if entry[0] == "import"] == ["GASKETS", "SLEEVES", "WASHERS"]
    for name in ("New_GASKETS", "New_SLEEVES", "New_WASHERS"):
        body = case.hfss.modeler.objects[name]
        assert body["model"] is not pending and body["solve_inside"] is True
        assert body["material"] == (geometry.PENDING_TPU if pending else "mh81_conductive_pla")
    assert (result["geometry_checkpoint"] is not None) is pending
    if pending:
        assert Path(result["finite_reference_geometry"]["post_geometry_project_path"]) == case.checkpoint
        assert result["geometry_checkpoint"]["project_path"] == str(case.checkpoint)
    assert result["material_readback"].get("tpu", {}).get("physical_values_asserted", False) is False


@pytest.mark.parametrize("failure", ["wrong_family", "guard_transform", "guard_material", "guard_flag", "guard_count", "material_values",
    "missing_donor_path", "missing_target_path", "different_bytes", "different_length", "stale_preflight", "wrong_target", "wrong_names",
    "extra_native", "changed_guard_id", "historical_double_transform", "historical_boolean_transform", "unverified_connectivity", "unverified_em", "incomplete_deletion"])
def test_invalid_inheritance_rejects_before_native_deletion_or_import(scenario, failure):
    case = scenario("FINITE_DMP00", "FINITE_DMP01", True)
    if failure == "wrong_family": case.canonical["model_id"] = "FINITE_STB00"
    elif failure == "guard_transform": case.canonical["geometry_assets"][0]["transform_matrix4x4"][0][3] += 1
    elif failure == "guard_material": case.canonical["geometry_assets"][0]["material_role"] = "tpu"
    elif failure == "guard_flag": case.canonical["geometry_assets"][0]["model"] = False
    elif failure == "guard_count": case.canonical["geometry_assets"][0]["expected_connected_solids"] = 2
    elif failure == "material_values": case.canonical["materials"]["conductive_pla"]["conductivity_s_m"] = 0
    elif failure == "missing_donor_path": case.reference["guard_source_paths"].pop(next(iter(case.reference["guard_source_paths"])))
    elif failure == "missing_target_path": case.paths.pop(case.canonical["geometry_assets"][0]["path"])
    elif failure == "different_bytes": Path(case.canonical["geometry_assets"][0]["path"]).write_bytes(tetra("different header same geometry"))
    elif failure == "different_length": Path(case.canonical["geometry_assets"][0]["path"]).write_bytes(b"wrong")
    elif failure == "stale_preflight": case.preflight["source_canonical"]["model_id"] = "changed"
    elif failure == "wrong_target": case.preflight["target_model_id"] = "FINITE_DMP02"
    elif failure == "wrong_names": case.preflight["deletion_names"] = [case.preflight["guard_names"][0]]
    elif failure == "extra_native": case.hfss.modeler.objects["Unmapped"] = {"object_type": "solid"}
    elif failure == "changed_guard_id": case.hfss.modeler.objects[case.preflight["guard_names"][0]]["object_id"] += 50
    elif failure in {"historical_double_transform", "historical_boolean_transform"}:
        row = case.reference["preparation_receipt"]["construction_geometry"]["asset_mapping"]["assets"][0]
        row["applied_transform_count"] = 2 if failure == "historical_double_transform" else True
        case.preflight["source_preparation_receipt"] = deepcopy(case.reference["preparation_receipt"])
        case.preflight["guard_asset_mapping"]["assets"][0]["applied_transform_count"] = row["applied_transform_count"]
    elif failure == "unverified_connectivity":
        case.reference["preparation_receipt"]["retained_geometry"]["connected_components_verified"] = False
        case.preflight["source_preparation_receipt"] = deepcopy(case.reference["preparation_receipt"])
    elif failure == "unverified_em": case.preflight["copied_source_em_readback"]["native_registry_verified"] = False
    elif failure == "incomplete_deletion": case.preflight["deletion_asset_mapping"]["assets"].pop()
    with pytest.raises((ValueError, KeyError)) as caught: run(case)
    assert case.hfss.modeler.events == [] and case.backend.events == []
    assert caught.value.hfss_finite_reference_geometry_diagnostic["accepted"] is False


def test_runtime_identity_change_during_byte_comparison_rejects(scenario, monkeypatch):
    case = scenario(); original = reuse._identity; calls = {}
    def changed(path):
        result = original(path); key = str(path); calls[key] = calls.get(key, 0) + 1
        if "guard-target-0" in key and calls[key] >= 2: result[-1] += 1
        return result
    monkeypatch.setattr(reuse, "_identity", changed)
    with pytest.raises(ValueError, match="identity changed"): run(case)
    assert not case.hfss.modeler.events and not case.backend.events


@pytest.mark.parametrize("failure", ["guard_removed", "guard_modified", "unknown_added", "delete_failed"])
def test_deletion_must_preserve_exact_guard_and_nonphysical_inventory(scenario, failure):
    case = scenario("FINITE_DMP00", "FINITE_DMP01", True); original = case.hfss.modeler.delete
    def bad_delete(names):
        result = original(names)
        if failure == "guard_removed": del case.hfss.modeler.objects[case.preflight["guard_names"][0]]
        elif failure == "guard_modified": case.hfss.modeler.objects[case.preflight["guard_names"][0]]["volume_mm3"] *= 2
        elif failure == "unknown_added": case.hfss.modeler.objects["Extra"] = {"object_type": "solid"}
        return False if failure == "delete_failed" else result
    case.hfss.modeler.delete = bad_delete
    with pytest.raises(ValueError): run(case)
    assert case.backend.events == []


def test_attachment_import_cannot_move_or_replace_inherited_guards(scenario):
    case = scenario(); original = case.backend.create_imported_cad
    def moved(*args, **kwargs):
        result = original(*args, **kwargs)
        case.hfss.modeler.objects[case.preflight["guard_names"][0]]["object_id"] += 100
        return result
    case.backend.create_imported_cad = moved
    with pytest.raises(ValueError, match="guard identity"): run(case)


def test_new_and_inherited_rows_still_require_full_final_connected_readback(scenario):
    case = scenario(); result = run(case)
    with pytest.raises(ValueError, match="full connected-volume verification"):
        geometry.verify_geometry_readback(case.canonical, result["asset_mapping"], result["geometry_readback"])
    full = observation(case.hfss, case.canonical, result["asset_mapping"], connected=True)
    assert full["full_geometry_verified"] is True and full["mapped_connected_solid_count"] == 9


def test_complete_byte_equality_deduplicates_only_four_bound_file_pairs(scenario):
    case = scenario(); result = run(case)
    proofs = result["finite_reference_geometry"]["guard_byte_equality_evidence"]
    assert len(proofs) == 4 and all(proof["compared_bytes"] == len(tetra("0")) for proof in proofs)
    assert all(proof["complete_byte_equality_verified"] and proof["source_geometry_modified"] is False for proof in proofs)


def test_original_source_native_project_is_never_a_mutation_target(scenario):
    case = scenario()
    original = case.preflight["current_project_path"]
    case.reference["preparation_receipt"]["retained_project_path"] = original
    case.preflight["source_preparation_receipt"] = deepcopy(case.reference["preparation_receipt"])
    with pytest.raises(ValueError, match="original source project"): run(case)
    assert not case.hfss.modeler.events and not case.backend.events


def test_native_project_identity_change_after_preflight_rejects_before_mutation(scenario):
    case = scenario(); other = case.root / "different.aedt"; other.write_text("other owned project")
    case.hfss.oproject.GetName = lambda: other.stem
    with pytest.raises(ValueError, match="current native project"): run(case)
    assert not case.hfss.modeler.events and not case.backend.events


def test_bound_alias_mutation_during_attachment_import_is_not_accepted(scenario):
    case = scenario(); original = case.backend.create_imported_cad
    def changed(*args, **kwargs):
        result = original(*args, **kwargs)
        Path(case.canonical["geometry_assets"][0]["path"]).write_bytes(tetra("changed during import"))
        return result
    case.backend.create_imported_cad = changed
    with pytest.raises(ValueError, match="guard source changed"): run(case)


@pytest.mark.parametrize("strategy", [None, True, "unknown"])
def test_unknown_component_strategy_is_rejected_before_any_native_mutation(scenario, strategy):
    case = scenario()
    with pytest.raises(ValueError, match="probe strategy"): run(case, component_probe_strategy=strategy)
    assert not case.hfss.modeler.events and not case.backend.events


def test_false_connected_or_complete_claim_from_combined_readback_rejects(scenario, monkeypatch):
    case = scenario(); original = geometry.readback_geometry
    def false_full(hfss, canonical, *args, **kwargs):
        result = original(hfss, canonical, *args, **kwargs)
        if len(canonical["geometry_assets"]) == 9: result["full_geometry_verified"] = True
        return result
    monkeypatch.setattr(geometry, "readback_geometry", false_full)
    with pytest.raises(ValueError, match="explicit pending connectivity"): run(case)
