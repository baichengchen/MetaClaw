"""Source-bound STEP import precision; no native API, solver, or Desktop launches."""
from __future__ import annotations

import copy
import hashlib
import types

import pytest

from simulation.adapters.hfss_adapter import render_hfss_pyaedt_script


@pytest.fixture(scope="module")
def backend():
    module = types.ModuleType("step_uncertainty_test_backend")
    module.__file__ = __file__
    exec(compile(render_hfss_pyaedt_script(), "<generated-hfss-helper>", "exec"), module.__dict__)
    return module


def step_bytes(*, value="1.E-07", unit="(LENGTH_UNIT() NAMED_UNIT(*) SI_UNIT(.MILLI.,.METRE.))", extra="", root=True):
    definition = "#3=SHAPE_DEFINITION_REPRESENTATION(#4,#10);" if root else ""
    return ("ISO-10303-21; HEADER; FILE_DESCRIPTION(('quoted; it''s /* a name */'),'2;1'); ENDSEC; DATA;"
            + definition + "#4=PRODUCT_DEFINITION_SHAPE('','',#5);#5=PRODUCT_DEFINITION('design','',#6,#9);"
            "#10=MANIFOLD_SURFACE_SHAPE_REPRESENTATION('',(#11),#89);#11=OPEN_SHELL('',());"
            "#89=(GEOMETRIC_REPRESENTATION_CONTEXT(3) GLOBAL_UNCERTAINTY_ASSIGNED_CONTEXT((#93)) "
            "GLOBAL_UNIT_ASSIGNED_CONTEXT((#90)) REPRESENTATION_CONTEXT('active','3D'));"
            "#90=" + unit + ";#93=UNCERTAINTY_MEASURE_WITH_UNIT(LENGTH_MEASURE(" + value + "),#90,'accuracy','');"
            + extra + "ENDSEC;END-ISO-10303-21;").encode("ascii")


def test_active_context_and_exact_byte_binding(backend):
    raw = step_bytes()
    result = backend.step_declared_length_uncertainty(raw, "mm")
    assert result["asset_sha256"] == hashlib.sha256(raw).hexdigest()
    assert result["uncertainty_model_units"] == 1e-7
    assert result["shape_definition_roots"] == ["3"]
    assert result["reachable_shape_representations"] == ["10"]
    item = result["active_context_evidence"][0]
    assert (item["context_entity"], item["uncertainty_entity"], item["unit_entity"]) == ("89", "93", "90")


@pytest.mark.parametrize("model_units, expected", [("m", 1e-10), ("cm", 1e-8), ("mm", 1e-7), ("um", 1e-4)])
def test_declared_length_unit_conversion(backend, model_units, expected):
    assert backend.step_declared_length_uncertainty(step_bytes(), model_units)["uncertainty_model_units"] == pytest.approx(expected)


def test_conversion_based_length_unit_and_multiple_active_contexts(backend):
    unit = "(CONVERSION_BASED_UNIT('inch',#95) LENGTH_UNIT() NAMED_UNIT(*))"
    extra = "#95=LENGTH_MEASURE_WITH_UNIT(LENGTH_MEASURE(25.4),#96);#96=(LENGTH_UNIT() SI_UNIT(.MILLI.,.METRE.));"
    value = backend.step_declared_length_uncertainty(step_bytes(unit=unit, extra=extra), "mm")
    assert value["uncertainty_model_units"] == pytest.approx(2.54e-6)
    extra = ("#20=SHAPE_REPRESENTATION('',(),#21);#21=(GEOMETRIC_REPRESENTATION_CONTEXT(3) GLOBAL_UNCERTAINTY_ASSIGNED_CONTEXT((#22)));"
             "#22=UNCERTAINTY_MEASURE_WITH_UNIT(LENGTH_MEASURE(2.E-07),#90,'','');"
             "#30=(REPRESENTATION_RELATIONSHIP('','',#10,#20) SHAPE_REPRESENTATION_RELATIONSHIP());")
    value = backend.step_declared_length_uncertainty(step_bytes(extra=extra), "mm")
    assert value["uncertainty_model_units"] == 2e-7
    assert value["reachable_shape_representations"] == ["10", "20"]


def test_orphan_quoted_and_comment_uncertainties_supply_no_extra_allowance(backend):
    orphan = ("#501=SHAPE_REPRESENTATION('',(),#502);#502=(GLOBAL_UNCERTAINTY_ASSIGNED_CONTEXT((#503)));"
              "#503=UNCERTAINTY_MEASURE_WITH_UNIT(LENGTH_MEASURE(100.),#90,'','');"
              "#504=PRODUCT('SHAPE_DEFINITION_REPRESENTATION(#4,#501);','',(),());"
              "/* #505=SHAPE_DEFINITION_REPRESENTATION(#4,#501); */")
    result = backend.step_declared_length_uncertainty(step_bytes(extra=orphan), "mm")
    assert result["uncertainty_model_units"] == 1e-7
    assert result["reachable_shape_representations"] == ["10"]
    result = backend.step_declared_length_uncertainty(step_bytes(extra=orphan, root=False), "mm")
    assert result["authoritative_length_uncertainty_found"] is False
    assert result["uncertainty_model_units"] is None


@pytest.mark.parametrize("raw", [
    step_bytes(value="-1.E-7"), step_bytes(value="1.E999"),
    step_bytes(unit="(PLANE_ANGLE_UNIT() SI_UNIT($,.RADIAN.))"),
    step_bytes(unit="(LENGTH_UNIT() SI_UNIT(.UNKNOWN.,.METRE.))"),
    step_bytes(unit="(CONVERSION_BASED_UNIT('cycle',#95) LENGTH_UNIT())", extra="#95=LENGTH_MEASURE_WITH_UNIT(LENGTH_MEASURE(1.),#90);"),
    step_bytes(extra="#90=(LENGTH_UNIT() SI_UNIT($,.METRE.));"),
    step_bytes().replace(b"((#93))", b"((#93)"),
])
def test_invalid_metadata_cannot_increase_tolerance(backend, tmp_path, raw):
    path = tmp_path / "invalid.step"
    path.write_bytes(raw)
    result = backend.step_import_uncertainty_metadata(path, {"geometry": {}}, "mm")
    assert result["parse_status"] == "unavailable"
    assert result["authoritative_length_uncertainty_found"] is False
    assert result["uncertainty_model_units"] is None


def setup_import(backend, tmp_path):
    raw = step_bytes()
    path = tmp_path / "sheet.step"
    path.write_bytes(raw)
    node = {"id": "sheet", "frame": "world", "geometry": {"kind": "imported_asset", "asset": {"format": "step", "path": path.name},
            "asset_sha256": hashlib.sha256(raw).hexdigest(), "asset_byte_count": len(raw),
            "expected_imported_object_count": 1, "expected_imported_object_types": ["sheet"],
            "audited_world_bounds": {"lower": [0, 0, 0], "upper": [10, 0.2, 0]}, "audited_world_bounds_tolerance": 1e-9}, "material_slots": []}
    frame = {"id": "world", "parent": None, "transform": {"translation": [0, 0, 0], "scale": [1, 1, 1], "rotation": {"kind": "euler_xyz", "value": [0, 0, 0]}}}
    simir = {"nodes": [node], "materials": [], "units": {"length": "mm"}, "frames": [frame]}
    body = types.SimpleNamespace(name="imported_sheet", id=11, object_type="Sheet", material_name="", solve_inside=False,
             bounding_box=[2.5e-8, 2.5e-8, 0, 10-2.5e-8, 0.2-2.5e-8, 0])
    class Modeler:
        model_units = "mm"
        def __init__(self):
            self.objects, self.import_calls, self.mutate_during_import = {}, [], False
        @property
        def object_names(self):
            return list(self.objects)
        def __getitem__(self, name):
            return self.objects[name]
        def import_3d_cad(self, source, **kwargs):
            self.import_calls.append((source, kwargs))
            self.objects[body.name] = body
            if self.mutate_during_import:
                path.write_bytes(raw + b"changed")
            return True
    hfss = types.SimpleNamespace(modeler=Modeler())
    return path, node, simir, {"world": frame}, hfss, body


def test_first_import_readback_uses_file_budget_without_mutating_source(backend, tmp_path):
    path, node, simir, frames, hfss, body = setup_import(backend, tmp_path)
    original = copy.deepcopy(simir)
    registration = backend.create_imported_cad(hfss, node, frames, {}, "mm", simir, tmp_path)
    result = backend.verify_node_geometry_readback(hfss, node, frames, simir, "mm", registration["assignment"], import_registration=registration)
    assert result["accepted"]
    assert result["absolute_bounds_tolerance"] == result["source_declared_absolute_bounds_tolerance"] == 1e-9
    assert result["effective_absolute_bounds_tolerance"] == 1e-7
    assert result["expected_aggregate_bounding_box"] == [[0, 0, 0], [10, 0.2, 0]]
    assert result["step_uncertainty"]["asset_sha256"] == hashlib.sha256(path.read_bytes()).hexdigest()
    assert simir == original
    body.bounding_box[0] = 2e-7
    with pytest.raises(RuntimeError, match="aggregate bounding-box"):
        backend.verify_node_geometry_readback(hfss, node, frames, simir, "mm", registration["assignment"], import_registration=registration)


def test_file_allowance_does_not_weaken_non_step_or_material_rules(backend, tmp_path):
    _, node, simir, frames, hfss, body = setup_import(backend, tmp_path)
    registration = backend.create_imported_cad(hfss, node, frames, {}, "mm", simir, tmp_path)
    registration["asset_format"] = "stl"
    with pytest.raises(RuntimeError, match="aggregate bounding-box"):
        backend.verify_imported_cad_body_readback(hfss, node, simir, "mm", registration["assignment"], registration)
    registration["asset_format"] = "step"
    node["geometry"]["asset"]["format"] = "iges"
    with pytest.raises(RuntimeError, match="aggregate bounding-box"):
        backend.verify_imported_cad_body_readback(hfss, node, simir, "mm", registration["assignment"], registration)
    node["geometry"]["asset"]["format"] = "step"
    body.material_name = "copper"
    with pytest.raises(RuntimeError, match="material readback"):
        backend.verify_imported_cad_body_readback(hfss, node, simir, "mm", registration["assignment"], registration)


def test_source_asset_changes_and_registered_metadata_binding_are_rejected(backend, tmp_path):
    path, node, simir, frames, hfss, _ = setup_import(backend, tmp_path)
    node["geometry"]["asset_sha256"] = "0" * 64
    with pytest.raises(RuntimeError, match="source-declared asset hash"):
        backend.create_imported_cad(hfss, node, frames, {}, "mm", simir, tmp_path)
    assert hfss.modeler.import_calls == []
    node["geometry"]["asset_sha256"] = hashlib.sha256(path.read_bytes()).hexdigest()
    hfss.modeler.mutate_during_import = True
    with pytest.raises(RuntimeError, match="changed during native import"):
        backend.create_imported_cad(hfss, node, frames, {}, "mm", simir, tmp_path)
    path, node, simir, frames, hfss, _ = setup_import(backend, tmp_path)
    registration = backend.create_imported_cad(hfss, node, frames, {}, "mm", simir, tmp_path)
    registration["step_uncertainty"]["asset_sha256"] = "0" * 64
    with pytest.raises(RuntimeError, match="registered source binding"):
        backend.verify_imported_cad_body_readback(hfss, node, simir, "mm", registration["assignment"], registration)


def test_large_world_offset_never_scales_file_budget(backend, tmp_path):
    _, node, simir, frames, hfss, body = setup_import(backend, tmp_path)
    registration = backend.create_imported_cad(hfss, node, frames, {}, "mm", simir, tmp_path)
    node["geometry"]["audited_world_bounds"] = {"lower": [1e6, 0, 0], "upper": [1e6+10, 0.2, 0]}
    body.bounding_box = [1e6+1e-4, 0, 0, 1e6+10, 0.2, 0]
    with pytest.raises(RuntimeError, match="aggregate bounding-box"):
        backend.verify_imported_cad_body_readback(hfss, node, simir, "mm", registration["assignment"], registration)


def test_larger_explicit_source_tolerance_is_preserved(backend, tmp_path):
    _, node, simir, frames, hfss, _ = setup_import(backend, tmp_path)
    node["geometry"]["audited_world_bounds_tolerance"] = 2e-6
    registration = backend.create_imported_cad(hfss, node, frames, {}, "mm", simir, tmp_path)
    result = backend.verify_imported_cad_body_readback(hfss, node, simir, "mm", registration["assignment"], registration)
    assert result["source_declared_absolute_bounds_tolerance"] == 2e-6
    assert result["absolute_bounds_tolerance"] == result["effective_absolute_bounds_tolerance"] == 2e-6


def test_explicit_native_constructor_retains_source_hash_material_and_body_gates(backend, tmp_path):
    path, node, simir, frames, hfss, body = setup_import(backend, tmp_path)
    def construct(app, source_node, source_path, import_options):
        assert app is hfss and source_node is node and source_path == path
        assert import_options == {"healing": False}
        app.modeler.objects[body.name] = body
        return {"verified": True, "assignment": body.name, "native_cad_import_called": False}
    registration = backend.create_imported_cad(hfss, node, frames, {}, "mm", simir, tmp_path, native_importer=construct)
    assert not hfss.modeler.import_calls
    assert registration["alternate_construction"]["assignment"] == registration["assignment"] == body.name
    assert registration["asset_sha256"] == hashlib.sha256(path.read_bytes()).hexdigest()
    assert backend.verify_node_geometry_readback(hfss, node, frames, simir, "mm", body.name,
                                               import_registration=registration)["accepted"]
    body.material_name = "copper"
    with pytest.raises(RuntimeError, match="material readback"):
        backend.verify_node_geometry_readback(hfss, node, frames, simir, "mm", body.name, import_registration=registration)


@pytest.mark.parametrize("receipt,match", [
    ({"verified": False, "assignment": "imported_sheet"}, "verified native geometry"),
    ({"verified": True, "assignment": "different"}, "inventory delta"),
    (True, "verified native geometry"),
])
def test_alternate_native_constructor_cannot_replace_evidence_or_name(backend, tmp_path, receipt, match):
    _, node, simir, frames, hfss, body = setup_import(backend, tmp_path)
    def construct(*args):
        hfss.modeler.objects[body.name] = body
        return receipt
    with pytest.raises(RuntimeError, match=match):
        backend.create_imported_cad(hfss, node, frames, {}, "mm", simir, tmp_path, native_importer=construct)
    assert not hfss.modeler.import_calls
