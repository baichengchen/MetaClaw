"""Native unit aliases with pinned PyAEDT setters and fake editors; no Desktop."""
from __future__ import annotations

import copy
import hashlib
from types import SimpleNamespace

import pytest

from simulation.adapters.hfss_construction import units
from simulation.adapters.hfss_construction.backend import load_backend


class Editor:
    def __init__(self):
        self.actual = "mm"
        self.calls = []
        self.ignore_set = False

    def SetModelUnits(self, values):
        self.calls.append(values)
        if not self.ignore_set:
            self.actual = values[2]

    def GetModelUnits(self):
        return self.actual


class PinnedModeler:
    def __init__(self):
        # This imports the installed official API but never creates an app.
        from ansys.aedt.core.application.aedt_units import AedtUnits
        self.oeditor = Editor()
        self._units = AedtUnits(SimpleNamespace(oeditor=self.oeditor, layouteditor=None))

    @property
    def model_units(self): return self._units.length

    @model_units.setter
    def model_units(self, value): self._units.length = value

    @property
    def rescale_model(self): return self._units.rescale_model

    @rescale_model.setter
    def rescale_model(self, value): self._units.rescale_model = value


@pytest.mark.parametrize("source,native", [("m", "meter"), ("mm", "mm"), ("cm", "cm"),
                                          ("um", "um"), ("nm", "nm"), ("in", "in")])
def test_pinned_setter_mapping_disables_rescale_and_reads_native(source, native):
    modeler = PinnedModeler()
    modeler.rescale_model = True
    result = units.set_native_length_unit(modeler, source)
    assert modeler.oeditor.calls == [["NAME:Units Parameter", "Units:=", native, "Rescale:=", False]]
    assert result["source_length_unit"] == source
    assert result["native_length_unit"] == native
    assert result["numeric_coordinate_scale"] == 1
    assert result["source_units_rewritten"] is False


def test_failure_reproduced_in_pinned_setter_without_native_launch():
    modeler = PinnedModeler()
    with pytest.raises(AttributeError, match="Unit m is incorrect"):
        modeler.model_units = "m"
    assert not modeler.oeditor.calls


def test_cache_cannot_mask_actual_native_scale_mismatch():
    modeler = PinnedModeler()
    modeler.oeditor.ignore_set = True
    with pytest.raises(RuntimeError, match="differs from source"):
        units.set_native_length_unit(modeler, "m")
    assert modeler.model_units == "meter"  # Setter cache alone would falsely pass.
    assert modeler.oeditor.GetModelUnits() == "mm"


@pytest.mark.parametrize("bad", ["km", "meters", "metre", "M", " m", "", None, 1])
def test_unknown_source_rejected_before_any_mutation(bad):
    modeler = PinnedModeler()
    modeler.rescale_model = True
    with pytest.raises(ValueError):
        units.set_native_length_unit(modeler, bad)
    assert not modeler.oeditor.calls and modeler.rescale_model is True


def test_equivalence_never_accepts_different_scales_or_unknown_labels():
    assert units.length_units_equivalent("m", "meter")
    assert units.length_units_equivalent("meter", "m")
    for pair in [("m", "mm"), ("cm", "mm"), ("in", "mm"), (None, None), ("other", "other")]:
        assert not units.length_units_equivalent(*pair)


def test_generated_helpers_share_source_and_keep_geometry_expressions_unchanged():
    backend = load_backend()
    source = {"units": {"length": "m"}, "frames": [], "nodes": []}
    original = copy.deepcopy(source)
    modeler = PinnedModeler()
    assert backend.set_native_length_unit(modeler, "m") == units.set_native_length_unit(PinnedModeler(), "m")
    assert backend.length_units_equivalent("m", "meter")
    assert not backend.length_units_equivalent("m", "mm")
    assert backend.q(.5, source["units"]["length"]) == "0.5m"
    assert source == original


def test_primitive_bounds_native_meter_match_source_m_without_numeric_scaling():
    backend = load_backend()
    node = {"id": "box", "geometry": {"kind": "box", "parameters": {"size": [1, .3, 1]}}, "material_slots": []}
    simir = {"units": {"length": "m"}, "nodes": [node], "frames": []}
    obj = SimpleNamespace(name="box", bounding_box=[-.5, -.15, -.5, .5, .15, .5])
    class Modeler:
        model_units = "meter"
        def __getitem__(self, name): return obj
    # Source analytic box bounds and native numeric metre bounds are identical.
    result = backend.verify_node_geometry_readback(SimpleNamespace(modeler=Modeler()), node, {}, simir, "m", obj)
    assert result["verified"] and result["bounds_checked"]
    Modeler.model_units = "mm"
    with pytest.raises(RuntimeError, match="model units"):
        backend.verify_node_geometry_readback(SimpleNamespace(modeler=Modeler()), node, {}, simir, "m", obj)


@pytest.mark.parametrize("source,native", [("m", "meter"), ("mm", "mm"), ("cm", "cm"),
                                          ("um", "um"), ("nm", "nm"), ("in", "in")])
def test_stl_unit_binding_retains_source_and_requires_native_geometry_proof(source, native):
    result = units.stl_import_unit_binding(source)
    assert result == load_backend().stl_import_unit_binding(source)
    assert result["source_length_unit"] == source
    assert result["requested_native_length_unit"] == native
    assert result["numeric_coordinate_scale"] == 1
    assert not result["source_units_rewritten"] and not result["source_asset_bytes_modified"]
    assert not result["native_import_interpretation_verified"]
    with pytest.raises(ValueError):
        units.stl_import_unit_binding("meters")


def test_backend_stl_meter_token_and_strict_source_bounds_remain_bound(tmp_path):
    from simulation.test_hfss_step_uncertainty import setup_import
    backend = load_backend()
    _, node, simir, frames, hfss, body = setup_import(backend, tmp_path)
    path = tmp_path / "sheet.stl"
    raw = (b"solid test\nfacet normal 0 0 1\nouter loop\n"
           b"vertex 0 0 0\nvertex 10 0 0\nvertex 0 .2 0\n"
           b"endloop\nendfacet\nendsolid test\n")
    path.write_bytes(raw)
    simir["units"]["length"] = "m"
    node["geometry"]["asset"] = {"format": "stl", "path": path.name,
        "import_options": {"length_unit": "m", "heal": False}}
    node["geometry"].update(asset_sha256=hashlib.sha256(raw).hexdigest(), asset_byte_count=len(raw))
    hfss.modeler.model_units = "meter"
    body.bounding_box = [0, 0, 0, 10, .2, 0]
    before = copy.deepcopy(simir)
    registration = backend.create_imported_cad(hfss, node, frames, {}, "m", simir, tmp_path)
    assert hfss.modeler.import_calls == [(str(path), {"healing": False, "input_file_unit": "meter",
        "reduce_stl": False, "merge_planar_faces": False})]
    assert registration["stl_unit_binding"] == units.stl_import_unit_binding("m")
    assert simir == before and path.read_bytes() == raw
    assert backend.verify_node_geometry_readback(hfss, node, frames, simir, "m",
        registration["assignment"], import_registration=registration)["accepted"]
    body.bounding_box = [0, 0, 0, .01, .0002, 0]
    with pytest.raises(RuntimeError, match="aggregate bounding-box"):
        backend.verify_node_geometry_readback(hfss, node, frames, simir, "m",
            registration["assignment"], import_registration=registration)


def test_pinned_pyaedt_import_forwards_requested_meter_to_native_stl_parameter(tmp_path):
    from ansys.aedt.core.modeler.cad.primitives import GeometryModeler
    calls = []
    modeler = SimpleNamespace(oeditor=SimpleNamespace(Import=lambda args: calls.append(args)),
                              logger=SimpleNamespace(info=lambda *args: None))
    path = tmp_path / "unit_bound.stl"
    path.write_bytes(b"solid test\nendsolid test\n")
    native_unit = units.stl_import_unit_binding("m")["requested_native_length_unit"]
    assert GeometryModeler.import_3d_cad(modeler, str(path), input_file_unit=native_unit, refresh_all_ids=False)
    assert len(calls) == 1
    assert calls[0][calls[0].index("STLFileUnit:=") + 1] == "meter"
