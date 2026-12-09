"""Exact disposable duplicate probes without a clipboard or native launch."""
from copy import deepcopy
from types import SimpleNamespace

import pytest

from simulation.adapters.hfss_construction import model_preparation_geometry as geometry
from simulation.adapters.hfss_construction import model_preparation_saved_attributes as saved
from simulation.test_hfss_model_preparation_geometry import NativeModeler, fixture, construction_hfss, clipboard_lock


STRATEGY = "native_duplicate_translate"


class DuplicateModeler(NativeModeler):
    def __init__(self, fault=None):
        super().__init__()
        self.fault, self.events = fault, []

    def clone(self, names):
        pytest.fail("native duplicate strategy must never call clipboard clone")

    def GetFaceIDs(self, name):
        return list(range(1, self.objects[name].get("face_count", 1)+1))

    def duplicate_along_line(self, names, vector, *, clones, attach, duplicate_assignment):
        assert names == ["compound"] and vector == [1.,0.,0.]
        assert clones == 2 and attach is False and duplicate_assignment is False
        self.events.append(("duplicate", deepcopy(names)))
        self.objects["clone"] = {**deepcopy(self.objects["compound"]), "id": self.next_id, "model": True}
        self.next_id += 1
        body = self.objects["clone"]
        for index in (0,3): body["bounds"][index] += 1.
        if self.fault == "extra": self.objects["unexpected"] = {**deepcopy(body), "id": self.next_id}
        elif self.fault == "shape_volume": body["volume"] += .1
        elif self.fault == "shape_bounds": body["bounds"][3] += .1
        elif self.fault == "shape_faces": body["face_count"] = 2
        elif self.fault == "identity": body["id"] = self.objects["compound"]["id"]
        elif self.fault == "probe_nonmodel": body["model"] = False
        if self.fault == "wrong_selection": return True, ["compound"]
        return self.fault != "duplicate_false", ["clone"]

    def move(self, names, vector):
        assert names == ["clone"] and "compound" not in names and vector == [-1.,0.,0.]
        self.events.append(("inverse_move", deepcopy(names)))
        if self.fault == "inverse_false": return False
        body = self.objects["clone"]
        for index in (0,3): body["bounds"][index] -= .5 if self.fault == "inverse_pose" else 1.
        if self.fault == "inverse_volume": body["volume"] += .1
        if self.fault == "original_changed": self.objects["compound"]["bounds"][0] += .1
        return True

    def separate_bodies(self, name, create_group):
        self.events.append(("separate", name))
        if self.fault == "separate_false": return False
        return super().separate_bodies(name, create_group)


def test_native_duplicate_inverse_probe_preserves_complete_original_and_never_acquires_clipboard(clipboard_lock):
    native = DuplicateModeler()
    original = deepcopy(native.objects)
    result = geometry._components(SimpleNamespace(modeler=native), "compound", component_probe_strategy=STRATEGY)
    assert result["component_count"] == 3 and len(result["components"]) == 3
    assert result["cleanup_verified"] is True and result["originals_modified"] is False
    assert result["component_probe_strategy"] == STRATEGY and result["method"].startswith("native_duplicate")
    proof = result["native_duplicate_readback"]
    assert proof["shifted_probe"]["bounds_mm"] == [[1.,0.,0.],[4.,1.,1.]]
    assert proof["restored_probe"]["bounds_mm"] == [[0.,0.,0.],[3.,1.,1.]]
    assert proof["physical_original_transform_applied"] is False and proof["duplicate_assignments"] is False
    assert native.objects == original and clipboard_lock["events"] == []
    assert native.events == [("duplicate",["compound"]),("inverse_move",["clone"]),("separate","clone")]


@pytest.mark.parametrize("fault", ["extra", "shape_volume", "shape_bounds", "shape_faces", "identity", "probe_nonmodel",
    "wrong_selection", "duplicate_false", "inverse_false", "inverse_pose", "inverse_volume", "separate_false"])
def test_native_probe_failure_deletes_only_new_probes_and_never_moves_physical_original(fault,clipboard_lock):
    native = DuplicateModeler(fault)
    original = deepcopy(native.objects)
    with pytest.raises(ValueError) as caught:
        geometry._components(SimpleNamespace(modeler=native), "compound", component_probe_strategy=STRATEGY)
    assert caught.value.hfss_component_probe_diagnostic["component_probe_strategy"] == STRATEGY
    if fault in {"shape_volume","shape_bounds","shape_faces","identity"}:
        assert caught.value.hfss_component_probe_diagnostic["native_duplicate_readback"]["shifted_probe"]
    assert native.objects == original and clipboard_lock["events"] == []
    if fault not in {"inverse_false","inverse_pose","inverse_volume","separate_false"}:
        assert not any(event[0] == "inverse_move" for event in native.events)
    if fault != "separate_false": assert not any(event[0] == "separate" for event in native.events)


def test_native_probe_detects_an_original_change_without_attempting_to_repair_original():
    native = DuplicateModeler("original_changed")
    with pytest.raises(ValueError, match="changed the original"):
        geometry._components(SimpleNamespace(modeler=native), "compound", component_probe_strategy=STRATEGY)
    assert set(native.objects) == {"compound"} and native.objects["compound"]["bounds"][0] == .1


def test_nonmodel_tpu_original_stays_false_while_only_disposable_duplicate_is_modeled(monkeypatch):
    native = DuplicateModeler()
    native.objects["compound"].update(model=False,material=geometry.PENDING_TPU,solve_inside=True)
    original, context, checked = deepcopy(native.objects), object(), []
    def read(app, name, supplied):
        assert name == "compound" and supplied is context and native.objects[name]["model"] is False
        checked.append(name)
        return {"native_object_id": 1,"material":geometry.PENDING_TPU,"solve_inside":True,
                "saved_geometry_identity_verified":True,"saved_nonmodel_flag_verified":True,"native_setters_used":False}
    monkeypatch.setattr(saved,"read_saved_object_attributes",read)
    result = geometry._components(SimpleNamespace(modeler=native),"compound",saved_context=context,component_probe_strategy=STRATEGY)
    assert native.objects == original and checked == ["compound","compound"]
    assert result["native_duplicate_readback"]["original_model"] is False
    assert result["native_duplicate_readback"]["disposable_probe_model"] is True


def test_default_full_readback_forwards_native_strategy_and_still_verifies_every_component(clipboard_lock):
    canonical, mapping, _ = fixture()
    native = DuplicateModeler()
    result = geometry.readback_geometry(construction_hfss(native),canonical,mapping,component_probe_strategy=STRATEGY)
    assert result["full_geometry_verified"] is True and result["mapped_connected_solid_count"] == 3
    assert result["assets"][0]["component_probes"][0]["component_probe_strategy"] == STRATEGY
    assert clipboard_lock["events"] == []


@pytest.mark.parametrize("invalid", [None, True, 1, [], "zero_offset", "unknown"])
def test_probe_strategy_refuses_unknown_values_before_any_native_access(invalid):
    with pytest.raises(ValueError, match="probe strategy"):
        geometry._components(None,"original",component_probe_strategy=invalid)
    with pytest.raises(ValueError, match="probe strategy"):
        geometry.readback_geometry(None,{},[],component_probe_strategy=invalid)
