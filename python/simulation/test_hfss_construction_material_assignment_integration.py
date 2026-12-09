"""Verify optional assignment dispatch and native-verified cache maintenance."""
from types import SimpleNamespace
import copy

import pytest

from simulation.adapters.hfss_construction import material_protocol
from simulation.adapters.hfss_construction.backend import load_backend
from simulation.adapters.hfss_construction.geometry import box_material_assigner
from simulation.test_hfss_construction_material_assignment import App, contracts


class Wrapper:
    name = "solid"
    id = 17
    _material_name = "vacuum"
    _solve_inside = True

    @property
    def material_name(self): return self._material_name


def fixture(sigma=58000000):
    app = App(sigma)
    obj = Wrapper()
    app.modeler = {"solid": obj}
    values = contracts(sigma)
    context = {"_material_definition_scope": {"encoding":material_protocol.ENCODING,"hfss": app, "complete": True},
        "materials_by_id": {"mat_copper": values["source_material"]},
        "material_readbacks": {"mat_copper": values["definition_record"]},
        "native_material_registry": {"mat_copper": values["registry_entry"]}}
    return app, obj, context


@pytest.mark.parametrize("sigma,inside", [(0, True), (58000000, False)])
def test_generated_assigner_dispatch_uses_uncached_native_evidence_before_cache_write(sigma, inside):
    backend = load_backend()
    app, obj, context = fixture(sigma)
    receipts = []
    callback = box_material_assigner(app, backend, context, receipts)
    backend.assign_material_if_needed(app, obj, "mc_copper_nominal", native_assigner=callback)
    assert obj.material_name == "mc_copper_nominal" and obj._solve_inside is inside
    assert len(app.oeditor.calls) == 1 and len(receipts) == 1
    assert receipts[0]["uncached_assignment_readback_verified"]
    assert receipts[0]["wrapper_object_caches_synchronized"]
    assert receipts[0]["wrapper_cache_values_are_independent_evidence"] is False
    assert receipts[0]["save_reopen_verified"] is False


def test_native_failure_does_not_update_caches_or_invoke_wrapper_fallback():
    app, obj, context = fixture()
    app.oeditor.corrupt_inside = "true"
    callback = box_material_assigner(app, load_backend(), context, [])
    with pytest.raises(ValueError, match="Solve Inside"):
        load_backend().assign_material_if_needed(app, obj, "mc_copper_nominal", native_assigner=callback)
    assert obj.material_name == "vacuum" and obj._solve_inside is True


def test_wrong_project_or_native_name_cannot_enter_optional_assignment():
    app, obj, context = fixture()
    callback = box_material_assigner(app, load_backend(), context, [])
    with pytest.raises(ValueError, match="project/source"):
        callback(SimpleNamespace(), obj, "mc_copper_nominal")
    with pytest.raises(ValueError, match="project/source"):
        callback(app, obj, "another_material")
    assert not app.oeditor.calls


def test_unhandled_expression_retains_existing_wrapper_route():
    app, obj, context = fixture()
    context["materials_by_id"]["mat_copper"]["domains"]["em"]["conductivity"]["value"] = {"parameter_id": "sigma"}
    calls = []
    def general(target, name):
        calls.append((target.name, name)); target._material_name = name; return True
    app.assign_material = general
    receipts = []
    callback = box_material_assigner(app, load_backend(), context, receipts)
    load_backend().assign_material_if_needed(app, obj, "mc_copper_nominal", native_assigner=callback)
    assert calls == [("solid", "mc_copper_nominal")] and not app.oeditor.calls
    assert receipts[0]["handled"] is False and receipts[0]["native_assignment_performed"] is False


@pytest.mark.parametrize("value", [None, 1, {"handled": True}])
def test_ambiguous_optional_callback_return_cannot_skip_existing_verification(value):
    app, obj, _ = fixture()
    with pytest.raises(RuntimeError, match="explicit handled boolean"):
        load_backend().assign_material_if_needed(app, obj, "mc_copper_nominal", native_assigner=lambda *args: value)
    assert not app.oeditor.calls


def test_uniform_box_passes_explicit_optional_callback(monkeypatch):
    backend = load_backend()
    app, obj, context = fixture()
    app.modeler = SimpleNamespace(create_box=lambda **kwargs: obj)
    material = context["materials_by_id"]["mat_copper"]
    record = context["material_readbacks"]["mat_copper"]
    monkeypatch.setattr(backend, "ensure_material", lambda *args: ("mc_copper_nominal", copy.deepcopy(record)))
    node = {"id": "solid", "geometry": {"kind": "box", "parameters": {"size": [1, 2, 3]}},
        "material_slots": [{"material_id": "mat_copper"}]}
    receipts = []
    callback = box_material_assigner(app, backend, context, receipts)
    result = backend.create_box(app, node, {}, {"mat_copper": material}, "mm", {"parameters": []},
        context["material_readbacks"], native_assigner=callback)
    assert result is obj and len(receipts) == 1 and receipts[0]["verified"]


def test_incomplete_definition_scope_is_not_a_usable_registry():
    app, _, context = fixture()
    context["_material_definition_scope"]["complete"] = False
    with pytest.raises(ValueError, match="completed definition scope"):
        box_material_assigner(app, load_backend(), context, [])
