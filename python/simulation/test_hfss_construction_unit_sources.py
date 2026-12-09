"""Unit-basis contracts use fake native APIs; no Desktop or solve is started."""
from __future__ import annotations

import copy
from types import SimpleNamespace

import pytest

from simulation.adapters.hfss_construction.unit_sources import (
    apply_unit_lumped_source,
    normalize_port_post_processing,
    plan_unit_lumped_source,
    readback_unit_lumped_source,
)


@pytest.fixture
def simir():
    return {"metadata": {"assumptions": ["Nominal port reference impedance"]},
            "excitations": [
                {"id": "input", "kind": "lumped_port", "waveform": {"modes": 1, "power_w": 3.0}},
                {"id": "output", "kind": "lumped_port", "waveform": {"modes": 1, "power_w": 2.0}},
            ]}


NAMES = {"input": "port1", "output": "port2"}


class FakeSolutions:
    def __init__(self):
        # Reverse order deliberately: readback must bind by native source name.
        self.names = ["port2", "port1"]
        self.modes = ["1", "1"]
        self.magnitudes = ["2W", "3W"]
        self.phases = ["10deg", "20deg"]
        self.post_processing = True

    def GetAllSources(self):
        return list(self.names)

    def GetAllSourceModes(self):
        return list(self.modes)

    def GetAllSourceMagnitudes(self):
        return self.magnitudes

    def GetAllSourcePhases(self):
        return self.phases

    def GetIncludePortPostProcessing(self):
        return self.post_processing


class FakeHfss:
    def __init__(self, *, after_edit=None, edit_result=True):
        self.osolution = FakeSolutions()
        self.solution_type = "HFSS Modal Network"
        self.excitations = ["port1:1", "Lumped Port", "port2:1", "Lumped Port"]
        self.odesign = SimpleNamespace(GetSolutionType=lambda: self.solution_type,
                                      GetModule=self.get_module)
        self.calls = []
        self.after_edit = after_edit
        self.edit_result = edit_result

    def get_module(self, name):
        assert name == "BoundarySetup"
        return SimpleNamespace(GetExcitations=lambda: self.excitations)

    def edit_sources(self, assignment, **kwargs):
        self.calls.append((copy.deepcopy(assignment), kwargs))
        self.osolution.magnitudes = [assignment[name + ":1"][0] for name in self.osolution.names]
        self.osolution.phases = [assignment[name + ":1"][1] for name in self.osolution.names]
        self.osolution.post_processing = kwargs["include_port_post_processing"]
        if self.after_edit is not None:
            self.after_edit(self)
        return self.edit_result


def apply(hfss, simir):
    return apply_unit_lumped_source(hfss, simir, source_id="output", native_port_names=NAMES)


def test_plan_preserves_source_powers_and_binds_entire_basis(simir):
    before = copy.deepcopy(simir)
    plan = plan_unit_lumped_source(simir, source_id="output", native_port_names=NAMES)
    assert simir == before
    assert [(row["native_token"], row["power_w"], row["phase_deg"]) for row in plan["sources"]] == [
        ("port1:1", 0.0, 0.0), ("port2:1", 1.0, 0.0)]
    assert len(plan["source_simir_sha256"]) == 64
    changed = copy.deepcopy(simir)
    changed["metadata"]["assumptions"].append("Source changed")
    assert plan_unit_lumped_source(changed, source_id="output", native_port_names=NAMES)["source_simir_sha256"] != plan["source_simir_sha256"]


def test_apply_checks_native_order_and_explicit_disabled_post_processing(simir):
    before = copy.deepcopy(simir)
    hfss = FakeHfss()
    result = apply(hfss, simir)
    assert simir == before
    assert hfss.calls == [({"port1:1": ("0W", "0deg"), "port2:1": ("1W", "0deg")},
                           {"include_port_post_processing": False, "max_available_power": None,
                            "use_incident_voltage": False})]
    assert [(row["source_id"], row["power_w"]) for row in result["native_readback"]["sources"]] == [
        ("output", 1.0), ("input", 0.0)]
    assert result["schema"] == "metaclaw.hfss-unit-lumped-source/2"
    assert result["assignment"] == {"port1:1":["0W", "0deg"], "port2:1":["1W", "0deg"]}
    assert result["native_source_tuple_verified"] is True
    assert result["specify_system_power_requested"] is False
    assert result["specify_system_power_native_readback_available"] is False
    for flag in ("training_admitted", "solve_performed", "field_export_performed", "scientific_validation_performed", "source_input_modified"):
        assert result[flag] is False


@pytest.mark.parametrize("change", [
    lambda h: setattr(h, "solution_type", "DrivenTerminal"),
    lambda h: setattr(h, "excitations", ["port1:1", "Wave Port", "port2:1", "Lumped Port"]),
    lambda h: setattr(h, "excitations", ["port1", "Lumped Port", "port2", "Lumped Port"]),
    lambda h: setattr(h, "excitations", ["port1:1", "Lumped Port", "port1:1", "Lumped Port"]),
    lambda h: setattr(h, "excitations", ["port1:1", "Lumped Port", "port2:1"]),
    lambda h: setattr(h.osolution, "names", ["port2", "port1", "unbound"]),
    lambda h: setattr(h.osolution, "names", ["port2", "port2"]),
    lambda h: setattr(h.osolution, "modes", ["2", "1"]),
    lambda h: setattr(h.osolution, "modes", ["1"]),
])
def test_native_roster_type_and_modes_fail_before_edit(simir, change):
    hfss = FakeHfss()
    change(hfss)
    with pytest.raises((ValueError, RuntimeError)):
        apply(hfss, simir)
    assert hfss.calls == []


@pytest.mark.parametrize("field,value", [
    ("magnitudes", ["0.9W", "0W"]),
    ("magnitudes", ["1W", "0.01W"]),
    ("magnitudes", ["1V", "0W"]),
    ("magnitudes", ["1e999W", "0W"]),
    ("magnitudes", ["source_power", "0W"]),
    ("magnitudes", ["1W"]),
    ("phases", ["1deg", "0deg"]),
    ("phases", ["0rad", "0deg"]),
    ("phases", None),
    ("modes", ["1", "2"]),
    ("names", ["port2", "unbound"]),
    ("post_processing", True),
    ("post_processing", "false"),
    ("post_processing", 1),
    ("post_processing", None),
])
def test_fresh_native_readbacks_must_match_exact_basis(simir, field, value):
    hfss = FakeHfss(after_edit=lambda h: setattr(h.osolution, field, value))
    with pytest.raises(RuntimeError):
        apply(hfss, simir)
    assert len(hfss.calls) == 1


@pytest.mark.parametrize("result", [False, None, 1])
def test_edit_requires_literal_true(simir, result):
    with pytest.raises(RuntimeError, match="return True"):
        apply(FakeHfss(edit_result=result), simir)


@pytest.mark.parametrize("kind,modes", [("wave_port", 1), ("floquet_port", 1), ("lumped_port", 2), ("lumped_port", True)])
def test_other_source_regimes_and_multimode_are_explicitly_unsupported(simir, kind, modes):
    simir["excitations"][0].update(kind=kind, waveform={"modes": modes})
    hfss = FakeHfss()
    with pytest.raises(ValueError):
        apply(hfss, simir)
    assert not hfss.calls


@pytest.mark.parametrize("names", [{"input": "port1"}, {**NAMES, "other": "port3"}, {"input": "port1", "output": "port1"}])
def test_incomplete_extra_or_aliased_name_bindings_are_rejected(simir, names):
    with pytest.raises(ValueError):
        plan_unit_lumped_source(simir, source_id="output", native_port_names=names)


def test_explicit_constant_native_quantity_format_is_supported(simir):
    def native_display(hfss):
        hfss.osolution.magnitudes = [" 1.000e+0 W ", "-0W"]
        hfss.osolution.phases = ["+0.0 deg", "0DEG"]
    result = apply(FakeHfss(after_edit=native_display), simir)
    assert result["schema"] == "metaclaw.hfss-unit-lumped-source/2"
    assert result["assignment"] == {"port1:1":["0W", "0deg"], "port2:1":["1W", "0deg"]}
    assert result["native_source_tuple_verified"] is True


def test_readback_only_does_not_reapply_or_repair_source_drift(simir):
    hfss = FakeHfss()
    apply(hfss, simir)
    result = readback_unit_lumped_source(hfss, simir, source_id="output", native_port_names=NAMES)
    assert result["readback_only"] is True and len(hfss.calls) == 1
    hfss.osolution.magnitudes = ["0W", "1W"]
    with pytest.raises(RuntimeError, match="power or phase differs"):
        readback_unit_lumped_source(hfss, simir, source_id="output", native_port_names=NAMES)
    assert len(hfss.calls) == 1


@pytest.mark.parametrize("raw,expected", [(False, False), (True, True), (0, False), (1, True)])
def test_documented_postprocessing_flag_preserves_exact_raw_type(raw, expected):
    result = normalize_port_post_processing(raw)
    assert result == {"getter": "GetIncludePortPostProcessing", "value": expected,
                      "raw_value": raw, "raw_python_type": type(raw).__name__}
    assert type(result["value"]) is bool and type(result["raw_value"]) is type(raw)


class IntegerSubclass(int):
    pass


class TruthyFlag:
    def __bool__(self):
        raise AssertionError("Untrusted truthiness must not execute")


@pytest.mark.parametrize("raw", [None, "false", "true", "0", "1", 0.0, 1.0, -1, 2,
    [], {}, IntegerSubclass(0), IntegerSubclass(1), TruthyFlag()])
def test_postprocessing_rejects_other_types_without_coercion(raw):
    with pytest.raises(RuntimeError, match="literal bool or built-in integer"):
        normalize_port_post_processing(raw)


def test_actual_field4_integer_zero_readback_is_verified_without_repair(simir):
    # Actual field4 GetIncludePortPostProcessing returned built-in integer0.
    # Native report SHA ee3855735d697454bc3ab306ad3bba765270d9c4b38ba6ef8eff9abbfa9adf4b.
    hfss = FakeHfss(after_edit=lambda h: setattr(h.osolution, "post_processing", 0))
    result = apply(hfss, simir)
    assert result["native_readback"]["include_port_post_processing"] is False
    assert result["native_readback"]["port_post_processing_readback"] == {
        "getter": "GetIncludePortPostProcessing", "value": False, "raw_value": 0, "raw_python_type": "int"}
    assert len(hfss.calls) == 1 and result["specify_system_power_native_readback_available"] is False
    result = readback_unit_lumped_source(hfss, simir, source_id="output", native_port_names=NAMES)
    assert result["readback_only"] is True and len(hfss.calls) == 1
    hfss.osolution.post_processing = 1
    with pytest.raises(RuntimeError, match="disabled port post-processing"):
        readback_unit_lumped_source(hfss, simir, source_id="output", native_port_names=NAMES)
    assert len(hfss.calls) == 1
