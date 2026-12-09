import copy
from pathlib import Path
from types import SimpleNamespace

import pytest

from metaclaw_solvers.nuhertz import NuhertzError, validate_spec
from metaclaw_solvers.nuhertz.native import synthesize, validate_native_result


def test_exact_lc_mapping_and_evidence(lumped_spec, runtime, vendor):
    api, state = vendor
    result = synthesize(lumped_spec, runtime, api=api)
    assert state.factory_calls == ["2025.2"]
    assert state.closed
    attr = state.design.attributes.values
    assert attr == {"filter_class": "BAND_PASS", "filter_type": "CHEBYSHEV_I", "filter_order": 5,
                    "arith_symmetry": False, "asymmetric": False, "pass_band_definition": "CENTER_FREQUENCY",
                    "pass_band_center_frequency": "2400000000 Hz", "pass_band_width_frequency": "200000000 Hz",
                    "pass_band_ripple": "0.1 dB"}
    topology = state.design.topology.values
    assert topology["source_resistance"] == topology["load_resistance"] == "75"
    assert topology["first_shunt"] is False
    assert all(value is False for key, value in topology.items() if key not in {"source_resistance", "load_resistance"})
    assert result["geometry"] is None
    assert result["solver_execution_verified"] is True
    assert result["result_semantics_verified"] is False
    assert "ideal" in result["warnings"][0]
    assert result["response_ideal"]["f_hz"] == [1e9, 2.4e9, 4e9]  # PyAEDT already converts rad/s to Hz.
    assert [call[0] for call in state.calls] == ["S21_DB", "S11_DB"]


def test_exact_microstrip_mapping_uses_supplied_values(distributed_spec, runtime, vendor):
    api, state = vendor
    result = synthesize(distributed_spec, runtime, api=api)
    assert state.design.topology.topology_type == "PARALLEL_EDGE_COUPLED"
    assert state.design.topology.quick_optimize is False
    assert "first_shunt" not in state.design.topology.values
    assert state.events == ["open:lumped", "close:lumped", "open:distributed", "close:distributed"]
    assert result["native"]["response_source"] == "nuhertz_lumped_ideal_prototype"
    assert result["native"]["response_design_kind"] == "lumped"
    assert result["native"]["response_aedt_version"] == runtime.aedt_version
    expected_prototype = {key: value for key, value in result["spec"].items() if key != "substrate"}
    expected_prototype.update(design_kind="lumped", topology="ladder")
    assert result["native"]["response_spec"] == expected_prototype
    assert {key: value for key, value in state.designs[0].attributes.values.items() if key != "arith_symmetry"} == state.designs[1].attributes.values
    assert state.designs[1].attributes.arith_symmetry is False
    assert state.design.substrate.values == {
        "substrate_type": "MICROSTRIP", "substrate_er": "4.3", "substrate_loss_tangent": "0.021",
        "substrate_resistivity": "COPPER", "substrate_dielectric_height": "1.6 mm",
        "substrate_conductor_thickness": "35 um", "substrate_cover_height_enabled": False}
    assert result["spec"]["substrate"]["name"] == "FR-4 supplied sample"
    assert state.closed


@pytest.mark.parametrize("failure", ["prototype_response", "distributed_creation", "distributed_netlist"])
def test_mixed_stage_failure_never_returns_a_partial_result(distributed_spec, runtime, vendor, failure):
    api, state = vendor
    if failure == "prototype_response":
        state.fail_ideal = True
    elif failure == "distributed_creation":
        state.fail_creation = "distributed"
    else:
        state.fail_synthesis = True
    with pytest.raises(RuntimeError):
        synthesize(distributed_spec, runtime, api=api)
    assert state.active is None
    assert state.events[:2] == ["open:lumped", "close:lumped"]
    if failure == "distributed_netlist":
        assert state.events[-2:] == ["open:distributed", "close:distributed"]
    else:
        assert state.events == ["open:lumped", "close:lumped"]


def test_prototype_result_cannot_be_relabelled_or_rebound(distributed_spec, runtime, vendor):
    api, _ = vendor
    result = synthesize(distributed_spec, runtime, api=api)
    for field, replacement in (("response_source", "distributed_physical_response"),
                               ("response_design_kind", "distributed"), ("response_aedt_version", "2024.2")):
        changed = copy.deepcopy(result)
        changed["native"][field] = replacement
        with pytest.raises(NuhertzError, match="provenance"):
            validate_native_result(changed, validate_spec(distributed_spec), runtime.aedt_version)
    result["native"]["response_spec"]["f0_hz"] *= 2
    with pytest.raises(NuhertzError, match="provenance"):
        validate_native_result(result, validate_spec(distributed_spec), runtime.aedt_version)


def test_native_failure_always_closes_design(lumped_spec, runtime, vendor):
    api, state = vendor
    state.fail_synthesis = True
    with pytest.raises(RuntimeError, match="vendor failure"):
        synthesize(lumped_spec, runtime, api=api)
    assert state.closed


def test_synthesis_cannot_silently_change_load(lumped_spec, runtime, vendor):
    api, state = vendor
    state.change_load = True
    with pytest.raises(NuhertzError, match="changed load_resistance"):
        synthesize(lumped_spec, runtime, api=api)
    assert state.closed


def test_wrong_installation_and_loaded_version_fail_closed(lumped_spec, runtime, vendor):
    api, state = vendor
    api.installed_versions = {"2025.2": str(Path("some-other-installation").resolve())}
    with pytest.raises(NuhertzError, match="different AEDT installation"):
        synthesize(lumped_spec, runtime, api=api)
    assert not state.factory_calls
    api.installed_versions = {"2025.2": str(runtime.aedt_root)}
    api.dll_interface = lambda: SimpleNamespace(api_version=lambda: "2024.2")
    with pytest.raises(NuhertzError, match="Loaded FilterSolutions API version"):
        synthesize(lumped_spec, runtime, api=api)
    assert state.closed


@pytest.mark.parametrize("mutation", ["nonfinite", "grid", "netlist", "version", "spec", "scientific", "geometry", "span"])
def test_result_transport_rejects_false_claims_and_bad_arrays(lumped_spec, runtime, vendor, mutation):
    api, _ = vendor
    result = copy.deepcopy(synthesize(lumped_spec, runtime, api=api))
    if mutation == "nonfinite": result["response_ideal"]["s11_db"][1] = float("nan")
    elif mutation == "grid": result["response_ideal"]["f_hz"].reverse()
    elif mutation == "netlist": result["native"]["netlist"] = " "
    elif mutation == "version": result["native"]["aedt_version"] = "2024.2"
    elif mutation == "spec": result["spec"]["z0"] = 50
    elif mutation == "scientific": result["result_semantics_verified"] = True
    elif mutation == "geometry": result["geometry"] = {"fabricated": True}
    elif mutation == "span": result["response_ideal"]["f_hz"] = [1, 2, 3]
    with pytest.raises(NuhertzError):
        validate_native_result(result, validate_spec(lumped_spec), runtime.aedt_version)
