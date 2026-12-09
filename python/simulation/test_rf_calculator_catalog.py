"""Shared RF schemas reject ambiguous inputs before existing equations run."""
from copy import deepcopy
import inspect
import json

import pytest
from simulation.rf_calc import CALCULATORS
from simulation.rf_calculator_catalog import CalculatorInputError, execute_calculator, public_catalog


CATALOG = {entry["id"]: entry for entry in public_catalog()}


def test_catalog_covers_exact_registry_signatures_and_is_detached():
    assert len(CATALOG) == 27
    assert set(CATALOG) == set(CALCULATORS)
    for identifier, entry in CATALOG.items():
        assert set(entry["parameters"]["properties"]) == set(inspect.signature(CALCULATORS[identifier]["fn"]).parameters)
        assert entry["parameters"]["additionalProperties"] is False
        assert entry["title"] and entry["description"]
    json.dumps(public_catalog(), allow_nan=False)
    changed = public_catalog()
    changed[0]["parameters"]["properties"].clear()
    assert public_catalog()[0]["parameters"]["properties"]


def test_public_json_schemas_accept_examples_and_default_cpw_mode():
    from jsonschema import Draft202012Validator
    for entry in CATALOG.values():
        Draft202012Validator.check_schema(entry["parameters"])
        Draft202012Validator(entry["parameters"]).validate(entry["example"])
    entry = CATALOG["grounded_coplanar_synthesis"]
    implicit_width = {name:value for name,value in entry["example"].items() if name != "solve_for"}
    Draft202012Validator(entry["parameters"]).validate(implicit_width)
    answer = execute_calculator(entry["id"], implicit_width)
    assert answer["synthesis"]["solve_for"] == "width"


@pytest.mark.parametrize("identifier", sorted(CATALOG))
def test_every_shared_example_executes_actual_existing_equation(identifier):
    submitted = deepcopy(CATALOG[identifier]["example"])
    result = execute_calculator(identifier, submitted)
    assert result["status"] == "calculated"
    assert "error" not in result
    assert submitted == CATALOG[identifier]["example"]
    normalized = deepcopy(result["submitted_inputs"])
    if identifier == "impedance_matching":
        load = normalized["z_load"]
        normalized["z_load"] = complex(load["real"], load["imag"])
    expected = CALCULATORS[identifier]["fn"](**normalized)
    for name, value in expected.items():
        assert result[name] == value
    json.dumps(result, allow_nan=False)


@pytest.mark.parametrize("bad", [True, None, "2.4", float("nan"), float("inf"), 0, -1, 10**1000])
def test_nonnumeric_nonfinite_nonpositive_frequency_rejected(bad):
    with pytest.raises(CalculatorInputError):
        execute_calculator("free_space_path_loss", {"freq_ghz":bad, "distance_m":100})


def test_missing_inputs_are_actionable_and_never_use_old_frequency_defaults():
    with pytest.raises(CalculatorInputError) as raised:
        execute_calculator("microstrip_impedance", {"w_mm":1.2,"h_mm":1.6,"eps_r":4.4})
    assert raised.value.missing_inputs == ["freq_ghz"]
    assert raised.value.missing == ["freq_ghz"]
    assert "freq_ghz" in str(raised.value)
    with pytest.raises(CalculatorInputError) as raised:
        execute_calculator("free_space_path_loss", {})
    assert set(raised.value.missing_inputs) == {"freq_ghz","distance_m"}


@pytest.mark.parametrize("identifier,alternatives", [
    ("dbm_watts", {"dbm":20,"watts":.1}),
    ("wavelength_freq", {"freq_ghz":2.4,"wavelength_mm":125}),
    ("vswr_return_loss", {"vswr":2,"return_loss_db":10,"gamma":.3}),
])
def test_conversion_requires_exactly_one_explicit_mode(identifier, alternatives):
    for params in ({}, alternatives):
        with pytest.raises(CalculatorInputError, match="exactly one"):
            execute_calculator(identifier, params)
    for name, value in alternatives.items():
        result = execute_calculator(identifier, {name:value})
        assert result["submitted_inputs"][name] == value


def test_unknown_id_field_and_nested_stage_fields_rejected():
    with pytest.raises(CalculatorInputError, match="Unknown calculator"):
        execute_calculator("system", {})
    with pytest.raises(CalculatorInputError, match="Unknown params"):
        execute_calculator("dbm_watts", {"dbm":20,"command":"anything"})
    with pytest.raises(CalculatorInputError, match="ip3_dbm"):
        execute_calculator("noise_figure_cascade", {"stages":[{"gain_db":15,"nf_db":1,"ip3_dbm":20}]})
    with pytest.raises(CalculatorInputError) as raised:
        execute_calculator("noise_figure_cascade", {"stages":[{"gain_db":15}]})
    assert raised.value.missing_inputs == ["stages[0].nf_db"]


def test_load_object_and_stages_remain_json_and_declared_defaults_visible():
    result = execute_calculator("impedance_matching", CATALOG["impedance_matching"]["example"])
    assert result["submitted_inputs"]["z_load"] == {"real":30,"imag":15}
    assert set(result["defaulted_inputs"]) == {"z0","topology"}
    assert result["submitted_inputs"]["z0"] == 50
    cascade = execute_calculator("noise_figure_cascade", {"stages":[{"gain_db":15,"nf_db":1.2}]})
    assert cascade["defaulted_inputs"] == ["stages[0].name"]
    assert cascade["submitted_inputs"]["stages"][0]["name"] == "Stage"


@pytest.mark.parametrize("dimension", ["width","gap"])
def test_cpw_inverse_requires_fixed_dimension_and_preserves_solved_inputs(dimension):
    params = {"target_ohm":50,"height_mm":1.6,"eps_r":4.4,"solve_for":dimension}
    fixed = "gap_mm" if dimension == "width" else "width_mm"
    solved = dimension + "_mm"
    with pytest.raises(CalculatorInputError) as raised:
        execute_calculator("grounded_coplanar_synthesis", params)
    assert raised.value.missing_inputs == [fixed]
    params[fixed] = .3 if dimension == "width" else 1.5
    result = execute_calculator("grounded_coplanar_synthesis", params)
    assert solved in result["inputs"] and solved not in result["submitted_inputs"]
    assert result["Z0_ohm"] == pytest.approx(50, rel=1e-9)
    with pytest.raises(CalculatorInputError, match="Omit"):
        execute_calculator("grounded_coplanar_synthesis", {**params,solved:1})


def test_band_filter_requires_bandwidth_and_checks_frequency_relationship():
    params = {"filter_type":"bandpass","response":"butterworth","order":3,"freq_ghz":2.4}
    with pytest.raises(CalculatorInputError) as raised:
        execute_calculator("filter_synthesis", params)
    assert raised.value.missing_inputs == ["bw_ghz"]
    with pytest.raises(CalculatorInputError, match="smaller"):
        execute_calculator("filter_synthesis", {**params,"bw_ghz":5})
    result = execute_calculator("filter_synthesis", {**params,"bw_ghz":.2})
    assert result["bw_ghz"] == .2


def test_microstrip_inverse_cannot_silently_clip_unreachable_target():
    with pytest.raises(CalculatorInputError, match="not reachable"):
        execute_calculator("microstrip_width", {"z0_target":10000,"h_mm":1.6,"eps_r":4.4})


@pytest.mark.parametrize("identifier,params", [
    ("impedance_matching", {"z_load":{"real":30,"imag":15},"freq_ghz":2.4,"topology":"Pi"}),
    ("impedance_matching", {"z_load":{"real":50,"imag":0},"freq_ghz":2.4}),
    ("skin_depth", {"freq_ghz":1,"metal":"unobtainium"}),
    ("noise_figure_cascade", {"stages":[]}),
    ("ris_element_gain", {"n_rows":2.5,"n_cols":8}),
    ("ris_element_gain", {"n_rows":8,"n_cols":8,"element_efficiency":1.1}),
    ("array_factor", {"n_elements":1000000,"spacing_wl":.5,"theta_steer_deg":0,"theta_scan_deg":0}),
    ("vswr_return_loss", {"gamma":1.1}),
])
def test_invalid_enum_nested_domain_and_bounded_work_rejected(identifier, params):
    with pytest.raises(CalculatorInputError):
        execute_calculator(identifier, params)
