import copy
import math

import pytest

from metaclaw_solvers.nuhertz import NuhertzError, validate_spec
from metaclaw_solvers.nuhertz.spec import band_edges


def test_normalization_preserves_materials_and_geometric_center(distributed_spec):
    original = copy.deepcopy(distributed_spec)
    actual = validate_spec(distributed_spec)
    assert distributed_spec == original
    assert actual["substrate"] == original["substrate"]
    lower, upper = band_edges(actual)
    assert math.sqrt(lower * upper) == pytest.approx(actual["f0_hz"])
    assert upper - lower == pytest.approx(actual["bw_hz"])
    assert (lower + upper) / 2 != actual["f0_hz"]


@pytest.mark.parametrize("change", [
    {"python_executable": "arbitrary.exe"}, {"aedt_version": "2024.2"}, {"timeout": 10000},
    {"output_path": "arbitrary"}, {"design_kind": "hfss"}, {"filter_type": "elliptic"},
    {"filter_class": "low_pass"}, {"topology": "hairpin"}, {"order": True}, {"order": 5.0},
    {"order": 13}, {"f0_hz": float("nan")}, {"f0_hz": True}, {"f0_hz": "2.4GHz"},
    {"f0_hz": float("inf")}, {"bw_hz": 0}, {"bw_hz": 3e9}, {"z0": 1}, {"ripple_db": 0},
    {"f0_hz": 10**400}, {"f0_hz": -(10**400)}, {"bw_hz": 10**400},
])
def test_rejects_unsupported_or_nonfinite_values(lumped_spec, change):
    with pytest.raises(NuhertzError) as error:
        validate_spec(dict(lumped_spec, **change))
    assert error.value.code == "invalid_spec"
    assert error.value.http_status == 422


@pytest.mark.parametrize("raw", [None, [], "filter", {}, {1: 2}])
def test_invalid_envelopes(raw):
    with pytest.raises(NuhertzError):
        validate_spec(raw)


def test_conditional_fields_are_not_ignored(lumped_spec, distributed_spec):
    with pytest.raises(NuhertzError):
        validate_spec(dict(lumped_spec, filter_type="butterworth"))
    with pytest.raises(NuhertzError):
        validate_spec(dict(lumped_spec, substrate=distributed_spec["substrate"]))
    butterworth = dict(lumped_spec, filter_type="butterworth")
    del butterworth["ripple_db"]
    assert "ripple_db" not in validate_spec(butterworth)


@pytest.mark.parametrize("order", [2, 4, 6, 8, 10, 12])
def test_even_chebyshev_is_rejected_before_native_execution(lumped_spec, distributed_spec, order):
    # Native 2025 R2's equal-termination even-order mode modifies the canonical
    # Chebyshev prototype; it failed the independent 0.05 dB reference gate.
    for spec in (lumped_spec, distributed_spec):
        spec["order"] = order
        with pytest.raises(NuhertzError, match="only at odd orders") as failure:
            validate_spec(spec)
        assert failure.value.http_status == 422
        spec["filter_type"] = "butterworth"
        del spec["ripple_db"]
        assert validate_spec(spec)["order"] == order


@pytest.mark.parametrize("order", [3, 5, 7, 9, 11])
def test_supported_odd_chebyshev_order_is_preserved(lumped_spec, order):
    assert validate_spec(dict(lumped_spec, order=order))["order"] == order


@pytest.mark.parametrize("change", [{"name": "x\nwrong"}, {"name": ""}, {"er": "4.4"},
                                     {"tand": -.1}, {"h_mm": .001}, {"metal_thickness_um": 2000},
                                     {"conductor": "gold"}])
def test_substrate_rejection(distributed_spec, change):
    distributed_spec["substrate"].update(change)
    with pytest.raises(NuhertzError):
        validate_spec(distributed_spec)
