from __future__ import annotations

import pytest

from touchstone_utils import parse_touchstone
from validation.scattering_invariants import screen_parsed_touchstone_invariants


def test_two_port_parser_preserves_full_matrix_in_touchstone_order() -> None:
    parsed = parse_touchstone(
        """# GHz S RI R 50
1.0 0.1 0.0 0.8 0.1 0.8 0.1 0.1 0.0
2.0 0.2 0.0 0.7 0.0 0.7 0.0 0.2 0.0
""",
        is_content=True,
    )
    assert parsed["n_ports"] == 2
    assert parsed["S_matrices"][0] == [
        [[0.1, 0.0], [0.8, 0.1]],
        [[0.8, 0.1], [0.1, 0.0]],
    ]
    assert parsed["S12_real"] == parsed["S21_real"]
    assert parsed["S22_real"] == [0.1, 0.2]


def test_parsed_touchstone_flows_into_invariant_screen() -> None:
    parsed = parse_touchstone(
        """# GHz S RI R 50
1.0 0.1 0.0 0.8 0.1 0.8 0.1 0.1 0.0
2.0 0.2 0.0 0.7 0.0 0.7 0.0 0.2 0.0
""",
        is_content=True,
    )
    report = screen_parsed_touchstone_invariants(
        parsed,
        linear_time_invariant=True,
        power_wave_normalized=True,
        passive_expected=True,
        reciprocal_expected=True,
    )
    assert report["terminal"] == "verified"
    assert report["adapter"]["sample_count_forwarded"] == 2


def test_touchstone_adapter_does_not_infer_power_wave_normalization() -> None:
    parsed = parse_touchstone("# GHz S RI R 50\n1.0 0.5 0.0\n", is_content=True)
    report = screen_parsed_touchstone_invariants(
        parsed,
        linear_time_invariant=True,
        power_wave_normalized=False,
        passive_expected=True,
        reciprocal_expected=False,
    )
    assert report["terminal"] == "outside_validity_domain"


def test_collectively_nonpassive_touchstone_is_rejected() -> None:
    parsed = parse_touchstone(
        "# GHz S RI R 50\n1.0 0.6 0.0 0.6 0.0 0.6 0.0 0.6 0.0\n",
        is_content=True,
    )
    report = screen_parsed_touchstone_invariants(
        parsed,
        linear_time_invariant=True,
        power_wave_normalized=True,
        passive_expected=True,
        reciprocal_expected=True,
    )
    assert report["terminal"] == "violated"
    assert report["diagnostics"]["maximum_singular_value"] == pytest.approx(1.2)


def test_non_s_parameter_touchstone_fails_closed() -> None:
    parsed = parse_touchstone(
        "# GHZ Z RI R 50\n1.0 50 0 0 0 0 0 50 0", is_content=True
    )
    report = screen_parsed_touchstone_invariants(
        parsed,
        linear_time_invariant=True,
        power_wave_normalized=True,
        passive_expected=True,
        reciprocal_expected=True,
    )
    assert report["terminal"] == "insufficient_evidence"
    assert "touchstone_parameter_type_must_be_s" in report["input_errors"]


def test_partial_touchstone_row_fails_closed_instead_of_disappearing() -> None:
    parsed = parse_touchstone(
        "# GHZ S RI R 50\n1.0 0.1 0 0.2 0 0.2 0 0.1 0\n2.0 0.9 0 0.1 0",
        is_content=True,
    )
    report = screen_parsed_touchstone_invariants(
        parsed,
        linear_time_invariant=True,
        power_wave_normalized=True,
        passive_expected=True,
        reciprocal_expected=True,
    )
    assert report["terminal"] == "insufficient_evidence"
    assert "touchstone_parse_incomplete" in report["input_errors"]
