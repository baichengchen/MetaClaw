"""Actual cq04 profile regression; importing/assessing never starts HFSS."""
from pathlib import Path

import pytest

from simulation.adapters.hfss_construction.backend import load_backend


RAW = (Path(__file__).parent / "tests/fixtures/canonical-design/v242-rfic60-discrete5.prof").read_bytes()
CONTRACT = {"schema": "metaclaw.hfss-canonical-discrete-resource-contract/1", "sweep": "Physical60",
            "excitation_count": 2, "frequency_hz": [58e9, 59e9, 60e9, 61e9, 62e9]}


def assess(frequency="60000000000Hz", raw=RAW):
    return load_backend().assess_fresh_canary_resource_profile(raw, expected_project="CanonicalDesign",
        expected_design="HFSSDesign1", expected_setup="physical60", expected_frequency=frequency,
        minimum_adaptive_passes=3, discrete_profile_contract=CONTRACT)


@pytest.mark.parametrize("frequency", ["60GHz", "60000MHz", "60000000000Hz", "6e10Hz", ".06THz"])
def test_actual_native_profile_accepts_exact_equivalent_frequency_units(frequency):
    result = assess(frequency)
    assert result["accepted"], result["errors"]
    assert len(result["observed"]["adaptive_matrix_rows"]) == 3
    assert len(result["observed"]["discrete_sweep"]["frequency_observations"]) == 5


@pytest.mark.parametrize("frequency", ["60000000001Hz", "59GHz", "nanGHz", "-60GHz", "60", "60GHz trailing"])
def test_frequency_conversion_does_not_weaken_exact_binding(frequency):
    assert not assess(frequency)["accepted"]


@pytest.mark.parametrize("old,new", [("Cores: 4", "Cores: 8"), ("Tasks: 1", "Tasks: 2"),
    ("Normal Completion", "Abnormal Completion"), ("Frequency: 60GHz", "Frequency: 61GHz")])
def test_actual_native_profile_retains_resource_and_terminal_guards(old, new):
    raw = RAW.decode("latin-1")
    assert old in raw
    assert not assess(raw=raw.replace(old, new).encode("latin-1"))["accepted"]


SINGLE = (Path(__file__).parent / "tests/fixtures/canonical-design/v242-rfic60-single60.prof").read_bytes()


def assess_single(raw=SINGLE, frequencies=None):
    contract = {**CONTRACT, "frequency_hz": [60e9] if frequencies is None else frequencies}
    return load_backend().assess_fresh_canary_resource_profile(raw, expected_project="CanonicalDesign",
        expected_design="HFSSDesign1", expected_setup="physical60", expected_frequency="60000000000Hz",
        minimum_adaptive_passes=3, discrete_profile_contract=contract)


def test_actual_singleton_native_profile_reuses_only_current_adaptive_solution():
    result = assess_single()
    assert result["accepted"], result["errors"]
    discrete = result["observed"]["discrete_sweep"]
    assert discrete["reused_current_adaptive_solution_only"] is True
    assert discrete["matrix_rows"] == []
    assert len(result["observed"]["adaptive_matrix_rows"]) == 3
    assert discrete["frequency_observations"][0]["profile_observation"] == "native_cache_reuse"


@pytest.mark.parametrize("old,new", [
    ("Single frequency simulation at 60GHz", "Single frequency simulation at 59GHz"),
    ("Single frequency simulation at 60GHz", ""),
    ("Frequency: 60GHz has already been solved", "Frequency: 59GHz has already been solved"),
    ("Frequency: 60GHz has already been solved", ""),
    ("Total Memory: 0 Bytes", "Total Memory: 1 MB"),
    ("Cores: 4", "Cores: 8"),
    ("Normal Completion", "Abnormal Completion"),
])
def test_singleton_cache_exception_retains_exact_native_guards(old,new):
    text = SINGLE.decode("latin-1")
    assert old in text
    assert not assess_single(text.replace(old,new).encode("latin-1"))["accepted"]


def test_singleton_cannot_stand_in_for_missing_frequency_band():
    assert not assess_single(frequencies=[59e9,60e9,61e9])["accepted"]
