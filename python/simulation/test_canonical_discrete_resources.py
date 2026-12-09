"""Retained native Discrete profile and adversarial no-launch resource checks."""
from copy import deepcopy
import hashlib
from pathlib import Path

import pytest

from simulation.adapters.hfss_construction.backend import load_backend
from simulation.adapters.hfss_construction.discrete_resources import from_study
from simulation.simir.design_builders import build_hollow_cube_unit_cell

FIXTURE = Path(__file__).parent / "tests/fixtures/canonical-design/v242-manual-discrete9.prof"
RAW = FIXTURE.read_bytes()
TEXT = RAW.decode("latin-1")
STUDY = build_hollow_cube_unit_cell(dict(frequency_ghz=77, edge_lambda=.5, void_lambda=.25,
    pitch_lambda=.6, material_name="PLA", eps_r=2.55, loss_tangent=.01, sweep_points=9),
    created_at="2026-09-08T00:00:00Z")["simir"]["studies"][0]
CONTRACT = from_study(STUDY, excitation_count=2)


def assess(raw=RAW, contract=CONTRACT):
    return load_backend().assess_fresh_canary_resource_profile(raw, expected_project="CanonicalDesign",
        expected_design="HFSSDesign1", expected_setup="study_design", expected_frequency="77GHz",
        minimum_adaptive_passes=2, discrete_profile_contract=contract)


def test_completed_native_nine_frequency_profile_has_separate_adaptive_and_sweep_rows():
    assert hashlib.sha256(RAW).hexdigest() == "dc297595eb35ca13bc0471abf1661a40295ac225740d7cfad1ebfff63745968e"
    result = assess()
    assert result["accepted"], result["errors"]
    assert result["sha256"] == hashlib.sha256(RAW).hexdigest()
    assert result["expected"]["discrete_profile_contract"] == CONTRACT
    assert len(result["observed"]["adaptive_matrix_rows"]) == 3
    discrete = result["observed"]["discrete_sweep"]
    assert len(discrete["matrix_rows"]) == 8
    assert len(discrete["frequency_observations"]) == 9
    assert discrete["frequency_observations"][0]["profile_observation"] == "native_cache_reuse"
    assert not discrete["stored_field_presence_verified"]
    assert not discrete["per_frequency_convergence_verified"]
    # Explicit opt-in preserves the historical canary's adaptive-only contract.
    assert not assess(contract=None)["accepted"]


@pytest.mark.parametrize("label,changed", [
    ("wrong_first_frequency", TEXT.replace("Frequency - 84.7GHz", "Frequency - 84.6GHz")),
    ("missing_frequency", TEXT.replace("  Frequency - 82.775GHz", "  Missing - 82.775GHz")),
    ("wrong_count", TEXT.replace("9 Frequencies", "8 Frequencies")),
    ("bad_cache", TEXT.replace("Frequency: 77GHz has already been solved", "Frequency: 78GHz has already been solved")),
    ("extra_cache", TEXT.replace("Frequency: 77GHz has already been solved", "Frequency: 77GHz has already been solved\n Frequency: 84.7GHz has already been solved")),
    ("wrong_cores", TEXT.replace("Type: DCA, Cores: 4", "Type: DCA, Cores: 8")),
    ("wrong_summary", TEXT.replace("Total number of cores: 4", "Total number of cores: 8")),
    ("wrong_tasks", TEXT.replace("Tasks: 1", "Tasks: 2")),
    ("auto", TEXT.replace("Type: Manual", "Type: Auto")),
    ("nonzero_gpu", TEXT.replace("  Two Level", "  GPU  GPUs: 1\n  Two Level")),
    ("bad_terminal", TEXT.replace("Normal Completion", "Abnormal Completion")),
    ("duplicate_process", TEXT+TEXT),
    ("missing_recovery", TEXT.replace("  Field Recovery", "  Recovery omitted", 1)),
    ("bad_excitations", TEXT.replace("Excitations: 2", "Excitations: 1")),
    ("other_sweep", TEXT.replace("Solution - DesignSweep", "Solution - OtherSweep")),
    ("missing_matrix", TEXT.replace("  Matrix Solve", "  Matrix missing", 4)),
])
def test_profile_mutations_cannot_pass(label, changed):
    # Missing the first adaptive Field Recovery is checked separately below;
    # resource proof requires matrix/allocation while convergence is independent.
    if label == "missing_recovery":
        changed = TEXT.replace("  Field Recovery", "  Recovery omitted")
    result = assess(changed.encode("latin-1"))
    assert not result["accepted"], label


def test_roster_and_source_parameters_are_bound_before_native_work():
    changed = deepcopy(CONTRACT); changed["frequency_hz"][1] += 1e6
    assert not assess(contract=changed)["accepted"]
    changed = deepcopy(CONTRACT); changed["excitation_count"] = 1
    assert not assess(contract=changed)["accepted"]
    changed = deepcopy(CONTRACT); changed["unused"] = True
    assert not assess(contract=changed)["accepted"]
    with pytest.raises(ValueError):
        from_study({**STUDY, "sweeps": []}, excitation_count=2)
    # Native call passes an exact registry-bound count plus source study.
    source = (Path(__file__).parent/"adapters/hfss_construction/canonical_design.py").read_text()
    assert 'discrete_profile_contract=discrete_contract' in source
    assert 'excitation_count=len(source_binding["native_source_order"])' in source


@pytest.mark.parametrize("before,after", [
    ("Cores: 4", "Cores: 8"),
    ("Max number of processes/frequency: 1", "Max number of processes/frequency: 2"),
    ("Total number of cores: 4", "Total number of cores: 8"),
    ("Excitations: 2", "Excitations: 1"),
    ("  Matrix Solve", "  Matrix missing"),
    ("  Field Recovery", "  Recovery missing"),
])
def test_sweep_only_mutations_fail_with_valid_adaptive_history(before, after):
    marker = "  Solution - DesignSweep"
    adaptive, sweep = TEXT.split(marker, 1)
    assert before in sweep
    changed = adaptive + marker + sweep.replace(before, after, 1)
    assert not assess(changed.encode("latin-1"))["accepted"]
