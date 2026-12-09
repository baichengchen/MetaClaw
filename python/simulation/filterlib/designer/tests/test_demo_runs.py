"""Fast receipts checks using real circuits, without asserting an RF-mask pass."""
from __future__ import annotations

import shutil
import json
from copy import deepcopy
from contextlib import contextmanager
from dataclasses import replace
from datetime import datetime, timezone
from pathlib import Path

import pytest
import yaml

from simulation.filterlib.designer import demo_runs
from simulation.filterlib.designer.contracts import (
    DesignRun, Evaluation, FilterPhysicalDesign,
)


def _read(path: Path):
    return yaml.safe_load(path.read_text(encoding="utf-8"))


@contextmanager
def _owned_output():
    """Delete only this test's timestamped campaign beneath the retained root."""
    root = demo_runs.ROOT.resolve()
    root.mkdir(parents=True, exist_ok=True)
    path = root / datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S.%fZ")
    assert not path.exists()
    try:
        yield path
    finally:
        if path.exists():
            assert path.resolve().parent == root and path.name.endswith("Z")
            shutil.rmtree(path)


@pytest.fixture
def output_path():
    with _owned_output() as path:
        yield path


@pytest.fixture(scope="module")
def preflight_calls():
    return []


@pytest.fixture(scope="module")
def campaign(preflight_calls):
    real_preflight = demo_runs.harp_adapter.preflight

    def observe_preflight(design, settings):
        result = real_preflight(design, settings)
        preflight_calls.append({"design_revision": design.revision,
                                "settings": deepcopy(settings), "result": deepcopy(result)})
        return result

    def forbidden_native_dispatch(*args, **kwargs):
        raise AssertionError("Circuit demonstrators must never dispatch a native HARP solve")

    with _owned_output() as path, pytest.MonkeyPatch.context() as patch:
        patch.setattr(demo_runs.harp_adapter, "preflight", observe_preflight)
        patch.setattr(demo_runs.harp_adapter, "evaluate", forbidden_native_dispatch)
        patch.setattr(demo_runs.harp_adapter, "qualify", forbidden_native_dispatch)
        result = demo_runs.run_demos(path, d2_budget=2, d6_budget=2, seed=26)
        yield path, result


def _physical_artifacts(path: Path):
    expected = (
        "prompt.txt", "interpretation.yaml", "candidates.yaml", "synthesis.yaml",
        "design.yaml", "evaluation_circuit.s2p", "evaluation_circuit.yaml",
        "layout.svg", "layout.dxf", "copper.gbr", "drill.drl", "response.png",
        "run.yaml", "summary.yaml",
    )
    for name in expected:
        artifact = path / name
        assert artifact.is_file(), str(artifact)
        assert artifact.stat().st_size > 0, str(artifact)
    design = FilterPhysicalDesign.from_dict(_read(path / "design.yaml"))
    evaluation = Evaluation.from_dict(_read(path / "evaluation_circuit.yaml"))
    assert evaluation.status == "completed"
    assert evaluation.fidelity == "circuit" and evaluation.badge == "circuit_only"
    assert evaluation.design_revision == design.revision
    assert not evaluation.qualifications
    assert len(evaluation.s_matrix) == len(evaluation.frequencies_hz) > 1
    assert len(evaluation.s_matrix[0]) == len(evaluation.s_matrix[0][0]) == 2
    assert (path / "response.png").read_bytes().startswith(b"\x89PNG\r\n\x1a\n")
    assert "#" in (path / "evaluation_circuit.s2p").read_text(encoding="utf-8")
    return design, evaluation


def _lineage(path: Path, budget: int):
    run = DesignRun.from_dict(_read(path / "run.yaml"))
    assert run.best_verified_revision is None
    assert run.optimizer["spent"]["evaluations"] <= budget
    assert run.optimizer["spent"]["evaluations"] == sum(
        bool(row.get("evaluated")) for row in run.lineage)
    assert run.optimizer["spent"]["full_em"] == 0
    for row in run.lineage:
        if row.get("evaluation") is not None:
            evaluation = Evaluation.from_dict(row["evaluation"])
            assert evaluation.fidelity == "circuit"
            assert evaluation.design_revision == row["design_revision"]
    return run


def test_actual_campaign_has_complete_circuit_artifacts_and_lineage(campaign):
    path, receipt = campaign
    assert set(receipt["runs"]) == {"D2", "D3", "D4", "D5a", "D5b", "D6"}
    assert "D3" in receipt["only"]
    for name in ("D2", "D5a", "D6"):
        _physical_artifacts(path / name)
    _lineage(path / "D2", 2)
    for mode in ("ga", "ado"):
        first = _lineage(path / "D6" / mode, 2)
        repeat = _lineage(path / "D6" / f"{mode}_repeat", 2)
        assert first.optimizer["mode"] == repeat.optimizer["mode"] == mode
        assert first.optimizer["seed"] == repeat.optimizer["seed"] == 26
        assert first.optimizer["budget"] == repeat.optimizer["budget"]
        assert first.best_predicted_revision == repeat.best_predicted_revision
        assert first.best_predicted_revision is not None


def test_d2_is_a_third_order_seed_with_four_drawn_coupled_sections(campaign):
    path, _ = campaign
    directory = path / "D2"
    requirement = _read(directory / "interpretation.yaml")["requirement"]
    seed = _read(directory / "synthesis.yaml")
    assert "3rd order" in (directory / "prompt.txt").read_text(encoding="utf-8")
    assert requirement["order"] == seed["order"] == 3
    assert requirement["topology"] == seed["topology"] == "parallel_coupled_bandpass"
    assert len(seed["electrical"]["sections"]) == 4
    for variant in (directory, directory / "baseline"):
        design = _read(variant / "design.yaml")
        assert sum(name.startswith("l_coupled_") for name in design["parameters"]) == 4
    run = DesignRun.from_dict(_read(directory / "run.yaml"))
    assert run.requirement["order"] == 3


def _layout_metadata(design):
    records = [annotation[len("layout_meta:"):] for annotation in design.annotations
               if annotation.startswith("layout_meta:")]
    assert len(records) == 1
    return json.loads(records[0])


def test_d3_saves_distinct_real_hairpin_corner_variants_and_metrics(campaign):
    path, receipt = campaign
    summary = receipt["runs"]["D3"]
    assert summary["status"] == "completed_circuit" and summary["fidelity"] == "circuit"
    assert set(summary["variants"]) == {"mitred", "square"}
    variants = {}
    for style in ("mitred", "square"):
        directory = path / "D3" / style
        design, evaluation = _physical_artifacts(directory)
        assert design.topology == "hairpin_bandpass"
        assert _layout_metadata(design)["options"]["corner_style"] == style
        record = _read(directory / "summary.yaml")
        assert record["fidelity"] == "circuit"
        assert record["design_revision"] == design.revision
        metrics = demo_runs.optimize.metrics(
            demo_runs.FilterRequirement.from_dict(_read(directory / "interpretation.yaml")["requirement"]),
            evaluation, design)
        assert record["metrics"] == json.loads(json.dumps(metrics, allow_nan=False))
        variants[style] = design
    assert variants["mitred"].revision != variants["square"].revision
    assert variants["mitred"].conductors != variants["square"].conductors
    DesignRun.from_dict(_read(path / "D3" / "run.yaml"))


def test_d3_preserves_one_actual_square_preflight_without_native_execution(campaign, preflight_calls):
    path, receipt = campaign
    assert len(preflight_calls) == 1
    observed = preflight_calls[0]
    square = path / "D3" / "square"
    envelope = _read(square / "harp_preflight.yaml")
    result = _read(square / "harp_preflight_result.yaml")
    assert envelope == receipt["runs"]["D3"]["harp_preflight"]
    assert envelope["result"] == result == observed["result"]
    assert envelope["settings"] == _read(square / "harp_preflight_settings.yaml") == observed["settings"]
    assert envelope["design_revision"] == observed["design_revision"]
    assert envelope["design_revision"] == _read(square / "design.yaml")["revision"]
    assert envelope["native_solve_attempted"] is False
    assert result["status"] in ("ADMITTED", "UNQUALIFIED", "UNSUPPORTED")
    assert isinstance(result["reasons"], list)
    if not result["admitted"]:
        assert result["reasons"]
    assert not list((path / "D3").rglob("evaluation_full_wave_harp.*"))


def test_original_d4_and_unsupported_d5_do_not_emit_fabricated_evidence(campaign):
    path, _ = campaign
    for name in ("D4", "D5b"):
        directory = path / name
        summary = _read(directory / "summary.yaml")
        assert summary["status"] in ("rejected", "refused", "unsupported")
        assert summary["not_produced"]
        assert (directory / "prompt.txt").is_file()
        assert (directory / "interpretation.yaml").is_file()
        assert (directory / "candidates.yaml").is_file()
        DesignRun.from_dict(_read(directory / "run.yaml"))
        for artifact in ("design.yaml", "evaluation_circuit.s2p", "response.png"):
            assert not (directory / artifact).exists()
    _physical_artifacts(path / "D4" / "tradeoff")
    original = (path / "D4" / "prompt.txt").read_text(encoding="utf-8")
    relaxed = (path / "D4" / "tradeoff" / "prompt.txt").read_text(encoding="utf-8")
    assert original != relaxed
    assert "25 dB" in original and "6 dB" in relaxed


def test_saved_d2_comparison_checks_network_algebra_at_declared_planes(campaign):
    path, _ = campaign
    directory = path / "D2" / "baseline"
    comparison = _read(directory / "comparison.yaml")
    drawn = Evaluation.from_dict(_read(directory / "evaluation_circuit.yaml"))
    ideal = Evaluation.from_dict(_read(directory / "evaluation_analytic.yaml"))
    nodal = Evaluation.from_dict(_read(directory / "evaluation_circuit_nodal.yaml"))
    assert drawn.fidelity == nodal.fidelity == "circuit"
    assert ideal.fidelity == "analytic" and ideal.badge == "synthesized"
    assert nodal.design_revision == drawn.design_revision == comparison["design_revision"]
    assert ideal.design_revision == comparison["analytic_synthesis_ref"]
    assert comparison["deembedding_performed"] is False
    assert "analytic omits physical launches" in comparison["reference_planes"]
    error = comparison["independent_nodal_vs_drawn_circuit"]
    assert error["max_absolute_complex_s"] <= 1e-9
    assert error["relative_reference_magnitude_floor"] == 1e-6
    assert comparison["nodal_assembly_agrees_at_1e_minus_9"] is True
    assert "shares K-J components" in " ".join(comparison["limitations"])


def test_d5_loss_tradeoffs_retain_prediction_scope_and_unmet_target(campaign):
    path, _ = campaign
    summary = _read(path / "D5a" / "summary.yaml")
    tradeoffs = summary["tradeoffs"]
    assert tradeoffs["fidelity"] == "circuit"
    assert tradeoffs["scope"] == "enumerated_untuned_seeds"
    target = tradeoffs["targets"]["max_passband_il_db"]
    assert target["requested"] == 1.5
    assert target["no_candidate_meets"] is True
    assert target["best_predicted"] > target["requested"]
    assert "proof of physical infeasibility" in " ".join(tradeoffs["limitations"])
    assert summary["rf_mask_passed"] is False


@pytest.mark.parametrize("name,value", [("d2_budget", -1), ("d2_budget", 201),
                                         ("d6_budget", -1), ("d6_budget", 129)])
def test_budget_validation_precedes_any_output(output_path, name, value):
    with pytest.raises(ValueError):
        demo_runs.run_demos(output_path, only=("D2",), **{name: value})
    assert not output_path.exists()


def test_output_path_validation_and_no_overwrite(output_path):
    with pytest.raises(ValueError):
        demo_runs.run_demos(output_path.parent / "not-a-timestamp", only=("D5",))
    output_path.mkdir()
    (output_path / "sentinel.txt").write_text("retain", encoding="utf-8")
    with pytest.raises((ValueError, FileExistsError)):
        demo_runs.run_demos(output_path, only=("D5",))
    assert (output_path / "sentinel.txt").read_text(encoding="utf-8") == "retain"


def test_unknown_selection_is_rejected_before_output(output_path):
    with pytest.raises(ValueError):
        demo_runs.run_demos(output_path, only=("D9",))
    assert not output_path.exists()


@pytest.mark.parametrize("options", [
    ["--only", "D9"], ["--d2-budget", "201"], ["--d6-budget", "129"],
    ["--only", "D2,D2"], ["--seed", "-1"],
])
def test_cli_invalid_arguments_are_nonzero_parse_failures(output_path, options):
    with pytest.raises(SystemExit) as exc:
        demo_runs.main(["--out", str(output_path), *options])
    assert exc.value.code != 0
    assert not output_path.exists()


def test_downstream_exception_is_retained_as_failure(monkeypatch, output_path):
    def broken_response(*args, **kwargs):
        raise RuntimeError("deliberate receipt test: circuit unavailable")

    monkeypatch.setattr(demo_runs.circuit, "response", broken_response)
    receipt = demo_runs.run_demos(output_path, only=("D2",), d2_budget=2)
    summary = receipt["runs"]["D2"]
    assert summary["status"] in ("failed", "rejected")
    assert "deliberate receipt test" in str(summary)
    assert _read(output_path / "D2" / "summary.yaml") == summary
    run = DesignRun.from_dict(_read(output_path / "D2" / "run.yaml"))
    assert run.optimizer["state"] == "FAILED"
    assert run.best_predicted_revision is run.best_verified_revision is None
    assert receipt["execution_complete"] is False
    assert _read(output_path / "D2" / "candidates.yaml")["status"] == "failed"
    assert not (output_path / "D2" / "evaluation_circuit.s2p").exists()


def test_d2_rejects_lost_parser_order_instead_of_running_an_unpinned_seed(monkeypatch, output_path):
    real_interpret = demo_runs.intent.interpret

    def lose_order(prompt, overrides=None):
        result = real_interpret(prompt, overrides)
        if result["requirement"] is not None:
            result = {**result, "requirement": replace(result["requirement"], order=None)}
        return result

    monkeypatch.setattr(demo_runs.intent, "interpret", lose_order)
    receipt = demo_runs.run_demos(output_path, only=("D2",), d2_budget=2)
    summary = receipt["runs"]["D2"]
    assert summary["status"] in ("failed", "rejected")
    assert "order" in str(summary).lower()
    assert not (output_path / "D2" / "evaluation_circuit.s2p").exists()
