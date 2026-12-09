"""Reference CLI/common integration using inert files and fake native handles."""
from copy import deepcopy
import json
from pathlib import Path
from types import SimpleNamespace

import pytest
import yaml

from simulation.adapters.hfss_construction import model_preparation as worker
from simulation.adapters.hfss_construction import model_preparation_cli as cli
from simulation.adapters.hfss_construction import model_preparation_contract as contract
from simulation.adapters.hfss_construction import model_preparation_em as em
from simulation.adapters.hfss_construction import model_preparation_reference as reference
from simulation.test_hfss_model_preparation_cli import compilation, modules, scratch
from simulation.test_hfss_model_preparation_contract import periodic
from simulation.test_hfss_model_preparation_reference import stock
from simulation.test_hfss_model_preparation_transaction import model_transaction


def source_bytes(project):
    return {path.name: path.read_bytes() for path in project.parent.iterdir() if path.is_file()}


def stage(compilation, scratch, modules, stock, **options):
    project, *_ = stock
    args = {"selected": [compilation["canonical"][0]["model_id"]], "reference_project": project,
            "reference_run_report": project.parent / "run.yaml", "module_directory": modules,
            "helper_source": '"""Inert adapter fixture; no native import."""\n'}
    args.update(options)
    return cli.stage_snapshot(compilation, scratch / "run", **args)


def config_at(scratch):
    return cli.data_protocol.object_bytes((scratch / "run/runtime" / cli.CONFIG_NAME).read_bytes())


def write_config(scratch, value):
    (scratch / "run/runtime" / cli.CONFIG_NAME).write_bytes(cli.data_protocol.document_bytes(value))


def overlimit_case(compilation):
    spec = periodic()
    spec["asset_path"] = compilation["canonical"][0]["geometry_assets"][0]["path"]
    spec["geometry"].update(lx_mm=10., ly_mm=10., rectangular_vectors_mm=[[10., 0, 0], [0, 10., 0]],
                            bounds_mm=[[-5., -5., -.5], [5., 5., .5]])
    roster = contract.expected_mode_roster(10., 10.)
    assert len(roster) > 100
    spec.update(modes_per_port=roster, retained_mode_count_per_port=len(roster))
    return contract.compile_model_spec(spec, source_path=str(Path(compilation["output"]) / "overlimit-source.json"))


def test_reference_stock_and_evidence_are_sealed_and_validated_without_native(compilation, scratch, modules, stock):
    project, canonical, receipt, _ = stock
    original = source_bytes(project)
    target_before = deepcopy(compilation["canonical"])
    result = stage(compilation, scratch, modules, stock)
    config = config_at(scratch)
    runtime = scratch / "run/runtime"
    descriptor = config["reference_project"]
    assert descriptor["schema"] == reference.SCHEMA
    assert descriptor["source_native_project_path"] == str(project)
    assert descriptor["source_modified"] is descriptor["source_reports_modified"] is False
    assert descriptor["facts"]["basis_phase_qualification"] == {"qualified": False, "pending": True}
    manifest = cli.data_protocol.object_bytes((runtime / "input-manifest.yaml").read_bytes())
    assert set(reference.FILES.values()) <= set(manifest["files"])
    assert "hfss_construction/model_preparation_reference.py" in manifest["files"]
    assert (runtime / reference.FILES["project"]).read_bytes() == original[project.name]
    assert json.loads((runtime / reference.FILES["canonical"]).read_text()) == canonical
    assert yaml.safe_load((runtime / reference.FILES["receipt"]).read_text()) == receipt
    observed = worker.validate_snapshot_config(scratch / "run")
    assert observed == config
    assert observed["solve_requested"] is False and observed["analyze_calls_required"] == 0
    assert not any(observed["authorizations"].values())
    bundle = reference.load_reference_bundle(runtime, descriptor)
    assert bundle["canonical"] == canonical and bundle["preparation_receipt"] == receipt
    for case in config["cases"]:
        assert (runtime / case["canonical_path"]).read_bytes() == (Path(compilation["output"]) / case["canonical_path"]).read_bytes()
    assert compilation["canonical"] == target_before and source_bytes(project) == original
    assert result["native_launched"] is False and result["analyze_calls"] == 0
    assert list((scratch / "run").rglob("*.aedt")) == [runtime / reference.FILES["project"]]


@pytest.mark.parametrize("fault", ["finite", "mixed", "overlimit", "cache", "diagnostic", "reverify", "interrupted",
                                   "saved", "notes", "import_profile", "report_only"])
def test_reference_staging_exclusions_refuse_before_writing_run(compilation, scratch, modules, stock, fault):
    options = {}
    if fault == "finite": options["selected"] = [compilation["canonical"][1]["model_id"]]
    elif fault == "mixed": options["selected"] = None
    elif fault == "overlimit": compilation["canonical"][0] = overlimit_case(compilation)
    elif fault == "cache": options["native_asset_cache"] = True
    elif fault == "diagnostic":
        options.update(native_asset_cache=True, native_diagnostic={"kind": "native_source_cache_probe", "asset_id": "unreachable"})
    elif fault == "reverify": options["reverify_from_attempt"] = scratch / "parent"
    elif fault == "interrupted": options.update(recover_interrupted_from_attempt=scratch / "parent", recovery_owner_failure=scratch / "failure.json")
    elif fault == "saved": options.update(recover_saved_from_attempt=scratch / "parent", recovery_owner_failure=scratch / "failure.json")
    elif fault == "notes": options["augment_blocked_drafts_from_attempt"] = scratch / "parent"
    elif fault == "import_profile": options.update(native_model_extent=100, native_extent_qualification=scratch / "qualification.json")
    elif fault == "report_only": options["reference_project"] = None
    before = source_bytes(stock[0])
    with pytest.raises(ValueError, match="Reference reuse|reference run report"):
        stage(compilation, scratch, modules, stock, **options)
    assert not (scratch / "run").exists() and source_bytes(stock[0]) == before


@pytest.mark.parametrize("fault", ["finite", "overlimit", "cache", "diagnostic", "continuation", "import_profile"])
def test_common_validation_rechecks_reference_route_exclusions(compilation, scratch, modules, stock, fault):
    stage(compilation, scratch, modules, stock)
    config = config_at(scratch)
    if fault in ("finite", "overlimit"):
        canonical = compilation["canonical"][1] if fault == "finite" else overlimit_case(compilation)
        # Deliberately inconsistent private input; the production bootstrap also
        # rejects modified sealed members. Exercise the common semantic gate.
        (scratch / "run/runtime" / config["cases"][0]["canonical_path"]).write_text(json.dumps(canonical))
    elif fault == "cache": config["native_asset_cache"] = {}
    elif fault == "diagnostic": config["native_diagnostic"] = {"kind": "native_source_cache_probe"}
    elif fault == "continuation": config["cases"][0]["reverify_source_path"] = "unused.aedt"
    elif fault == "import_profile": config["native_import_profile"] = {}
    write_config(scratch, config)
    with pytest.raises(RuntimeError, match="Reference reuse|Reference reuse target"):
        worker.validate_snapshot_config(scratch / "run")


def test_reference_proof_mutation_is_not_hidden_by_a_valid_target_canonical(compilation, scratch, modules, stock):
    stage(compilation, scratch, modules, stock)
    path = scratch / "run/runtime" / reference.FILES["receipt"]
    data = yaml.safe_load(path.read_text())
    data["retained_em"]["saved_boundary_source_values_verified"] = False
    path.write_text(yaml.safe_dump(data))
    with pytest.raises(ValueError, match="readback is incomplete"):
        worker.validate_snapshot_config(scratch / "run")


def test_public_stage_command_forwards_reference_paths_into_actual_staging(compilation, scratch, modules, stock, monkeypatch, capsys):
    project, *_ = stock
    calls = []
    original = cli.stage_snapshot
    monkeypatch.setattr(cli, "compile_inputs", lambda *args, **kwargs: compilation)
    def staged(value, root, **options):
        calls.append(deepcopy(options))
        return original(value, root, module_directory=modules, helper_source='"""Inert."""\n', **options)
    monkeypatch.setattr(cli, "stage_snapshot", staged)
    assert cli.main(["stage", "--campaign", str(scratch / "CAMPAIGN.json"), "--output", compilation["output"],
        "--run-root", str(scratch / "run"), "--case", compilation["canonical"][0]["model_id"],
        "--reference-project", str(project), "--reference-run-report", str(project.parent / "run.yaml")]) == 0
    assert calls[0]["reference_project"] == project and calls[0]["reference_run_report"] == project.parent / "run.yaml"
    assert json.loads(capsys.readouterr().out)["native_launched"] is False
    assert worker.validate_snapshot_config(scratch / "run")["reference_project"]["paths"] == reference.FILES


def prepared_reference(model_transaction, stock):
    state = model_transaction
    project, _, receipt, _ = stock
    inventory = {"PreparationAir": "solid"}
    receipt["retained_geometry"]["native_inventory"] = deepcopy(inventory)
    (project.parent / "receipt.yaml").write_text(yaml.safe_dump(receipt))
    runtime = state.root / "runtime"
    runtime.mkdir()
    descriptor = reference.stage_reference_project(project, runtime, run_report_path=project.parent / "run.yaml")
    bundle = reference.load_reference_bundle(runtime, descriptor)
    origin = reference.copy_reference_for_native(bundle, state.root / "initial.aedt", owned_run_root=state.root)
    state.app.oproject.path = state.root
    state.app.modeler.object_names = list(inventory)
    groups = {"Solids": "solid", "Sheets": "sheet", "Lines": "line", "Unclassified": "unclassified"}
    state.app.modeler.oeditor = SimpleNamespace(GetObjectsInGroup=lambda group: [name for name, kind in inventory.items() if kind == groups[group]])
    state.canonical["model_kind"] = contract.PERIODIC_KIND
    state.selected["phase_pending"] = True
    return state, bundle, origin, inventory


def execute_reference(state, bundle, origin, **kwargs):
    options = dict(desktop=state.desktop, hfss_factory=state.factory, backend=object(), asset_paths={"original": "staged"},
                   delivery_path=state.root / "retained/model.aedt", reference=bundle, reference_origin=origin)
    options.update(kwargs)
    return worker.prepare_one(state.app, state.canonical, state.root / "model.aedt", **options)


def test_prepare_one_admits_only_new_reference_copy_and_passes_exact_em_reuse_options(model_transaction, stock, monkeypatch):
    state, bundle, origin, inventory = prepared_reference(model_transaction, stock)
    original_files = source_bytes(stock[0])
    before = deepcopy(bundle)
    canonical = deepcopy(state.canonical)
    calls = []
    original = em.prepare_em
    def prepare(app, value, names, **options):
        calls.append((app, value, names, options))
        assert options["reuse_existing"] is True
        assert set(options["reference"]) == {"canonical", "preparation_receipt"}
        assert options["reference"]["canonical"] is bundle["canonical"]
        assert options["reference"]["preparation_receipt"] is bundle["preparation_receipt"]
        return original(app, value, names, **options)
    monkeypatch.setattr(em, "prepare_em", prepare)
    report = execute_reference(state, bundle, origin)
    assert report["accepted"] and report["retained_native_reopen_verified"]
    assert report["reference_origin"]["native_opened"] is True
    assert report["creation_origin"] == {"kind": "configured_reference_copy_and_geometry_material_swap",
        "reference_case_id": bundle["canonical"]["model_id"], "source_modified": False, "source_reports_modified": False}
    assert len(calls) == 1 and calls[0][:3] == (state.app, state.canonical, ["whole1", "whole2"])
    assert set(calls[0][3]) == {"backend", "reuse_existing", "reference"}
    assert state.canonical == canonical and bundle == before and source_bytes(stock[0]) == original_files
    assert report["analyze_calls"] == 0 and report["solved"] is report["qualified"] is False
    assert report["full_contract_verified"] is False and report["readiness"]["setup_ready"] is False
    assert any(item["feature"] == "fixed_global_xy_floquet_phasor_binding" for item in report["unsupported_features"])
    assert state.desktop.GetProjectList() == []


@pytest.mark.parametrize("fault", ["unverified_copy", "source_changed", "reports_changed", "wrong_path", "missing_origin",
                                   "inventory_extra", "inventory_missing", "inventory_type", "finite", "overlimit", "native_importer"])
def test_prepare_one_reference_admission_refuses_before_geometry_or_em(model_transaction, stock, fault):
    state, bundle, origin, inventory = prepared_reference(model_transaction, stock)
    extra = {}
    if fault == "unverified_copy": origin["create_only_exact_copy_verified"] = False
    elif fault == "source_changed": origin["source_modified"] = True
    elif fault == "reports_changed": origin["source_reports_modified"] = True
    elif fault == "wrong_path": origin["working_copy_path"] = str(state.root / "wrong.aedt")
    elif fault == "missing_origin": origin = None
    elif fault == "inventory_extra": inventory["UnexpectedPhysicalSolid"] = "solid"
    elif fault == "inventory_missing": inventory.clear()
    elif fault == "inventory_type": inventory["PreparationAir"] = "sheet"
    elif fault == "finite": state.canonical["model_kind"] = contract.FINITE_KIND
    elif fault == "overlimit": state.selected["geometry_only"] = True
    elif fault == "native_importer": extra["native_importer"] = lambda *args: pytest.fail("must not import")
    before = source_bytes(stock[0])
    with pytest.raises(RuntimeError):
        execute_reference(state, bundle, origin, **extra)
    assert not any(row[0] in {"prepare_geometry", "prepare_em", "save", "open"} for row in state.events)
    assert not (state.root / "model.aedt").exists() and source_bytes(stock[0]) == before


def test_nonempty_reference_cannot_silently_enter_default_blank_route(model_transaction, stock):
    state, bundle, origin, _ = prepared_reference(model_transaction, stock)
    with pytest.raises(RuntimeError, match="empty native design"):
        execute_reference(state, bundle, origin, reference=None, reference_origin=None)
    assert not any(row[0] in {"prepare_geometry", "prepare_em", "save"} for row in state.events)
