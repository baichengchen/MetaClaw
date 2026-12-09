"""Source-bound finite stock admission/staging; no native execution."""
from copy import deepcopy
import json
from pathlib import Path
import shutil

import pytest
from types import SimpleNamespace

from simulation.adapters.hfss_construction import model_preparation_cli as cli
from simulation.adapters.hfss_construction import model_preparation as common
from simulation.adapters.hfss_construction import model_preparation_reference as ref
from simulation.adapters.hfss_construction import model_preparation_finite_reference as finite_ref
from simulation.adapters.hfss_construction.model_preparation_em import expected_nonphysical_object_names
from simulation.adapters.hfss_construction.batch_worker import atomic_yaml
from simulation.test_hfss_model_preparation_contract import finite, compile_spec
from simulation.test_hfss_model_preparation_transaction import model_transaction


@pytest.fixture
def stock(tmp_path):
    run = tmp_path / "source-run"
    payload = run / "runtime/assets"
    payload.mkdir(parents=True)
    spec = finite()
    spec["model_id"] = "FINITE_BASELINE"
    for guard in spec["guard_instances"]:
        guard["asset_path"] = str(tmp_path / "declared" / Path(guard["asset_path"]).name)
    canonical = compile_spec(spec)
    rows, files = [], {}
    inventory = {name: "solid" if name == "PreparationAir" else "sheet"
                 for name in expected_nonphysical_object_names(canonical)}
    for index, asset in enumerate(canonical["geometry_assets"]):
        if asset["path"] not in files:
            path = payload / f"{len(files) + 1:04d}.stl"
            path.write_bytes(("inert immutable guard payload " + Path(asset["path"]).name).encode())
            files[asset["path"]] = path
        name = "guard_" + asset["asset_id"]
        inventory[name] = "solid"
        rows.append({"asset_id": asset["asset_id"], "asset_path": asset["path"],
            "imported_asset_path": str(files[asset["path"]]), "object_names": [name],
            "material_role": asset["material_role"], "transform_matrix4x4": deepcopy(asset["transform_matrix4x4"]),
            "applied_transform_count": 1, "native_transform_trace": [], "source_geometry": {"fixture": True}})
    folder = tmp_path / "stock"
    folder.mkdir()
    project = folder / "model.aedt"
    project.write_bytes(b"inert saved native stock fixture; never opened")
    receipt = {"schema": "metaclaw.hfss_model_preparation_receipt/1", "case_id": canonical["model_id"],
        "project_path": str(run / "outputs/001/model.aedt"), "retained_project_path": str(project),
        "retained_native_project_path": str(project), "accepted": True, "native_saved": True,
        "native_reopened": True, "native_closed_before_reopen": True, "reopened_project_closed": True,
        "retained_native_saved": True, "retained_native_reopen_verified": True, "retained_project_closed": True,
        "qualified": False, "solved": False, "converged": False, "scientifically_validated": False, "analyze_calls": 0,
        "construction_em": {"fixture": "independent native validation still required"},
        "construction_geometry": {"asset_mapping": {"assets": rows}},
        "retained_geometry": {"accepted": True, "connected_components_verified": True, "full_geometry_verified": True,
            "connected_component_verification_pending": False, "native_inventory": inventory,
            "unmapped_native_objects": sorted(expected_nonphysical_object_names(canonical)), "qualified": False, "analyze_calls": 0},
        "retained_em": {"native_registry_verified": True, "saved_boundary_source_values_verified": True,
            "setup_mesh_semantics_verified": True, "saved_report_expression_source_semantics_require_additional_readback": False,
            "qualified": False, "analyze_calls": 0},
        "native_call_trace": {"analyze_calls": 0, "blocked_analysis_attempts": [],
            "boundary": "PyAEDT1.0.1.AedtObjWrapper.__Invoke__"}}
    report = {"schema": "metaclaw.hfss_model_preparation_run/1", "status": "starting", "accepted": False,
        "cleanup": None, "qualified": False, "analyze_calls": 0,
        "session": {"version": "2024.2", "executable": "C:/Program Files/AnsysEM/v242/Win64/ansysedt.exe"},
        "cases": [{"case_id": canonical["model_id"], "accepted": True,
                   "project_path": receipt["project_path"], "retained_project_path": str(project)}]}
    result = {"project": project, "canonical": canonical, "receipt": receipt, "report": report,
              "run": run, "guard_paths": files}
    write_stock(result)
    return result


def write_stock(stock):
    folder = stock["project"].parent
    (folder / "CANONICAL.json").write_text(json.dumps(stock["canonical"]), encoding="utf-8")
    atomic_yaml(folder / "receipt.yaml", stock["receipt"])
    atomic_yaml(stock["run"] / "prep-report.yaml", stock["report"])


def target(stock, tmp_path, model="FINITE_STB00"):
    spec = deepcopy(stock["canonical"]["original_spec"])
    spec["model_id"] = model
    folder = tmp_path / model
    folder.mkdir(exist_ok=True)
    for guard in spec["guard_instances"]:
        source = stock["guard_paths"][guard["asset_path"]]
        path = folder / Path(guard["asset_path"]).name
        if not path.exists(): path.write_bytes(source.read_bytes())
        guard["asset_path"] = str(path)
    return compile_spec(spec)


def test_closed_case_can_be_frozen_without_inventing_completed_owner_release(stock, tmp_path):
    inspected = ref.inspect_reference_project(stock["project"])
    assert inspected["facts"]["source_case_closed_verified"] is True
    assert inspected["facts"]["source_owner_release_verified"] is False
    assert inspected["facts"]["closed_via_normal_owned_desktop_exit"] is False
    assert len(inspected["guard_source_paths"]) == 4
    runtime = tmp_path / "new/runtime"
    runtime.mkdir(parents=True)
    descriptor = ref.stage_reference_project(stock["project"], runtime)
    assert descriptor["reference_kind"] == "finite_guard_stock"
    assert len(descriptor["guard_sources"]) == 4
    bundle = ref.load_reference_bundle(runtime, descriptor)
    assert len(bundle["guard_source_paths"]) == 4
    assert all(Path(p).is_relative_to(runtime.resolve()) for p in bundle["guard_source_paths"].values())
    candidate = target(stock, tmp_path)
    ref.validate_reference_target(candidate, bundle["canonical"], guard_source_paths=bundle["guard_source_paths"])
    mutable = runtime.parent / "outputs/001/construction.aedt"
    ref.copy_reference_for_native(bundle, mutable, owned_run_root=runtime.parent)
    mutable.write_bytes(b"new mutable target")
    assert stock["project"].read_bytes().startswith(b"inert saved")


@pytest.mark.parametrize("fault", ["closed", "geometry", "connectivity", "extra", "em", "mapping", "placement", "trace",
                                  "run_case", "owner_failed", "owner_false_complete", "analysis", "qualified"])
def test_false_or_unrelated_stock_evidence_refuses(stock, fault):
    c, r, run = deepcopy((stock["canonical"], stock["receipt"], stock["report"]))
    if fault == "closed": r["retained_project_closed"] = False
    elif fault == "geometry": r["retained_geometry"]["full_geometry_verified"] = False
    elif fault == "connectivity": r["retained_geometry"]["connected_components_verified"] = False
    elif fault == "extra": r["retained_geometry"]["unmapped_native_objects"].append("orphan")
    elif fault == "em": r["retained_em"]["setup_mesh_semantics_verified"] = False
    elif fault == "mapping": r["construction_geometry"]["asset_mapping"]["assets"].pop()
    elif fault == "placement": r["construction_geometry"]["asset_mapping"]["assets"][0]["applied_transform_count"] = 2
    elif fault == "trace": r["native_call_trace"]["blocked_analysis_attempts"] = ["Analyze"]
    elif fault == "run_case": run["cases"][0]["retained_project_path"] += ".other"
    elif fault == "owner_failed": run["status"] = "partial_failed"
    elif fault == "owner_false_complete": run["status"] = "complete"
    elif fault == "analysis": run["analyze_calls"] = 1
    elif fault == "qualified": r["qualified"] = True
    with pytest.raises(ValueError):
        finite_ref.validate_finite_reference_records(c, r, run, source_project=stock["project"])


@pytest.mark.parametrize("fault", ["family", "matrix", "role", "study", "materials", "bytes"])
def test_target_geometry_pose_role_contract_and_actual_bytes_must_match(stock, tmp_path, fault):
    candidate = target(stock, tmp_path, "FINITE_DMP01" if fault == "family" else "FINITE_STB00")
    if fault == "matrix": candidate["geometry_assets"][0]["transform_matrix4x4"][0][3] += 1
    elif fault == "role": candidate["geometry_assets"][0]["model"] = False
    elif fault == "study": candidate["study"]["maximum_passes"] += 1
    elif fault == "materials": candidate["materials"]["conductive_pla"]["conductivity_s_m"] += 1
    elif fault == "bytes": Path(candidate["geometry_assets"][0]["path"]).write_bytes(b"different facets")
    with pytest.raises(ValueError):
        ref.validate_reference_target(candidate, stock["canonical"], guard_source_paths=stock["guard_paths"])


def test_retained_runtime_payloads_restore_guard_sources_without_original_c_tree(stock, tmp_path):
    archive = tmp_path / "retained"
    shutil.copytree(stock["run"], archive)
    for path in stock["guard_paths"].values(): path.rename(path.with_suffix(".inactive"))
    inspected = ref.inspect_reference_project(stock["project"], run_report_path=archive / "prep-report.yaml")
    assert all(path.is_relative_to(archive.resolve()) for path in inspected["guard_source_paths"].values())


def test_guard_payload_map_cannot_escape_or_omit_a_source(stock, tmp_path):
    runtime = tmp_path / "runtime"
    runtime.mkdir()
    descriptor = ref.stage_reference_project(stock["project"], runtime)
    descriptor["guard_sources"][next(iter(descriptor["guard_sources"]))] = "../outside.stl"
    with pytest.raises(ValueError, match="guard payload map"):
        ref.load_reference_bundle(runtime, descriptor)


def test_sealed_cli_finite_reference_stage_and_common_validation_preserve_originals(stock, tmp_path):
    candidate = target(stock, tmp_path)
    output = tmp_path / "compiled"
    path = output / "canonical" / (candidate["model_id"] + ".json")
    path.parent.mkdir(parents=True)
    path.write_bytes(cli._json_bytes(candidate))
    index = output / cli.INDEX_NAME
    index.write_text("{}\n")
    compilation = {"canonical": [candidate], "output": str(output), "index_path": str(index)}
    modules = tmp_path / "modules"
    modules.mkdir()
    for name in cli.MODULE_NAMES: (modules / name).write_text('"""Inert sealed fixture."""\n')
    before = stock["project"].read_bytes()
    staged = cli.stage_snapshot(compilation, tmp_path / "run", module_directory=modules,
        helper_source='"""Inert adapter fixture."""\n', selected=[candidate["model_id"]],
        reference_project=stock["project"], native_readback_mode="retained_only",
        component_probe_strategy="native_duplicate_translate")
    root = Path(staged["run_root"])
    config = common.validate_snapshot_config(root)
    assert config["reference_project"]["reference_kind"] == "finite_guard_stock"
    assert len(config["reference_project"]["guard_sources"]) == 4
    assert stock["project"].read_bytes() == before


@pytest.mark.parametrize("pending", [False, True])
def test_common_reference_flow_keeps_preflight_before_geometry_and_binds_checkpoint_path(
        stock, tmp_path, model_transaction, monkeypatch, pending):
    from simulation.adapters.hfss_construction import model_preparation_em as em
    from simulation.adapters.hfss_construction import model_preparation_finite_reference_geometry as geom_ref
    state = model_transaction
    if pending:
        spec = deepcopy(stock["canonical"]["original_spec"])
        spec["model_id"] = "FINITE_DMP00"
        stock["canonical"] = compile_spec(spec)
        stock["receipt"]["case_id"] = "FINITE_DMP00"
        stock["report"]["cases"][0]["case_id"] = "FINITE_DMP00"
        write_stock(stock)
        spec = finite(tpu=True)
        spec["model_id"] = "FINITE_DMP01"
        for item, old in zip(spec["guard_instances"], stock["canonical"]["original_spec"]["guard_instances"]):
            item["asset_path"] = old["asset_path"]
        candidate = compile_spec(spec)
    else:
        candidate = target(stock, tmp_path)
    state.canonical.update(candidate)
    runtime = state.root / "runtime"
    runtime.mkdir()
    descriptor = ref.stage_reference_project(stock["project"], runtime)
    bundle = ref.load_reference_bundle(runtime, descriptor)
    origin = ref.copy_reference_for_native(bundle, state.root / "initial.aedt", owned_run_root=state.root)
    inventory = stock["receipt"]["retained_geometry"]["native_inventory"]
    state.app.oproject.path = state.root
    state.app.modeler.object_names = list(inventory)
    groups = {"Solids": "solid", "Sheets": "sheet", "Lines": "line", "Unclassified": "unclassified"}
    state.app.modeler.oeditor = SimpleNamespace(GetObjectsInGroup=lambda group: [n for n, kind in inventory.items() if kind == groups[group]])
    mapping = {"assets": [{"asset_id": "guard", "object_names": ["whole1", "whole2"]}]}
    order, start = [], {"schema": "verified-finite-preflight-fixture", "original": True}
    def begin(app, value, reference):
        assert app is state.app and value is state.canonical and reference is bundle
        order.append("begin")
        return start
    def inherited(app, value, reference, **options):
        assert order == ["begin"] and options["preflight"] is start
        order.append("geometry")
        working = state.root / "initial.aedt"
        if pending:
            assert options["geometry_checkpoint_path"] == state.root / "geometry-only-checkpoint.aedt"
            working = options["geometry_checkpoint_path"]
            assert app.save_project(str(working))
        return {"asset_mapping": deepcopy(mapping), "accepted": True,
                "finite_reference_geometry": {"post_geometry_project_path": str(working)}}
    original_em = em.prepare_em
    def rebound(app, value, names, **options):
        assert order == ["begin", "geometry"]
        order.append("em")
        context = options["reference"]["finite_preparation"]
        assert context["original"] is True and "post_geometry_project_path" not in start
        expected = state.root / ("geometry-only-checkpoint.aedt" if pending else "initial.aedt")
        assert Path(context["post_geometry_project_path"]) == expected
        assert options["reuse_existing"] is True
        return original_em(app, value, names, **options)
    monkeypatch.setattr(em, "begin_finite_reference", begin)
    monkeypatch.setattr(geom_ref, "prepare_finite_reference_geometry", inherited)
    monkeypatch.setattr(em, "prepare_em", rebound)
    assets = {a["path"]: str(stock["guard_paths"][old["path"]])
              for a, old in zip(candidate["geometry_assets"][:8], stock["canonical"]["geometry_assets"][:8])}
    report = common.prepare_one(state.app, state.canonical, state.root / "model.aedt", desktop=state.desktop,
        hfss_factory=state.factory, backend=object(), asset_paths=assets,
        reference=bundle, reference_origin=origin, delivery_path=state.root / "retained/model.aedt")
    assert report["accepted"] and report["retained_native_reopen_verified"]
    assert order == ["begin", "geometry", "em"]
    assert not any(e[0] == "prepare_geometry" for e in state.events)
