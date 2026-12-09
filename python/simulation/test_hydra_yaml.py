"""Primary Hydra data-format fixtures; no CAD or native backend imports/runs."""
from copy import deepcopy
from pathlib import Path
import pytest
from metaclaw_core import yaml_io
from filterlib import demo_hydra_r3d as bundle
from filterlib.artifact_io import ENCODING, artifact_identity
from filterlib.hydra_r3d import generate_hydra_r3d_design, validate_hydra_r3d_construction
from filterlib.hydra_r3d_v2 import generate_hydra_r3d_v2_design, validate_hydra_r3d_v2_construction
from filterlib.hydra_r3d_legacy import OriginalDesignView, original_parallel_payload, canonical_sha256 as original_identity
from filterlib.hydra_r3d_cad import export_hydra_r3d_step

@pytest.fixture(scope="module")
def designs():
    return generate_hydra_r3d_design(), generate_hydra_r3d_v2_design()

def test_both_physical_families_have_fresh_explicit_format(designs):
    first, second = designs
    for design, schema, validator in ((first,"metaclaw.hydra-r3d-design/1.1",validate_hydra_r3d_construction), (second,"metaclaw.hydra-r3d-design/2.1",validate_hydra_r3d_v2_construction)):
        document=design.to_dict()
        assert document["schema"] == schema
        assert document["encoding"] == ENCODING
        assert yaml_io.loads(yaml_io.dumps(document)) == document
        assert design.geometry_sha256 == artifact_identity(design.geometry_payload)
        assert validator(design)["passed"]
    assert second.circuit_payload["schema"] == "metaclaw.three-path-design/2.0"

def test_original_projection_reconstructs_graph_chain_and_cannot_export(designs,tmp_path):
    original=original_parallel_payload(designs[1].circuit_payload)
    graph=deepcopy(original["graph"]); graph_id=graph.pop("graph_sha256")
    assert graph["schema"] == "metaclaw.three-path-topology/1.0"
    assert "encoding" not in graph
    assert graph_id == original_identity(graph)
    assert original["integrity"]["graph_sha256"] == graph_id
    design_id=original.pop("design_sha256")
    assert design_id == original_identity(original)
    view=OriginalDesignView(designs[0])
    assert view.geometry_payload["air_void_primitives"] == designs[0].geometry_payload["air_void_primitives"]
    assert view.geometry_sha256 != designs[0].geometry_sha256
    with pytest.raises(ValueError,match="fresh Hydra"):
        export_hydra_r3d_step(view,tmp_path/"never")
    assert not (tmp_path/"never").exists()

def test_fresh_bundle_yaml_and_no_fallback(designs,tmp_path,monkeypatch):
    monkeypatch.setattr(bundle,"generate_hydra_r3d_design",lambda: designs[0])
    monkeypatch.setattr(bundle,"cadquery_capability",lambda: {"available":False,"reason":"fixture excludes CAD"})
    monkeypatch.setattr(bundle,"export_hydra_r3d_step",lambda *a,**k: pytest.fail("CAD forbidden"))
    result=bundle.run_demo(tmp_path)
    root=Path(result["bundle_dir"])
    manifest=yaml_io.loads((root/"manifest.yaml").read_bytes())
    assert manifest["encoding"] == ENCODING
    assert manifest["fullwave"] == "not_requested"
    assert not list(root.rglob("*.json"))
    assert bundle.verify_bundle(root,design_model=designs[0]) == manifest
    assert not bundle.run_demo(tmp_path)["created"]
    (root/"manifest.yaml").write_text("key: [",encoding="utf-8")
    (root/"manifest.json").write_text("{}",encoding="utf-8")
    with pytest.raises(bundle.BundleVerificationError,match="YAML"):
        bundle.verify_bundle(root)


def test_coupon_bundle_tuning_and_report_are_current_nonpromoting(designs,tmp_path):
    from filterlib.hydra_r3d_v2_coupons import generate_hydra_r3d_v2_coupon_campaign, write_hydra_r3d_v2_coupon_bundle
    from filterlib.hydra_r3d_v2_tuning import build_hydra_tuning_variable_catalog, create_hydra_tuning_state, validate_hydra_tuning_state
    from filterlib.hydra_r3d_v2_report import report_semantics
    design=designs[1]
    campaign=generate_hydra_r3d_v2_coupon_campaign(design)
    manifest=write_hydra_r3d_v2_coupon_bundle(campaign,tmp_path/"coupons")
    assert manifest["encoding"] == ENCODING
    assert manifest["case_count"] == 20
    assert not list((tmp_path/"coupons").rglob("*.json"))
    assert yaml_io.loads(Path(manifest["manifest_path"]).read_bytes())["launch_performed"] is False
    catalog=build_hydra_tuning_variable_catalog(design)
    state=create_hydra_tuning_state(catalog=catalog)
    validate_hydra_tuning_state(state,catalog=catalog)
    broken=deepcopy(state);broken.pop("encoding")
    with pytest.raises(ValueError,match="encoding"):
        validate_hydra_tuning_state(broken,catalog=catalog)
    semantics,evidence=report_semantics(design)
    assert not semantics.fullwave_validated
    assert evidence["encoding"] == ENCODING


def test_original_views_match_retained_physical_values_and_bindings(designs):
    retained=Path(__file__).resolve().parents[2]/"research/filter_platform/artifacts"
    for design,relative in zip(designs,("hydra-r3d-1955274dbd40c838/design.json","hydra-r3d-v2-static/design.json")):
        old=yaml_io.loads((retained/relative).read_bytes())
        view=OriginalDesignView(design)
        assert view.geometry_payload == old["geometry"]
        assert view.geometry_sha256 == old["geometry_sha256"]
        assert view.circuit_design_sha256 == old["circuit_design_sha256"]
        assert view.integrity_sha256 == old["design_integrity_sha256"]


def test_hfss_source_snapshot_and_generated_binding_are_paired(designs,tmp_path,monkeypatch):
    import ast, hashlib, importlib.util, subprocess
    from filterlib import hydra_r3d_hfss as source
    from adapters.hfss_adapter import render_hfss_pyaedt_script
    from metaclaw_hfss.runtime import native_protocol
    monkeypatch.setattr(subprocess,"Popen",lambda *a,**k: pytest.fail("process launch forbidden"))
    monkeypatch.setattr(source,"generate_hydra_r3d_v2_design",lambda: designs[1])
    receipt=source.prepare_hydra_r3d_v2_hfss_case_source(tmp_path/"source")
    assert receipt["manifest"]["encoding"] == ENCODING
    assert not list((tmp_path/"source").rglob("*.json"))
    spec=importlib.util.spec_from_file_location("hydra_fixture_bootstrap",tmp_path/"source/bootstrap.py")
    module=importlib.util.module_from_spec(spec);spec.loader.exec_module(module)
    layout=module._fresh_run_layout((tmp_path/"run").resolve())
    snapshot=module.create_bound_runtime_snapshot(layout)
    assert snapshot["encoding"] == native_protocol.ENCODING
    assert snapshot["manifest"]["schema"] == "metaclaw.hfss_bound_input_manifest/3.0"
    assert snapshot["manifest_sha256"] == native_protocol.canonical_sha256(snapshot["manifest"])
    from filterlib.hydra_r3d_bound_evidence import _verify_snapshot
    assert _verify_snapshot(layout["root"])["manifest"] == snapshot["manifest"]
    runner=ast.parse(render_hfss_pyaedt_script())
    function=next(node for node in runner.body if isinstance(node,ast.FunctionDef) and node.name=="validate_hydra_v2_design_binding")
    ns={"Path":Path,"native_data":native_protocol,"hashlib":hashlib,"is_reparse_point":lambda p:False,"sha256_file":lambda p:hashlib.sha256(Path(p).read_bytes()).hexdigest()}
    exec(compile(ast.Module(body=[function],type_ignores=[]),"<actual-generated-hydra-binding>","exec"),ns)
    design_path=layout["runtime"]/"hfss/hydra-v2-design.yaml"
    simir=yaml_io.loads((layout["runtime"]/"hfss/simir_input.yaml").read_bytes())
    assert ns["validate_hydra_v2_design_binding"](simir,design_path)["accepted"]
    broken=yaml_io.loads(design_path.read_bytes());broken["schema"]="metaclaw.hydra-r3d-design/2.0"
    design_path.write_text(yaml_io.dumps(broken),encoding="utf-8")
    with pytest.raises(RuntimeError,match="generation"):
        ns["validate_hydra_v2_design_binding"](simir,design_path)


def test_original_native_inspection_never_transfers_claims_or_authority(tmp_path):
    import hashlib,json
    from filterlib.hydra_r3d_bound_evidence import inspect_hydra_original_run, inspect_hydra_bound_run
    runtime=tmp_path/"bound-runtime"; (runtime/"hfss").mkdir(parents=True)
    (tmp_path/"evidence").mkdir()
    runner=b"# inert original fixture; never executable\n"
    (runtime/"hfss/runner.py").write_bytes(runner)
    manifest={"schema":"metaclaw.hfss_bound_input_manifest/2.0","entrypoint":"hfss/runner.py","python_import_root":"hfss","files":{"hfss/runner.py":hashlib.sha256(runner).hexdigest()}}
    (runtime/"bound-input-manifest.json").write_text(json.dumps(manifest),encoding="utf-8")
    bootstrap={"schema":"metaclaw.hfss_bound_runtime_bootstrap/1.0","manifest":manifest,"manifest_sha256":original_identity(manifest)}
    (tmp_path/"evidence/bound-runtime-bootstrap.json").write_text(json.dumps(bootstrap),encoding="utf-8")
    old={"schema":"metaclaw.hfss_generated_runner_report/2.0","success":True}
    (tmp_path/"evidence/hfss-run-report.json").write_text(json.dumps(old),encoding="utf-8")
    inspection=inspect_hydra_original_run(tmp_path)
    assert inspection["bound_file_integrity_verified"]
    assert inspection["original_reports"]["hfss-run-report.json"]["record"] == old
    assert not inspection["launch_permitted"] and not inspection["native_solve_verified"] and not inspection["fullwave_validated"]
    with pytest.raises(ValueError,match="integrity-only"):
        inspect_hydra_bound_run(tmp_path)
    (runtime/"hfss/runner.py").write_bytes(runner+b"# changed\n")
    with pytest.raises(ValueError,match="changed"):
        inspect_hydra_original_run(tmp_path)
