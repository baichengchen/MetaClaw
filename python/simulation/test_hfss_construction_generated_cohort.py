"""Generated retention/staging contracts; inert files, no native API imports."""
from copy import deepcopy
import json
from pathlib import Path

import pytest

from simulation.adapters.hfss_construction import generated_cohort as g


def write(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(g.data_protocol.dumps(value) if path.suffix == ".yaml" else json.dumps(value), encoding="utf-8")


def fixture(tmp_path, *, current=False):
    suffix = ".yaml" if current else ".json"
    root = tmp_path / "cohort" / "01-specifications"
    cases = []
    for index in range(3):
        relative = f"antenna-radiation/printed_patch/{index}/simir_input{suffix}"
        write(root / relative, {"fixture": index})
        cases.append({"case_id": str(index) * 64, "family": "printed_patch", "category": "antenna-radiation",
                      "family_split_group": "antenna-radiation/printed_patch",
                      "input": {"path": relative, "sha256": g.sha(root / relative), "size": (root / relative).stat().st_size}})
    if current:
        for row in cases: row["identity_encoding"] = g.data_protocol.ENCODING
    provenance = {}
    for key in (["static_preflight", "material_catalog", "generator_source"] + (["mesh_policy_source", "protocol_source"] if current else [])):
        relative = key + suffix
        value = {"passed": True}
        if current:
            value.update(encoding=g.data_protocol.ENCODING)
            if key == "static_preflight": value["schema"] = "metaclaw.generated-em-static-preflight/2"
            if key == "material_catalog": value.update(schema="metaclaw.generated-em-material-catalog/2", payload={})
        write(root / relative, value)
        provenance[key] = {"path": relative, "sha256": g.sha(root / relative)}
    spec = {"schema": "metaclaw.generated-em-dataset/2" if current else "metaclaw.generated-em-dataset/1", "case_count": 3, "cases": cases, **provenance}
    if current: spec["encoding"] = g.data_protocol.ENCODING
    write(root / ("generation-manifest"+suffix), spec)
    run = tmp_path / "run"
    source = run / f"runtime/inputs/001/simir_input{suffix}"
    source.parent.mkdir(parents=True)
    source.write_bytes((root / cases[0]["input"]["path"]).read_bytes())
    job = {"source_identity": cases[0]["case_id"], "input": f"inputs/001/simir_input{suffix}", "sha256": g.sha(source), "output": "outputs/001/model.aedt"}
    write(run / ("runtime/jobs"+suffix), [job])
    write(run / ("runtime/input-manifest"+suffix), {**({"schema":"metaclaw.hfss_bound_input_manifest/3.0","encoding":g.data_protocol.ENCODING} if current else {"schema": "metaclaw.hfss_bound_input_manifest/2.0"}), "files": {"jobs"+suffix: g.sha(run / ("runtime/jobs"+suffix)), job["input"]: job["sha256"]}})
    write(run / job["output"], {"inert_native_fixture": True})
    write(run / "outputs/001/model.aedtresults/companion.json", {"inert_companion": True})
    item = {**job, "input_sha256": job["sha256"], "output_sha256": g.sha(run / job["output"]), "status": "built_saved_reopened",
            "saved_project_closed": True, "fresh_native_open_returned_project": True}
    if current: item.update(schema='metaclaw.construction-native-item/3', encoding=g.data_protocol.ENCODING)
    report = "outputs/001/job-report"+suffix
    write(run / report, item)
    binding = {"report_path": report, "report_sha256": g.sha(run / report)}
    manifest_sha = g.sha(run / ("runtime/input-manifest"+suffix))
    write(run / ("native-report"+suffix), {**({"schema":"metaclaw.construction-pyaedt-save-reopen/3.0","encoding":g.data_protocol.ENCODING} if current else {}), "phase": "finished", "release": True, "input_sha256": manifest_sha, "jobs": [{**item, **binding}]})
    review = {"source_identity": job["source_identity"], "family": "printed_patch", "native_status": "built_saved_reopened",
              "input_sha256": job["sha256"], "output_sha256": item["output_sha256"], "job_report_binding": binding,
              "source_native_audit": {"passed": True, "issues": [], "coverage_limits": []},
              "rf_audit": {"passed": True, "issues": [], "coverage_gaps": []}}
    if current:
        for key, schema in [("source_native_audit", "metaclaw.source-native-construction-audit/2"),("rf_audit","metaclaw.source-saved-rf-audit/2")]:
            review[key].update(schema=schema,encoding="metaclaw.aedt-workflow-yaml/2")
    audit = tmp_path / ("audit"+suffix)
    write(audit, {**({"schema":"metaclaw.generated-native-independent-audit/2","encoding":g.data_protocol.ENCODING} if current else {}), "manifest_sha256": manifest_sha, "native_report_sha256": g.sha(run / ("native-report"+suffix)), "rows": [review]})
    bundle = g.completed_reviews(run, audit, expected_manifest_sha256=manifest_sha, expected_audit_sha256=g.sha(audit))
    return root, g.sha(root / ("generation-manifest"+suffix)), bundle


def test_stages_only_disjoint_remaining_sources(tmp_path):
    root, digest, bundle = fixture(tmp_path, current=True)
    plan = g.plan_continuation(root, digest, bundle)
    assert (plan["pending_count"], plan["held_count"], plan["completed_representative_count"]) == (2, 0, 1)
    result = g.stage_continuation(plan, [tmp_path / "next1", tmp_path / "next2"])
    assert result["job_count"] == 2 and result["native_launched"] is False
    staged = []
    for row in result["batches"]:
        jobs = g.read_data(Path(row["run_root"]) / "runtime/jobs.yaml")
        staged += [job["source_identity"] for job in jobs]
        assert g.sha(Path(row["run_root"]) / "runtime" / jobs[0]["input"]) == jobs[0]["sha256"]
    assert len(set(staged)) == 2 and "0" * 64 not in staged
    with pytest.raises(ValueError, match="new absolute"):
        g.stage_continuation(plan, [tmp_path / "next1"])


@pytest.mark.parametrize("mutation", ["approval", "row", "representative", "count"])
def test_forged_plan_cannot_dispatch(tmp_path, mutation):
    root, digest, bundle = fixture(tmp_path, current=True)
    plan = g.plan_continuation(root, digest, bundle)
    if mutation == "approval": plan["pending"][0]["family_approval"]["classification"] = "invented"
    elif mutation == "row": plan["pending"][0]["family"] = "ceramic_post"
    elif mutation == "representative": plan["pending"].append(deepcopy(plan["pending"][0]))
    else: plan["pending_count"] = 999
    with pytest.raises(ValueError, match="differs"):
        g.stage_continuation(plan, [tmp_path / "next"])
    assert not (tmp_path / "next").exists()


def test_changed_input_refused_before_staging(tmp_path):
    root, digest, bundle = fixture(tmp_path, current=True)
    plan = g.plan_continuation(root, digest, bundle)
    (root / plan["pending"][0]["input"]["path"]).write_text("changed", encoding="utf-8")
    with pytest.raises((ValueError, RuntimeError)):
        g.stage_continuation(plan, [tmp_path / "next"])


def test_exact_floquet_gap_requires_explicit_exception(tmp_path):
    _, _, bundle = fixture(tmp_path)
    row = deepcopy(next(iter(bundle["rows"].values()))["review"])
    row["family"] = "ceramic_post"
    row["rf_audit"] = {"passed": False, "issues": [], "coverage_gaps": [name + ": source renormalize=false is passed to PyAEDT, but no saved boolean or per-mode RenormImp proves persistence; independent native verification remains required." for name in ("Floquet_top", "Floquet_bottom")]}
    assert not g.family_approval(row)["approved"]
    allowed = g.family_approval(row, allow_pending_floquet_flag=True)
    assert allowed["classification"] == "constructed_with_pending_rf_flag" and not allowed["training_admitted"]
    row["rf_audit"]["coverage_gaps"].append("Any other gap")
    assert not g.family_approval(row, allow_pending_floquet_flag=True)["approved"]
    row["rf_audit"]["coverage_gaps"].pop()
    row["source_native_audit"]["issues"] = ["Geometry defect"]
    assert not g.family_approval(row, allow_pending_floquet_flag=True)["approved"]


def test_retains_companions_with_separate_index_and_idempotent_hashes(tmp_path):
    root, digest, bundle = fixture(tmp_path)
    original = {path: g.sha(path) for path in root.rglob("*") if path.is_file()}
    destination = root.parent / "02-native-aedt"
    current = g.retain_native(root, digest, bundle, destination)
    assert current["case_count"] == 1 and not current["original_corpus_indexes_modified"]
    case = current["cases"][0]
    assert any(row["path"].endswith("model.aedtresults/companion.json") for row in case["files"])
    assert g.sha(destination / case["native_primary"]) == case["output_sha256"]
    assert g.retain_native(root, digest, bundle, destination) == current
    assert all(g.sha(path) == value for path, value in original.items())
    with pytest.raises(ValueError, match="adjacent"):
        g.retain_native(root, digest, bundle, tmp_path / "wrong")


def test_retention_rejects_companion_link_before_traversal(tmp_path, monkeypatch):
    root, digest, bundle = fixture(tmp_path)
    real = g.no_reparse
    def guarded(path):
        if Path(path).name == "model.aedtresults": raise ValueError("Reparse path is not allowed")
        return real(path)
    monkeypatch.setattr(g, "no_reparse", guarded)
    with pytest.raises(ValueError, match="Reparse"):
        g.retain_native(root, digest, bundle, root.parent / "02-native-aedt")
    assert not (root.parent / "02-native-aedt/native-index.yaml").exists()


@pytest.mark.parametrize("mutation", ["schema", "cohort", "duplicate", "malformed"])
def test_existing_native_index_validation(tmp_path, mutation):
    root, digest, bundle = fixture(tmp_path)
    destination = root.parent / "02-native-aedt"
    current = g.retain_native(root, digest, bundle, destination)
    if mutation == "schema": current["schema"] = "wrong"
    elif mutation == "cohort": current["spec_manifest_sha256"] = "0" * 64
    elif mutation == "duplicate":
        current["cases"].append(deepcopy(current["cases"][0])); current["case_count"] = 2
    else: current["cases"][0].pop("files")
    write(destination / "native-index.yaml", current)
    with pytest.raises(ValueError, match="Existing generated native index"):
        g.retain_native(root, digest, bundle, destination)


@pytest.mark.parametrize("mutation", ["released", "output", "input"])
def test_completed_review_bindings_fail_closed(tmp_path, mutation):
    _, _, bundle = fixture(tmp_path)
    run, audit = bundle["root"], bundle["audit_path"]
    if mutation == "released":
        report = g.read_data(run / "native-report.json"); report["release"] = False
        write(run / "native-report.json", report)
    elif mutation == "output":
        (run / "outputs/001/model.aedt").write_text("changed", encoding="utf-8")
    else:
        (run / "runtime/inputs/001/simir_input.json").write_text("changed", encoding="utf-8")
    with pytest.raises(ValueError):
        g.completed_reviews(run, audit, expected_manifest_sha256=bundle["manifest_sha256"], expected_audit_sha256=g.sha(audit))


@pytest.mark.parametrize("mutation", ["output", "audit", "runtime", "review", "family"])
def test_retention_rebinds_review_and_expected_source_hashes(tmp_path, mutation):
    root, digest, bundle = fixture(tmp_path)
    run = bundle["root"]
    if mutation == "output": (run / "outputs/001/model.aedt").write_text("changed", encoding="utf-8")
    elif mutation == "audit": bundle["audit_path"].write_text("{}", encoding="utf-8")
    elif mutation == "runtime": (run / "runtime/jobs.json").write_text("[]", encoding="utf-8")
    elif mutation == "review": next(iter(bundle["rows"].values()))["review"]["rf_audit"]["passed"] = False
    else: next(iter(bundle["rows"].values()))["review"]["family"] = "ceramic_post"
    with pytest.raises(ValueError):
        g.retain_native(root, digest, bundle, root.parent / "02-native-aedt")
    assert not (root.parent / "02-native-aedt/native-index.yaml").exists()


def test_copy_uses_expected_hash_not_current_source(tmp_path):
    source = tmp_path / "source.aedt"
    source.write_text("bound bytes", encoding="utf-8")
    expected = g.sha(source)
    source.write_text("changed bytes", encoding="utf-8")
    with pytest.raises(ValueError, match="expected hash"):
        g._copy_verified(source, tmp_path / "retained.aedt", expected_sha256=expected)
    assert not (tmp_path / "retained.aedt").exists()


@pytest.mark.parametrize("mutation", ["companion", "verification", "extra_file", "report_binding"])
def test_idempotent_retention_revalidates_all_evidence(tmp_path, mutation):
    root, digest, bundle = fixture(tmp_path)
    destination = root.parent / "02-native-aedt"
    current = g.retain_native(root, digest, bundle, destination)
    case = current["cases"][0]
    if mutation == "verification":
        case["verification"]["classification"] = "constructed_with_pending_rf_flag"
        write(destination / "native-index.yaml", current)
    elif mutation == "report_binding":
        next(row for row in case["files"] if row["path"].endswith("job-report.json"))["sha256"] = "0" * 64
        write(destination / "native-index.yaml", current)
    elif mutation == "extra_file":
        (destination / case["native_primary"]).with_name("unexpected.bin").write_bytes(b"unexpected")
    else:
        (destination / next(row["path"] for row in case["files"] if row["path"].endswith("companion.json"))).write_bytes(b"changed")
    with pytest.raises((ValueError, FileExistsError)):
        g.retain_native(root, digest, bundle, destination)


def test_tree_walk_preserves_caller_path_spelling(tmp_path, monkeypatch):
    root = tmp_path / "mapped-drive"
    root.mkdir()
    (root / "model.aedt").write_bytes(b"native fixture")
    original = Path.resolve
    def mapped(path, *args, **kwargs):
        if path == root: return tmp_path / "unc-spelling"
        return original(path, *args, **kwargs)
    monkeypatch.setattr(Path, "resolve", mapped)
    files = list(g._tree_files(root))
    assert files == [root / "model.aedt"]
    assert files[0].relative_to(root).as_posix() == "model.aedt"
