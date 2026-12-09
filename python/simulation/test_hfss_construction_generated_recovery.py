"""Forced-prefix gates use inert fixtures and fake exited process observations."""
import hashlib
import json
import math
from pathlib import Path

import pytest

from simulation.adapters.hfss_construction import generated_cohort as g, generated_recovery as r
from test_hfss_construction_generated_cohort import fixture, write


def setup(tmp_path, monkeypatch):
    root, digest, bundle = fixture(tmp_path)
    run, audit = bundle["root"], bundle["audit_path"]
    item_path = run / "outputs/001/job-report.json"
    item = g.read_data(item_path)
    output_sha = item["output_sha256"]
    source = g.read_data(run / "runtime/inputs/001/simir_input.json")
    canonical = hashlib.sha256(json.dumps(source, sort_keys=True, separators=(",", ":"), ensure_ascii=False).encode()).hexdigest()
    item.update(saved_sha256=output_sha, sha256_before_fresh_open=output_sha, reopened={"designs": [{"name": "Model"}]},
        reopened_saved_setup_verification={"verified": True, "sha256": output_sha},
        build={"schema": "metaclaw.construction-build-only/1.0", "output_sha256": output_sha, "save_returned_true": True, "source_simir_canonical_sha256": canonical,
               "saved_setup_verification": {"sha256": output_sha, "verified": True}})
    write(item_path, item)
    report = g.read_data(run / "native-report.json")
    report.update(release=None, status="supervisor_stopped")
    report["jobs"][0]["report_sha256"] = g.sha(item_path)
    write(run / "native-report.json", report)
    native = {"pid": 121, "created": 1.25, "exe": str(tmp_path / "ansysedt.exe")}
    client = {"pid": 122, "created": 2.5, "exe": str(tmp_path / "python.exe")}
    owner = {"pid": 123, "created": 3.75, "exe": str(tmp_path / "python.exe")}
    write(run / "supervisor-report.json", {"status": "finished", "reason": "client_exited_without_terminal_report",
        "returncode": 3221225477, "client_pid": client["pid"], "client_creation_time": client["created"],
        "native_identities": [native], "cleanup": [{**native, "action": "terminated_owned_run_process"},
                                                    {**client, "action": "already_exited"}]})
    a = g.read_data(audit)
    a.update(schema="metaclaw.generated-native-independent-audit/1", run_root=str(run),
             native_report_sha256=g.sha(run / "native-report.json"))
    a["rows"][0]["job_report_binding"]["report_sha256"] = g.sha(item_path)
    write(audit, a)
    coordinator = tmp_path / "coordinator"
    row = {"run_root": str(run), "manifest_sha256": bundle["manifest_sha256"]}
    write(coordinator / "parallel-plan.json", {"workers": [row]})
    plan_sha = g.sha(coordinator / "parallel-plan.json")
    write(coordinator / "parallel-state.json", {"plan_sha256": r.canonical_hash(g.read_data(coordinator / "parallel-plan.json")),
          "workers": [{**row, "status": "batch_failed", "process": owner}]})
    monkeypatch.setattr(r, "_process_absent", lambda identity: {**identity, "exact_original_exited": True, "pid_reused": False})
    closure = r.make_owned_closure(run, audit, manifest_sha256=bundle["manifest_sha256"],
        native_report_sha256=g.sha(run / "native-report.json"), supervisor_report_sha256=g.sha(run / "supervisor-report.json"),
        audit_sha256=g.sha(audit), coordinator_root=coordinator, coordinator_plan_sha256=plan_sha)
    path = tmp_path / "closure.json"; write(path, closure)
    return root, digest, run, path


def test_forced_prefix_explicit_and_clean_gate_still_rejects(tmp_path, monkeypatch):
    root, digest, run, path = setup(tmp_path, monkeypatch)
    closure = g.read_data(path)
    before = g.sha(run / "native-report.json")
    with pytest.raises(ValueError, match="finalized and released"):
        g.completed_reviews(run, closure["audit_path"], expected_manifest_sha256=closure["manifest_sha256"],
                            expected_audit_sha256=closure["audit_sha256"])
    result = r.retain_failed_prefix(root, digest, path, root.parent / "02-native-aedt", expected_closure_sha256=g.sha(path))
    assert result["case_count"] == 1
    row = result["cases"][0]
    assert row["failed_prefix_lifecycle"]["original_native_release"] is None
    assert row["failed_prefix_lifecycle"]["graceful_desktop_release_claimed"] is False
    assert row["training_admitted"] is False and g.sha(run / "native-report.json") == before
    assert g.sha(root.parent / "02-native-aedt" / row["evidence_root"] / "failed-prefix-owner-plan.json") == closure["owner"]["plan_sha256"]
    assert r.retain_failed_prefix(root, digest, path, root.parent / "02-native-aedt", expected_closure_sha256=g.sha(path)) == result


@pytest.mark.parametrize("mutation", ["primary", "companion", "audit", "runtime", "lock", "roster", "owner", "alive"])
def test_changed_snapshots_or_live_owner_block_prefix(tmp_path, monkeypatch, mutation):
    root, digest, run, path = setup(tmp_path, monkeypatch)
    if mutation == "primary": (run / "outputs/001/model.aedt").write_text("changed")
    elif mutation == "companion": (run / "outputs/001/model.aedtresults/companion.json").write_text("changed")
    elif mutation == "audit": Path(g.read_data(path)["audit_path"]).write_text("changed")
    elif mutation == "runtime": (run / "runtime/inputs/001/simir_input.json").write_text("changed")
    elif mutation == "lock": (run / "outputs/001/model.aedt.lock").write_text("locked")
    elif mutation == "roster": (run / "outputs/001/new-companion").write_text("new")
    elif mutation == "owner":
        p = tmp_path / "coordinator/parallel-state.json"; state = g.read_data(p)
        state["workers"][0]["process"]["created"] += 1; write(p, state)
    else:
        def alive(identity): raise ValueError("An exact owned failed-worker process is still alive")
        monkeypatch.setattr(r, "_process_absent", alive)
    with pytest.raises(ValueError):
        r.retain_failed_prefix(root, digest, path, root.parent / "02-native-aedt", expected_closure_sha256=g.sha(path))
    assert not (root.parent / "02-native-aedt/native-index.json").exists()


def test_no_prefix_publication_if_file_changes_during_copy(tmp_path, monkeypatch):
    root, digest, run, path = setup(tmp_path, monkeypatch)
    original = g._copy_verified
    mutated = False
    def copy_then_change(source, destination, **kwargs):
        nonlocal mutated
        result = original(source, destination, **kwargs)
        if Path(source).name == "job-report.json" and not mutated:
            mutated = True
            (run / "outputs/001/model.aedtresults/companion.json").write_text("changed")
        return result
    monkeypatch.setattr(g, "_copy_verified", copy_then_change)
    with pytest.raises(ValueError):
        r.retain_failed_prefix(root, digest, path, root.parent / "02-native-aedt", expected_closure_sha256=g.sha(path))
    assert not (root.parent / "02-native-aedt/native-index.json").exists()


@pytest.mark.parametrize("field", ["saved_sha256", "sha256_before_fresh_open", "canonical", "reopened"])
def test_save_reopen_source_snapshots_are_required(tmp_path, monkeypatch, field):
    _, _, run, path = setup(tmp_path, monkeypatch)
    c = g.read_data(path); item_path = run / "outputs/001/job-report.json"; item = g.read_data(item_path)
    if field == "canonical": item["build"]["source_simir_canonical_sha256"] = "0" * 64
    elif field == "reopened": item["reopened"]["designs"] = []
    else: item[field] = "0" * 64
    write(item_path, item)
    native = g.read_data(run / "native-report.json"); native["jobs"][0]["report_sha256"] = g.sha(item_path)
    write(run / "native-report.json", native)
    audit_path = Path(c["audit_path"]); audit = g.read_data(audit_path)
    audit["native_report_sha256"] = g.sha(run / "native-report.json")
    audit["rows"][0]["job_report_binding"]["report_sha256"] = g.sha(item_path); write(audit_path, audit)
    with pytest.raises(ValueError, match="snapshots"):
        r.make_owned_closure(run, audit_path, manifest_sha256=c["manifest_sha256"],
            native_report_sha256=g.sha(run / "native-report.json"), supervisor_report_sha256=c["supervisor_report_sha256"],
            audit_sha256=g.sha(audit_path), coordinator_root=c["owner"]["coordinator_root"], coordinator_plan_sha256=c["owner"]["plan_sha256"])


def test_existing_retained_closure_cannot_be_silently_reclassified(tmp_path, monkeypatch):
    root, digest, run, path = setup(tmp_path, monkeypatch)
    target = root.parent / "02-native-aedt"
    result = r.retain_failed_prefix(root, digest, path, target, expected_closure_sha256=g.sha(path))
    result["cases"][0]["failed_prefix_lifecycle"]["original_native_release"] = True
    write(target / "native-index.yaml", result)
    with pytest.raises(ValueError, match="lifecycle"):
        r.retain_failed_prefix(root, digest, path, target, expected_closure_sha256=g.sha(path))


def test_raw_and_canonical_plan_bindings_are_distinct(tmp_path, monkeypatch):
    _, _, run, closure_path = setup(tmp_path, monkeypatch)
    closure = g.read_data(closure_path)
    plan_path = tmp_path / "coordinator/parallel-plan.json"
    assert closure["owner"]["plan_sha256"] != closure["owner"]["plan_canonical_sha256"]
    # Semantically identical but changed file formatting must invalidate raw binding.
    plan_path.write_text(json.dumps(g.read_data(plan_path), indent=4))
    with pytest.raises(ValueError, match="source evidence changed"):
        r.failed_prefix_reviews(closure_path, expected_closure_sha256=g.sha(closure_path))


@pytest.mark.parametrize("created", [True, False, float("nan"), float("inf"), float("-inf"), -1])
def test_exact_process_creation_time_must_be_finite(tmp_path, created):
    with pytest.raises(ValueError, match="Exact PID"):
        r._identity({"pid": 123, "created": created, "exe": str(tmp_path / "python.exe")})


@pytest.mark.parametrize("timestamp", [True, False, float("nan"), float("inf"), float("-inf"), -1])
def test_initial_snapshot_time_must_be_finite(tmp_path, monkeypatch, timestamp):
    _, _, _, path = setup(tmp_path, monkeypatch)
    value = g.read_data(path); value["initial_snapshot_unix_time"] = timestamp; write(path, value)
    with pytest.raises(ValueError, match="Nonfinite" if isinstance(timestamp, float) and not math.isfinite(timestamp) else "First closure"):
        r.failed_prefix_reviews(path, expected_closure_sha256=g.sha(path))
