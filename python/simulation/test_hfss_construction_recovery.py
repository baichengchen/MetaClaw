"""Recovery inventory/staging tests with inert authored helper fixtures."""
from metaclaw_hfss.runtime import native_protocol as protocol
from pathlib import Path
import pytest
from simulation.adapters.hfss_construction import recovery


def write(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(protocol.dumps(value) + "\n", encoding="utf-8")


def failed(tmp_path, attempted=2):
    root = tmp_path / "failed"; runtime = root / "runtime"; runtime.mkdir(parents=True)
    jobs = []
    for index in range(1, 5):
        relative = f"inputs/{index:03}/simir_input.yaml"
        write(runtime/relative, {"nodes": [], "case": index})
        jobs.append({"source_identity": f"source{index}", "input": relative,
                     "sha256": recovery.sha(runtime/relative), "output": f"outputs/{index:03}/model.aedt"})
    write(runtime/"jobs.yaml", jobs)
    (runtime/"run.py").write_text("# inert test source\n")
    (runtime/"helper.py").write_text("def require_windows_result_path_budget(path, design):\n    return {'accepted': True, 'project_path': str(path)}\n")
    files = {p.relative_to(runtime).as_posix(): recovery.sha(p) for p in runtime.rglob('*') if p.is_file()}
    write(runtime/"input-manifest.yaml", {"schema":"metaclaw.hfss_bound_input_manifest/3.0", "encoding":protocol.ENCODING, "entrypoint": "run.py", "helper": "helper.py", "files": files})
    manifest_sha = recovery.sha(runtime/"input-manifest.yaml")
    rows = [{"source_identity": j["source_identity"], "status": "built_saved_reopened"} for j in jobs[:attempted]]
    write(root/"native-report.yaml", {"status": "supervisor_stopped", "phase": "finished", "input_sha256": manifest_sha,
                                      "jobs": rows, "interrupted_phase": "geometry:test"})
    write(root/"supervisor-report.yaml", {"status": "finished", "reason": "phase_timeout_120_seconds", "limits": {"phase_timeout_seconds": 120}})
    return root


def plan(root):
    return recovery.plan_failed_worker(root, manifest_sha256=recovery.sha(root/"runtime/input-manifest.yaml"),
                                       native_report_sha256=recovery.sha(root/"native-report.yaml"),
                                       supervisor_report_sha256=recovery.sha(root/"supervisor-report.yaml"))


def test_only_unattempted_jobs_survive_and_frozen_roots_unchanged(tmp_path):
    root = failed(tmp_path); before = {p: recovery.sha(p) for p in root.rglob('*') if p.is_file()}
    result = plan(root)
    assert [job['source_identity'] for job in result['jobs']] == ['source3', 'source4']
    assert result['attempted_job_count'] == 2 and result['job_count'] == 2
    assert result['deadline_policy_changed'] is False
    assert all(recovery.sha(p) == digest for p, digest in before.items())


def test_output_directory_and_sequential_prefix_are_conservatively_attempted(tmp_path):
    root = failed(tmp_path, attempted=0); (root/'outputs/003').mkdir(parents=True)
    result = plan(root)
    assert [j['source_identity'] for j in result['jobs']] == ['source4']
    assert result['excluded_attempts'][0]['reasons'] == ['conservative_sequential_prefix_receipt_missing']


def test_active_worker_cannot_generate_recovery(tmp_path):
    root = failed(tmp_path)
    native = recovery.read_data(root/'native-report.yaml'); native['phase'] = 'geometry'
    write(root/'native-report.yaml', native)
    with pytest.raises(ValueError, match='terminal'):
        plan(root)


def test_partial_completion_journal_requires_diagnosis(tmp_path):
    root = failed(tmp_path); (root/'completion.yaml').write_bytes(b'{"incomplete":')
    with pytest.raises(ValueError, match='partial'):
        plan(root)


def test_create_only_staging_copies_only_pending_inputs_and_exact_helper(tmp_path):
    root = failed(tmp_path); original = plan(root); target = tmp_path/'recovery'
    staged = recovery.stage_workpack(original, target)
    assert staged['job_count'] == 2 and staged['native_launch_performed'] is False
    assert not (target/'runtime/inputs/001').exists()
    assert recovery.sha(target/'runtime/helper.py') == recovery.sha(root/'runtime/helper.py')
    assert recovery.read_data(target/'runtime/jobs.yaml') == original['jobs']
    with pytest.raises(ValueError, match='new absolute'):
        recovery.stage_workpack(original, target)


def test_changed_source_is_rejected_during_streaming_copy(tmp_path):
    root = failed(tmp_path); original = plan(root)
    (root/'runtime/inputs/003/simir_input.yaml').write_text('{"nodes": [], "case": 9}\n')
    with pytest.raises((ValueError, RuntimeError), match='eligibility changed before copying'):
        recovery.stage_workpack(original, tmp_path/'changed')
