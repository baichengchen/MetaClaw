"""One external SimIR file to an owned, saved/reopened HFSS project; no solve.

Reuse the existing construction stager, standard-library bootstrap, positive
license gate, bounded process owner and native batch worker. No Desktop is
created in this controller or imported on module load.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import secrets
import shutil
import sys

from . import batch_worker
from .model_preparation_cli import _exact_runtime, _run_owned_command


def stage(source_path, run_root, *, repository_root, source_identity=None):
    """Freeze an ordinary external SimIR and its declared relative CAD assets."""
    from metaclaw_hfss.preparation.construction_package import seal
    source, root, repository = Path(source_path), Path(run_root), Path(repository_root)
    if not all(path.is_absolute() for path in (source, root, repository)):
        raise ValueError("Source, run root and repository must be absolute paths")
    return seal(source, root, source_identity=source_identity or str(source.resolve(strict=True)),
                repository_root=repository, runtime_version="2024.2", preparation_only=True)


def run_staged(run_root, *, timeout_seconds=3600, powershell="powershell.exe", license_script=None):
    """Dispatch the existing worker and accept its exact per-case native receipt."""
    if type(timeout_seconds) is not int or not 1 <= timeout_seconds <= 86400:
        raise ValueError("Preparation timeout must be an integer in 1..86400 seconds")
    root = batch_worker.no_reparse(Path(run_root)).resolve(strict=True)
    config = batch_worker.validate_inputs(root)
    if len(config["jobs"]) != 1 or config["runtime_version"] != "2024.2":
        raise ValueError("Generic project CLI requires one v242 construction job")
    package = batch_worker.read_data(root / "package.yaml")
    if package.get("preparation_only") is not True or config["manifest"].get("preparation_only") is not True:
        raise ValueError("Worker was not staged with the preparation-only native fence")
    for name in ("license.yaml", "native-report.yaml", "supervisor-report.yaml", "prepare-only-trace.yaml"):
        if (root / name).exists():
            raise FileExistsError("Preparation attempt already exists; use a fresh run root")
    _exact_runtime()
    script = (Path(license_script) if license_script is not None else
              Path(__file__).resolve().parents[4] / "skills/hfss-desktop-pyaedt/scripts/license_gate_v242.ps1")
    shell = shutil.which(powershell)
    if not script.is_file() or shell is None:
        raise FileNotFoundError("The authoritative v242 license script or PowerShell is unavailable")
    # Existing snapshot bindings feed the existing license and bootstrap APIs.
    binding = package["manifest_sha256"]
    worker = config["entrypoint_sha256"]
    command = [shell, "-NoProfile", "-NonInteractive", "-ExecutionPolicy", "Bypass", "-File", str(script),
               "-OutputPath", str(root / "license.yaml"), "-RunId", root.name,
               "-InputSha256", binding, "-RunnerSha256", worker]
    if _run_owned_command(command, root, role="license-gate", timeout=180) != 0:
        raise RuntimeError("Fresh positive v242 license checkout failed")
    batch_worker.validate_license(config)
    supervisor = config["paths"][config["manifest"]["supervisor_entrypoint"]]
    command = [sys.executable, "-I", str(supervisor), str(root),
               "--manifest-sha256", binding, "--nonce", secrets.token_hex(32)]
    if _run_owned_command(command, root, role="preparation-dispatch", timeout=timeout_seconds) != 0:
        raise RuntimeError("Owned native construction failed; inspect retained per-case and process reports")
    native = batch_worker.read_data(root / "native-report.yaml")
    supervisor_report = batch_worker.read_data(root / "supervisor-report.yaml")
    trace = batch_worker.read_data(root / "prepare-only-trace.yaml")
    jobs = native.get("jobs", [])
    if (native.get("status") != "completed" or native.get("phase") != "finished" or native.get("release") is not True
            or supervisor_report.get("reason") is not None or supervisor_report.get("returncode") != 0
            or len(jobs) != 1 or jobs[0].get("status") != "built_saved_reopened"
            or trace.get("schema") != "metaclaw.hfss.prepare-only-trace/1" or trace.get("accepted") is not True
            or trace.get("analyze_calls") != 0 or trace.get("blocked_analysis_attempts") != []):
        raise RuntimeError("Native save/reopen/release and zero-analysis evidence did not all pass")
    case = batch_worker.read_data(batch_worker.contained(root, jobs[0]["report_path"]))
    output = batch_worker.contained(root, jobs[0]["output"])
    if (case.get("source_identity") != config["jobs"][0]["source_identity"]
            or case.get("saved_project_closed") is not True or case.get("fresh_native_open_returned_project") is not True
            or case.get("status") != "built_saved_reopened" or not output.is_file() or output.stat().st_size <= 0):
        raise RuntimeError("Per-project native construction/save/fresh-reopen proof is incomplete")
    return {"schema": "metaclaw.hfss.project-preparation-command/1", "accepted": True,
            "status": "prepared_saved_reopened", "project_path": str(output),
            "case_receipt_path": str(root / jobs[0]["report_path"]),
            "native_report_path": str(root / "native-report.yaml"), "analyze_calls": 0,
            "native_reopened": True, "owned_desktop_released": True,
            "solve_requested": False, "solved": False, "scientifically_qualified": False}


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", required=True, type=Path, help="Absolute external SimIR JSON/YAML path")
    parser.add_argument("--run-root", required=True, type=Path, help="New short absolute local run directory")
    parser.add_argument("--repository", type=Path, default=Path(__file__).resolve().parents[4])
    parser.add_argument("--source-identity")
    parser.add_argument("--timeout-seconds", type=int, default=3600)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--stage-only", action="store_true", help="Validate and stage without licensing or launching")
    mode.add_argument("--allow-launch", action="store_true", help="Prepare in a new owned Desktop; never Analyze")
    args = parser.parse_args(argv)
    package = stage(args.input, args.run_root, repository_root=args.repository, source_identity=args.source_identity)
    result = ({"status": "staged", "run_root": package["worker_root"], "job_count": package["job_count"],
               "native_launched": False, "analyze_calls": 0} if args.stage_only else
              run_staged(args.run_root, timeout_seconds=args.timeout_seconds))
    print(json.dumps(result, ensure_ascii=False, allow_nan=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
