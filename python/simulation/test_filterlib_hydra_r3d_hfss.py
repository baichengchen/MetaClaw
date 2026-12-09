from __future__ import annotations

import json
import hashlib
import os
import shutil
import subprocess
import sys
import tempfile
import unittest
from copy import deepcopy
from datetime import datetime, timedelta, timezone
from contextlib import contextmanager
from pathlib import Path
from types import SimpleNamespace
from unittest import mock


SIMULATION_ROOT = Path(__file__).resolve().parent
REPO_ROOT = SIMULATION_ROOT.parent.parent
if str(SIMULATION_ROOT) not in sys.path:
    sys.path.insert(0, str(SIMULATION_ROOT))

from metaclaw_hfss.runtime import native_protocol as native_data
from adapters.hfss_adapter import render_hfss_pyaedt_script  # noqa: E402
from filterlib.hydra_r3d_hfss import (  # noqa: E402
    EXPECTED_SOURCE_FILES,
    prepare_hydra_r3d_v2_hfss_case_source,
)
from filterlib.hydra_r3d_hfss_bootstrap import _run_com_import_probe  # noqa: E402
from filterlib.hydra_r3d_v2 import (  # noqa: E402
    generate_hydra_r3d_v2_design,
    hydra_r3d_v2_simir,
)


def _forbidden_process_snapshot() -> set[tuple[int, float, str]]:
    import psutil

    forbidden = {"ansysedt.exe", "ansysedtsv.exe", "ansysli_util.exe"}
    result: set[tuple[int, float, str]] = set()
    for process in psutil.process_iter(["pid", "name", "create_time"]):
        try:
            name = str(process.info.get("name") or "").casefold()
            if name in forbidden:
                result.add(
                    (int(process.info["pid"]), float(process.info["create_time"]), name)
                )
        except (psutil.AccessDenied, psutil.NoSuchProcess, psutil.ZombieProcess):
            continue
    return result


def _write_transport_authority_fixture(
    namespace: dict,
    path: Path,
    *,
    policy_id: str,
    run_id: str,
    manifest_sha256: str,
    runner_sha256: str,
    canonical_executable: Path,
    aedt_file_version: str,
    aedt_sha256: str,
    operation_mode: str | None = None,
    target_project_path: Path | None = None,
) -> Path:
    """Write one short-lived, test-only authority for the rendered validator."""

    branch = namespace["license_branch_contract"](policy_id)
    issued_at = datetime.now(timezone.utc) - timedelta(seconds=1)
    expires_at = issued_at + timedelta(minutes=5)
    payload = {
        "schema": namespace["TRANSPORT_EXCEPTION_AUTHORITY_SCHEMA"],
        "encoding": native_data.ENCODING,
        "authority_id": "hydra-static-test-fixture",
        "authorized": True,
        "policy_id": policy_id,
        "license_branch": branch["license_branch"],
        "transport": branch["transport"],
        "run_binding": {
            "run_id": run_id,
            "bound_input_manifest_sha256": manifest_sha256,
            "runner_sha256": runner_sha256,
        },
        "binary_identity": {
            "aedt_path": str(canonical_executable.resolve()),
            "aedt_file_version": aedt_file_version,
            "aedt_sha256": aedt_sha256,
        },
        "issued_at_utc": issued_at.isoformat().replace("+00:00", "Z"),
        "expires_at_utc": expires_at.isoformat().replace("+00:00", "Z"),
        "scope": {
            "case_count": 1,
            "reusable": False,
            "standard_production_compliant": False,
        },
    }
    if policy_id in {namespace["EXACT_LOCAL_BASE_EXCEPTION_POLICY_ID"],
                     namespace["EXACT_LOCAL_BASE_COM_EXCEPTION_POLICY_ID"]}:
        if operation_mode is None or target_project_path is None:
            raise AssertionError("Exact-base authority fixture requires operation/project scope")
        grpc = policy_id == namespace["EXACT_LOCAL_BASE_EXCEPTION_POLICY_ID"]
        payload["schema"] = namespace["TRANSPORT_EXCEPTION_AUTHORITY_SCHEMA_V2"]
        payload["operation_scope"] = {
            "operation_mode": operation_mode,
            "solve": False,
            "target_project_path": str(target_project_path.resolve()),
            "requested_host": namespace["LOOPBACK_GRPC_MACHINE"] if grpc else "",
            "launch_argument_form": "host:port" if grpc else "none",
            "insecure_mode_forbidden": True,
            "all_owned_listeners_loopback_required": True,
        }
    path.write_text(native_data.dumps(payload, sort_keys=True), encoding="utf-8")
    return path


@contextmanager
def _listener_isolation_fixture(namespace, root, run_id):
    """Real run-local zero-server bytes; no Desktop, listener, or license call."""
    temporary = root / (run_id + "-temp")
    temporary.mkdir()
    environment = {key: value for key, value in os.environ.items()
                   if key not in {namespace["ACL_LOOPBACK_ENVIRONMENT"],
                                  namespace["APDLINKS_CONFIG_ENVIRONMENT"]}}
    environment.update(TEMP=str(temporary.resolve()), TMP=str(temporary.resolve()))
    with mock.patch.dict(os.environ, environment, clear=True):
        yield {"listener_isolation": namespace["create_owned_aedt_listener_isolation"](run_id)}


class HydraR3DHfssStrictCaseTests(unittest.TestCase):
    def setUp(self) -> None:
        (REPO_ROOT / "tmp").mkdir(exist_ok=True)
        self.temporary = tempfile.TemporaryDirectory(
            prefix="test-hydra-v2-hfss-", dir=REPO_ROOT / "tmp"
        )
        self.root = Path(self.temporary.name)

    def tearDown(self) -> None:
        self.temporary.cleanup()

    def _prepare(self, name: str = "source") -> tuple[Path, dict]:
        source = self.root / name
        result = prepare_hydra_r3d_v2_hfss_case_source(source)
        return source, result

    def _runner_namespace(self, name):
        # Give the self-contained codec the same module context as a real file.
        runner = self.root / "run_hfss.py"
        runner.write_text(render_hfss_pyaedt_script(), encoding="utf-8")
        namespace = {"__name__": name, "__file__": str(runner)}
        exec(compile(runner.read_text(encoding="utf-8"), str(runner), "exec"), namespace)
        return namespace

    def _probe_fixture(self):
        """Bind the real canonical import probe; the runner hash is never executed."""
        layout = {name: self.root / ("probe-" + name)
                  for name in ("runtime", "project", "evidence")}
        for directory in layout.values():
            directory.mkdir()
        relative = "hfss/scripts/com_import_probe.py"
        source = REPO_ROOT / "python/metaclaw_hfss/runtime/com_import_probe.py"
        payload = source.read_bytes()
        target = layout["runtime"] / relative
        target.parent.mkdir(parents=True)
        target.write_bytes(payload)
        digest = hashlib.sha256(payload).hexdigest()
        manifest = {"schema": "metaclaw.hfss_bound_input_manifest/3.0",
                    "encoding": native_data.ENCODING,
                    "entrypoint": "hfss/runner.py", "python_import_root": "hfss",
                    "files": {relative: digest, "hfss/runner.py": "2" * 64}}
        snapshot = {"manifest": manifest,
                    "manifest_sha256": native_data.canonical_sha256(manifest),
                    "files": {relative: {"path": str(target.resolve()), "sha256": digest,
                                          "size_bytes": len(payload)},
                              "hfss/runner.py": {"sha256": "2" * 64}}}
        return layout, snapshot, payload

    def test_com_probe_executes_only_the_manifest_bound_canonical_bytes(self):
        layout, snapshot, payload = self._probe_fixture()
        completed = subprocess.CompletedProcess(
            [], 0, native_data.dumps({"accepted": True}).encode("utf-8"), b""
        )
        with mock.patch("filterlib.hydra_r3d_hfss_bootstrap.subprocess.run", return_value=completed) as execute:
            _run_com_import_probe(layout, snapshot, "probe-contract")
        self.assertEqual(execute.call_args.args[0],
                         [sys.executable, "-I", "-B", "-"])
        self.assertEqual(execute.call_args.kwargs["input"], payload)
        self.assertNotIn("text", execute.call_args.kwargs)
        self.assertEqual(execute.call_args.kwargs["timeout"], 60)
        target = layout["runtime"] / "hfss/scripts/com_import_probe.py"
        target.write_bytes(payload + b"\n# changed after snapshot\n")
        with mock.patch("filterlib.hydra_r3d_hfss_bootstrap.subprocess.run") as execute:
            with self.assertRaisesRegex(RuntimeError, "source identity drift"):
                _run_com_import_probe(layout, snapshot, "probe-contract")
        execute.assert_not_called()

    def test_prepared_diagnostic_case_is_hash_bound_and_blocks_authority_free_preflight(self):
        source, prepared = self._prepare()
        observed = {
            item.relative_to(source).as_posix()
            for item in source.rglob("*")
            if item.is_file()
        }
        self.assertEqual(observed, EXPECTED_SOURCE_FILES)
        self.assertTrue(prepared["manifest"]["created_without_aedt_or_license"])
        self.assertFalse(prepared["manifest"]["standard_production_compliant"])
        license_module = (
            source / "payload" / "license" / "lib" / "HfssV242LicenseGate.psm1"
        )
        license_source = license_module.read_text(encoding="utf-8")
        self.assertIn("Get-HfssSha256File", license_source)
        self.assertNotIn("Get-FileHash", license_source)
        hash_target = source / "payload" / "hfss" / "runner.py"
        powershell = subprocess.run(
            [
                "powershell.exe",
                "-NoProfile",
                "-NonInteractive",
                "-Command",
                (
                    "$m=Import-Module -Name '"
                    + str(license_module).replace("'", "''")
                    + "' -Force -ErrorAction Stop; "
                    + "$v=Get-HfssSha256File -LiteralPath '"
                    + str(hash_target).replace("'", "''")
                    + "'; Write-Output $v"
                ),
            ],
            capture_output=True,
            text=True,
            check=False,
            timeout=30,
        )
        self.assertEqual(powershell.returncode, 0, powershell.stderr)
        self.assertEqual(
            powershell.stdout.strip(), hashlib.sha256(hash_target.read_bytes()).hexdigest()
        )

        simir = native_data.loads(
            (source / "payload" / "hfss" / "simir_input.yaml").read_text(
                encoding="utf-8"
            )
        )
        policy = simir["studies"][0]["solver_hints"]["evidence_policy"]
        self.assertEqual(policy["profile_id"], "hydra-r3d-v2-coarse-diagnostic-v1")
        self.assertTrue(policy["non_promoting"])
        self.assertEqual(len(simir["studies"][0]["sweeps"]), 1)
        self.assertEqual(simir["studies"][0]["sweeps"][0]["points"], 101)
        self.assertEqual(simir["studies"][0]["sweeps"][0]["sweep_type"], "Interpolating")
        admission = simir["metadata"]["execution_admission"]
        self.assertTrue(admission["hfss_launch_admitted"])
        self.assertTrue(admission["strict_bound_runtime_required"])
        self.assertFalse(admission["scientific_spec_promotion_admitted"])
        self.assertIn(
            "exact_declared_setup_and_sweep_type_readback",
            admission["required_native_gates"],
        )
        self.assertNotIn(
            "exact_setup_and_discrete_sweep_readback",
            admission["required_native_gates"],
        )

        run_root = self.root / "preflight-run"
        before = _forbidden_process_snapshot()
        completed = subprocess.run(
            [
                sys.executable,
                str(source / "bootstrap.py"),
                "--preflight",
                "--run-root",
                str(run_root),
                "--run-id",
                "test-hydra-v2-preflight",
            ],
            cwd=source,
            capture_output=True,
            text=True,
            check=False,
            timeout=180,
        )
        after = _forbidden_process_snapshot()
        self.assertEqual(after, before)
        self.assertEqual(completed.returncode, 2)
        self.assertIn(
            "an exact-base transport exception requires --transport-exception-authority",
            completed.stderr,
        )
        bootstrap = native_data.loads(
            (run_root / "evidence" / "bound-runtime-bootstrap.yaml").read_text(
                encoding="utf-8"
            )
        )
        self.assertTrue(bootstrap["accepted"])
        self.assertEqual(bootstrap["manifest"]["entrypoint"], "hfss/runner.py")
        self.assertEqual(len(bootstrap["manifest_sha256"]), 64)
        self.assertFalse((run_root / "evidence" / "hfss-run-report.yaml").exists())
        self.assertFalse((run_root / "bound-runtime" / "hfss" / "batch.log").exists())

    def test_source_payload_hash_drift_blocks_before_license_or_aedt(self):
        source, _ = self._prepare()
        runner = source / "payload" / "hfss" / "runner.py"
        with runner.open("ab") as stream:
            stream.write(b"\n# adversarial drift\n")
        before = _forbidden_process_snapshot()
        completed = subprocess.run(
            [
                sys.executable,
                str(source / "bootstrap.py"),
                "--preflight",
                "--run-root",
                str(self.root / "tampered-run"),
                "--run-id",
                "test-hydra-v2-tamper",
            ],
            cwd=source,
            capture_output=True,
            text=True,
            check=False,
            timeout=60,
        )
        after = _forbidden_process_snapshot()
        self.assertEqual(after, before)
        self.assertEqual(completed.returncode, 2)
        self.assertIn("case-source file hash drift", completed.stderr)

    def test_source_extra_payload_file_blocks_before_license_or_aedt(self):
        source, _ = self._prepare()
        (source / "payload" / "hfss" / "unbound-extra.py").write_text(
            "raise RuntimeError('must never execute')\n", encoding="utf-8"
        )
        before = _forbidden_process_snapshot()
        completed = subprocess.run(
            [
                sys.executable,
                str(source / "bootstrap.py"),
                "--preflight",
                "--run-root",
                str(self.root / "extra-run"),
                "--run-id",
                "test-hydra-v2-extra",
            ],
            cwd=source,
            capture_output=True,
            text=True,
            check=False,
            timeout=60,
        )
        after = _forbidden_process_snapshot()
        self.assertEqual(after, before)
        self.assertEqual(completed.returncode, 2)
        self.assertIn("missing or extra files", completed.stderr)

    def test_exact_base_transport_exception_is_opt_in_and_fail_closed(self):
        namespace = self._runner_namespace("__hydra_transport_test__")
        fake = self.root / "ansysedt.exe"
        fake.write_bytes(b"exact fake identity input")
        expected_hash = next(iter(namespace["EXACT_LOCAL_BASE_EXCEPTION_EXECUTABLES"]))
        run_id = "hydra-static-grpc-authority-test"
        manifest_sha256 = "1" * 64
        runner_sha256 = "2" * 64
        target_project = self.root / "authorized-grpc-target.aedt"
        authority_path = _write_transport_authority_fixture(
            namespace,
            self.root / "grpc-transport-authority.yaml",
            policy_id=namespace["EXACT_LOCAL_BASE_EXCEPTION_POLICY_ID"],
            run_id=run_id,
            manifest_sha256=manifest_sha256,
            runner_sha256=runner_sha256,
            canonical_executable=fake,
            aedt_file_version="2024.2.0.1",
            aedt_sha256=expected_hash,
            operation_mode="construction",
            target_project_path=target_project,
        )
        authority_arguments = {
            "exception_authority_path": str(authority_path),
            "run_id": run_id,
            "input_manifest_sha256": manifest_sha256,
            "runner_sha256": runner_sha256,
            "operation_mode": "construction",
            "solve": False,
            "target_project_path": str(target_project),
        }
        clean_environment = {
            key: value
            for key, value in os.environ.items()
            if key
            not in {
                namespace["LEGACY_GRPC_ARGUMENT_ENVIRONMENT"],
                namespace["LEGACY_COM_ENVIRONMENT"],
                namespace["LOCAL_SOLVE_LOOPBACK_ENVIRONMENT"],
            }
        }
        with (
            mock.patch.dict(namespace["os"].environ, clean_environment, clear=True),
            mock.patch.dict(namespace, {"CANONICAL_AEDT_EXECUTABLE": fake}),
            mock.patch.dict(namespace, {"sha256_file": lambda _path: expected_hash}),
            mock.patch.dict(namespace, {"windows_file_version": lambda _path: "2024.2.0.1"}),
        ):
            standard = namespace["aedt_transport_compatibility_payload"](False)
            self.assertFalse(standard["accepted"])
            self.assertEqual(
                standard["reason"], "aedt_transport_build_not_allowlisted"
            )
            missing_authority = namespace["aedt_transport_compatibility_payload"](True)
            self.assertFalse(missing_authority["accepted"])
            self.assertEqual(
                missing_authority["reason"], "transport_exception_authority_invalid"
            )
            exception = namespace["aedt_transport_compatibility_payload"](
                True, **authority_arguments
            )
            self.assertTrue(exception["accepted"])
            self.assertTrue(exception["legacy_grpc_args_allowed"])
            self.assertFalse(exception["standard_production_compliant"])
            self.assertTrue(exception["exception_authority"]["accepted"])

            namespace["os"].environ[namespace["LEGACY_GRPC_ARGUMENT_ENVIRONMENT"]] = "True"
            dirty = namespace["aedt_transport_compatibility_payload"](
                True, **authority_arguments
            )
            self.assertFalse(dirty["accepted"])
            self.assertEqual(
                dirty["reason"], "legacy_grpc_environment_must_be_absent_before_runner"
            )
            namespace["os"].environ.pop(namespace["LEGACY_GRPC_ARGUMENT_ENVIRONMENT"])
            namespace["os"].environ[namespace["LEGACY_COM_ENVIRONMENT"]] = "true"
            legacy = namespace["aedt_transport_compatibility_payload"](
                True, **authority_arguments
            )
            self.assertFalse(legacy["accepted"])
            self.assertEqual(legacy["reason"], "grpc_transport_required")

        with (
            mock.patch.dict(namespace["os"].environ, clean_environment, clear=True),
            mock.patch.dict(namespace, {"CANONICAL_AEDT_EXECUTABLE": fake}),
            mock.patch.dict(namespace, {"sha256_file": lambda _path: "0" * 64}),
            mock.patch.dict(namespace, {"windows_file_version": lambda _path: "2024.2.0.1"}),
        ):
            wrong_hash = namespace["aedt_transport_compatibility_payload"](
                True, **authority_arguments
            )
            self.assertFalse(wrong_hash["accepted"])
            self.assertEqual(
                wrong_hash["reason"], "exact_local_v242_base_identity_not_allowlisted"
            )

    def test_interpolating_setup_is_only_accepted_for_exact_nonpromoting_profile(self):
        namespace = self._runner_namespace("__hydra_setup_test__")
        policy = {
            "max_delta_s": 0.005,
            "minimum_passes": 2,
            "minimum_converged_passes": 2,
            "maximum_passes": 12,
            "percent_refinement": 20.0,
            "basis_order": 1,
            "current_adapter_applies_setup_policy": True,
            "all_sweeps_discrete": False,
            "final_sweep_type": "Interpolating",
            "profile_id": "hydra-r3d-v2-coarse-diagnostic-v1",
            "non_promoting": True,
            "notch_verification_enabled": False,
            "production_mesh_policy_satisfied": False,
        }
        study = {
            "sweeps": [{"sweep_type": "Interpolating"}],
            "solver_hints": {"evidence_policy": policy},
        }
        accepted = namespace["setup_evidence_policy_spec"](study)
        self.assertTrue(accepted["valid"], accepted)
        self.assertFalse(accepted["source"]["all_sweeps_discrete"])
        mutated = json.loads(json.dumps(study))
        mutated["solver_hints"]["evidence_policy"]["non_promoting"] = False
        rejected = namespace["setup_evidence_policy_spec"](mutated)
        self.assertFalse(rejected["valid"])
        self.assertTrue(
            any("non-Discrete sweep" in reason for reason in rejected["errors"])
        )

        production = hydra_r3d_v2_simir(generate_hydra_r3d_v2_design())
        production_policy = namespace["setup_evidence_policy_spec"](
            production["studies"][0]
        )
        self.assertTrue(production_policy["valid"], production_policy)
        self.assertTrue(production_policy["source"]["all_sweeps_discrete"])
        drifted_production = json.loads(json.dumps(production["studies"][0]))
        drifted_production["solver_hints"]["evidence_policy"][
            "all_sweeps_discrete"
        ] = False
        rejected_production = namespace["setup_evidence_policy_spec"](
            drifted_production
        )
        self.assertFalse(rejected_production["valid"])
        self.assertTrue(
            any(
                "all_sweeps_discrete" in reason
                for reason in rejected_production["errors"]
            )
        )

    def test_exact_base_dotnet_com_exception_is_static_exact_and_environment_clean(self):
        namespace = self._runner_namespace("__hydra_com_transport_test__")
        canonical_executable = Path(namespace["CANONICAL_AEDT_EXECUTABLE"])
        aedt_sha256 = next(iter(namespace["EXACT_LOCAL_BASE_EXCEPTION_EXECUTABLES"]))
        run_id = "hydra-static-com-authority-test"
        manifest_sha256 = "3" * 64
        runner_sha256 = "4" * 64
        target_project = self.root / "authorized-com-target.aedt"
        authority_path = _write_transport_authority_fixture(
            namespace,
            self.root / "com-transport-authority.yaml",
            policy_id=namespace["EXACT_LOCAL_BASE_COM_EXCEPTION_POLICY_ID"],
            run_id=run_id,
            manifest_sha256=manifest_sha256,
            runner_sha256=runner_sha256,
            canonical_executable=canonical_executable,
            aedt_file_version="2024.2.0.1",
            aedt_sha256=aedt_sha256,
            operation_mode="construction",
            target_project_path=target_project,
        )
        authority_arguments = {
            "exception_authority_path": str(authority_path),
            "run_id": run_id,
            "input_manifest_sha256": manifest_sha256,
            "runner_sha256": runner_sha256,
            "operation_mode": "construction",
            "solve": False,
            "target_project_path": str(target_project),
        }
        clean_environment = {
            key: value
            for key, value in os.environ.items()
            if key
            not in {
                namespace["LEGACY_GRPC_ARGUMENT_ENVIRONMENT"],
                namespace["LEGACY_COM_ENVIRONMENT"],
            }
        }
        run_temp = self.root / "configure-com-temp"
        run_temp.mkdir()
        clean_environment.update(TEMP=str(run_temp), TMP=str(run_temp))
        with mock.patch.dict(namespace["os"].environ, clean_environment, clear=True):
            missing_authority = namespace["aedt_transport_compatibility_payload"](
                allow_exact_local_base_com_exception=True
            )
            self.assertFalse(missing_authority["accepted"])
            self.assertEqual(
                missing_authority["reason"], "transport_exception_authority_invalid"
            )
            compatibility = namespace["aedt_transport_compatibility_payload"](
                allow_exact_local_base_com_exception=True,
                **authority_arguments,
            )
            self.assertTrue(compatibility["accepted"], compatibility)
            self.assertTrue(compatibility["exception_authority"]["accepted"])
            self.assertEqual(
                compatibility["policy_id"],
                "aedt-v242-base-2024.2.0.1-local-dotnet-com-loopback-explicit-exception-v2",
            )
            runtime = compatibility["dotnet_com_runtime"]
            self.assertTrue(runtime["accepted"], runtime)
            self.assertEqual(
                runtime["core_com_scripting_dll_sha256"],
                "93aada6576f54b43cd10b02832e029b63ad24b79c6b354fcb9d92d60f3378cd7",
            )
            self.assertEqual(
                runtime["assembly_full_name"],
                "Ansys.Ansoft.CoreCOMScripting, Version=1.0.0.0, Culture=neutral, PublicKeyToken=null",
            )
            self.assertEqual(
                runtime["standalone_wrapper_type"],
                "Ansys.Ansoft.CoreCOMScripting.COM.StandalonePyScriptWrapper",
            )
            policy = namespace["configure_pyaedt_exact_local_com_transport"]()
            self.assertTrue(policy["accepted"], policy)
            self.assertFalse(policy["observed_use_grpc_api"])
            self.assertTrue(policy["observed_use_multi_desktop"])
            self.assertEqual(
                policy["local_solve_loopback_environment_observed"], "1"
            )
            self.assertEqual(policy["owned_listener_scope"], "loopback_only")
            restored = namespace["restore_pyaedt_transport_settings"](policy)
            self.assertTrue(restored["success"], restored)
            self.assertTrue(
                restored["local_solve_loopback_environment_absent_after_restore"]
            )

            namespace["os"].environ[
                namespace["LEGACY_GRPC_ARGUMENT_ENVIRONMENT"]
            ] = "True"
            blocked = namespace["aedt_transport_compatibility_payload"](
                allow_exact_local_base_com_exception=True,
                **authority_arguments,
            )
            self.assertFalse(blocked["accepted"])
            self.assertEqual(
                blocked["reason"], "dotnet_com_runtime_prerequisite_failed"
            )

    def test_com_ownership_requires_native_pid_parent_session_and_loopback_only_direct_listeners(self):
        namespace = self._runner_namespace("__hydra_com_ownership_test__")
        from ansys.aedt.core.generic.settings import settings
        from ansys.aedt.core.internal.desktop_sessions import _desktop_sessions

        fake_executable = self.root / "ansysedt.exe"
        fake_executable.write_bytes(b"fake-aedt")
        fake_hash = hashlib.sha256(fake_executable.read_bytes()).hexdigest()
        process_id = 43210

        class FakeODesktop:
            def GetProcessID(self):
                return process_id

        class FakeDesktop:
            launched_by_pyaedt = True
            is_grpc_api = False
            odesktop = FakeODesktop()

            def __init__(self):
                self.aedt_process_id = None
                self._Desktop__machine = "127.0.0.1"
                self._Desktop__port = 10460

            @property
            def machine(self):
                raise AssertionError("COM capture must not read lazy Desktop.machine")

            @property
            def port(self):
                raise AssertionError("COM capture must not read lazy Desktop.port")

        class FakeProcess:
            def __init__(self, _process_id):
                self.pid = _process_id

            def children(self, recursive=True):
                return []

        identity = {
            "process_id": process_id,
            "parent_process_id": os.getpid(),
            "creation_time": 200.0,
            "windows_session_id": 7,
            "name": "ansysedt.exe",
            "executable": str(fake_executable.resolve()),
            "executable_sha256": fake_hash,
            "command_line_tokens": [str(fake_executable), "-Embedding"],
            "command_line_sha256": "a" * 64,
            "grpc_launch_argument_present": False,
            "grpc_launch_argument_tokens": [],
            "identity_readable": True,
        }
        previous_grpc = settings.use_grpc_api
        previous_multi = settings.use_multi_desktop
        previous_loopback = os.environ.get(
            namespace["LOCAL_SOLVE_LOOPBACK_ENVIRONMENT"]
        )
        settings.use_grpc_api = False
        settings.use_multi_desktop = True
        os.environ[namespace["LOCAL_SOLVE_LOOPBACK_ENVIRONMENT"]] = "1"
        clean_environment = {
            key: value
            for key, value in os.environ.items()
            if key
            not in {
                namespace["LEGACY_GRPC_ARGUMENT_ENVIRONMENT"],
                namespace["LEGACY_COM_ENVIRONMENT"],
                namespace["LOCAL_SOLVE_LOOPBACK_ENVIRONMENT"],
            }
        }
        clean_environment[namespace["LOCAL_SOLVE_LOOPBACK_ENVIRONMENT"]] = "1"
        desktop = FakeDesktop()
        try:
            with (
                mock.patch.dict(namespace["os"].environ, clean_environment, clear=True),
                _listener_isolation_fixture(namespace, self.root, "com-ownership") as transport_policy,
                mock.patch.dict(_desktop_sessions, {None: desktop}, clear=True),
                mock.patch.dict(
                    namespace, {"CANONICAL_AEDT_EXECUTABLE": fake_executable}
                ),
                mock.patch.dict(namespace, {"sha256_file": lambda _path: fake_hash}),
                mock.patch.dict(namespace, {"process_identity": lambda _pid: dict(identity)}),
                mock.patch.dict(namespace, {"windows_session_id": lambda _pid: 7}),
                mock.patch.dict(namespace, {"tcp_listener_inventory": lambda *_args: []}),
                mock.patch.dict(
                    namespace,
                    {"COM_LISTENER_STABILIZATION_INTERVAL_SECONDS": 0.0},
                ),
                mock.patch.dict(
                    namespace,
                    {
                        "owned_process_tcp_listener_inventory": lambda _items: {
                            "checked_processes": [dict(identity)],
                            "listeners": [],
                        }
                    },
                ),
                mock.patch("psutil.Process", FakeProcess),
            ):
                accepted = namespace["capture_owned_aedt_com_session"](
                    desktop, [], [], 199.0, "run-com", True, transport_policy
                )
                self.assertTrue(accepted["accepted"], accepted)
                self.assertTrue(accepted["no_grpc_listener_verified"])
                self.assertTrue(accepted["no_nonloopback_listener_verified"])
                self.assertTrue(accepted["desktop_registry"]["migration_performed"])
                self.assertEqual(accepted["desktop_aedt_process_id"], process_id)
                self.assertFalse(accepted["desktop_public_machine_getter_read"])
                self.assertFalse(accepted["desktop_public_port_getter_read"])
                self.assertEqual(accepted["desktop_private_cached_port"], 10460)
                self.assertFalse(
                    accepted[
                        "desktop_private_cached_transport_metadata_authoritative"
                    ]
                )
                self.assertEqual(
                    accepted["listener_stabilization"]["sample_count"], 5
                )
                self.assertEqual(accepted["native_odesktop_process_id"], process_id)
                self.assertEqual(accepted["process"]["parent_process_id"], os.getpid())

                namespace["os"].environ.pop(
                    namespace["LOCAL_SOLVE_LOOPBACK_ENVIRONMENT"], None
                )
                try:
                    with self.assertRaisesRegex(
                        RuntimeError,
                        "ANSYSEM_USE_LOOPBACK_FOR_LOCAL_SOLVE=1",
                    ):
                        namespace["capture_owned_aedt_com_session"](
                            desktop, [], [], 199.0, "run-com", True, transport_policy
                        )
                finally:
                    namespace["os"].environ[
                        namespace["LOCAL_SOLVE_LOOPBACK_ENVIRONMENT"]
                    ] = "1"

                drifted = dict(identity)
                drifted["grpc_launch_argument_present"] = True
                with mock.patch.dict(
                    namespace, {"process_identity": lambda _pid: dict(drifted)}
                ):
                    rejected_grpc = namespace["capture_owned_aedt_com_session"](
                        desktop, [], [], 199.0, "run-com", True, transport_policy
                    )
                self.assertFalse(rejected_grpc["accepted"])
                self.assertIn(
                    "grpc_launch_arguments_absent", rejected_grpc["failed_checks"]
                )

                with mock.patch.dict(
                        namespace,
                        {
                            "owned_process_tcp_listener_inventory": lambda _items: {
                                "checked_processes": [dict(identity)],
                                "listeners": [
                                    {
                                        "process_id": process_id,
                                        "address": "0.0.0.0",
                                        "port": 7355,
                                        "loopback": False,
                                    }
                                ],
                            }
                        },
                    ):
                    rejected_listener = namespace["capture_owned_aedt_com_session"](
                        desktop, [], [], 199.0, "run-com", True, transport_policy
                    )
                self.assertFalse(rejected_listener["accepted"])
                self.assertEqual(
                    rejected_listener["reason"],
                    "owned_nonloopback_tcp_listener_gate_failed",
                )
                self.assertEqual(rejected_listener["owned_tcp_listener_count"], 1)
                self.assertTrue(rejected_listener["cleanup_authorized"])

                sample_calls = {"count": 0}

                def delayed_listener(_items):
                    sample_calls["count"] += 1
                    return {
                        "checked_processes": [dict(identity)],
                        "listeners": (
                            [
                                {
                                    "process_id": process_id,
                                    "address": "::",
                                    "port": 10460,
                                    "loopback": False,
                                }
                            ]
                            if sample_calls["count"] == 3
                            else []
                        ),
                    }

                with mock.patch.dict(
                    namespace,
                    {"owned_process_tcp_listener_inventory": delayed_listener},
                ):
                    rejected_delayed_listener = namespace[
                        "capture_owned_aedt_com_session"
                    ](desktop, [], [], 199.0, "run-com", True, transport_policy)
                self.assertFalse(rejected_delayed_listener["accepted"])
                self.assertEqual(
                    rejected_delayed_listener["reason"],
                    "owned_nonloopback_tcp_listener_gate_failed",
                )
                self.assertEqual(
                    [
                        item["zero_listener_sample"]
                        for item in rejected_delayed_listener[
                            "listener_stabilization"
                        ]["samples"]
                    ],
                    [True, True, False, True, True],
                )

                with mock.patch.dict(
                    namespace,
                    {
                        "owned_process_tcp_listener_inventory": lambda _items: {
                            "checked_processes": [dict(identity)],
                            "listeners": [
                                {
                                    "process_id": process_id,
                                    "address": "127.0.0.1",
                                    "port": 1975,
                                    "loopback": True,
                                },
                                {
                                    "process_id": process_id,
                                    "address": "::1",
                                    "port": 2001,
                                    "loopback": True,
                                },
                            ],
                        }
                    },
                ):
                    accepted_loopback = namespace[
                        "capture_owned_aedt_com_session"
                    ](desktop, [], [], 199.0, "run-com", True, transport_policy)
                self.assertTrue(accepted_loopback["accepted"], accepted_loopback)
                self.assertFalse(accepted_loopback["no_owned_tcp_listener_verified"])
                self.assertFalse(accepted_loopback["no_grpc_listener_verified"])
                self.assertTrue(
                    accepted_loopback["all_owned_tcp_listeners_loopback_verified"]
                )
                self.assertTrue(
                    accepted_loopback["no_nonloopback_listener_verified"]
                )
                self.assertEqual(
                    accepted_loopback["loopback_owned_tcp_listener_count"], 2
                )
        finally:
            settings.use_grpc_api = previous_grpc
            settings.use_multi_desktop = previous_multi
            if previous_loopback is None:
                os.environ.pop(
                    namespace["LOCAL_SOLVE_LOOPBACK_ENVIRONMENT"], None
                )
            else:
                os.environ[
                    namespace["LOCAL_SOLVE_LOOPBACK_ENVIRONMENT"]
                ] = previous_loopback

    def test_com_operation_and_desktop_release_phases_are_signature_exact(self):
        namespace = self._runner_namespace("__hydra_com_phase_test__")
        from ansys.aedt.core.generic.settings import settings
        from ansys.aedt.core.internal.desktop_sessions import _desktop_sessions

        process_id = 43111

        class FakeODesktop:
            def GetProcessID(self):
                return process_id

        class FakeDesktop:
            is_grpc_api = False
            odesktop = FakeODesktop()

            def __init__(self):
                self.release_calls = []

            def release_desktop(self, close_projects=True, close_on_exit=True):
                self.release_calls.append(
                    {
                        "close_projects": close_projects,
                        "close_on_exit": close_on_exit,
                    }
                )
                return True

        desktop = FakeDesktop()
        identity = {
            "process_id": process_id,
            "creation_time": 10.0,
            "executable": r"C:\Program Files\AnsysEM\v242\Win64\ansysedt.exe",
        }
        ownership = {
            "accepted": True,
            "cleanup_authorized": False,
            "run_id": "com-phase-run",
            "transport": "dotnet_com_local_process",
            "native_odesktop_process_id": process_id,
            "process": dict(identity),
            "owned_processes": [dict(identity)],
            "runner_windows_session_id": 7,
        }
        previous_grpc = settings.use_grpc_api
        previous_multi = settings.use_multi_desktop
        previous_loopback = os.environ.get(
            namespace["LOCAL_SOLVE_LOOPBACK_ENVIRONMENT"]
        )
        settings.use_grpc_api = False
        settings.use_multi_desktop = True
        os.environ[namespace["LOCAL_SOLVE_LOOPBACK_ENVIRONMENT"]] = "1"
        try:
            with (_listener_isolation_fixture(namespace, self.root, "com-operation") as transport_policy,
                  mock.patch.dict(_desktop_sessions, {process_id: desktop}, clear=True)):
                ownership["listener_isolation_policy"] = transport_policy["listener_isolation"]
                operation = namespace["enter_dotnet_com_operation_phase"](
                    desktop, ownership
                )
                self.assertTrue(operation["accepted"], operation)
                self.assertFalse(settings.use_multi_desktop)
                self.assertTrue(
                    operation["registry_after"]["exact_desktop_object_reused"]
                )
                with (
                    mock.patch.dict(
                        namespace,
                        {"refresh_owned_process_tree": lambda _ownership: [dict(identity)]},
                    ),
                    mock.patch.dict(
                        namespace,
                        {"exact_process_state": lambda _identity: {"state": "exited"}},
                    ),
                    mock.patch.dict(
                        namespace, {"tcp_listener_inventory": lambda *_args: []}
                    ),
                    mock.patch.dict(
                        namespace, {"inventory_aedt_processes": lambda: []}
                    ),
                ):
                    released = namespace["release_hfss_desktop"](
                        desktop,
                        ownership,
                        [],
                        "com-phase-run",
                        "desktop_session",
                    )
                self.assertTrue(released["success"], released)
                self.assertEqual(
                    released["release_api"],
                    "Desktop.release_desktop(close_projects=True, close_on_exit=True)",
                )
                self.assertEqual(
                    desktop.release_calls,
                    [{"close_projects": True, "close_on_exit": True}],
                )
                self.assertTrue(settings.use_multi_desktop)
                self.assertTrue(
                    released["com_release_phase"]["registry_after"][
                        "exact_desktop_object_reused"
                    ]
                )
            settings.use_multi_desktop = True
            with (_listener_isolation_fixture(namespace, self.root, "com-operation-negative") as transport_policy,
                  mock.patch.dict(_desktop_sessions, {process_id + 1: desktop}, clear=True)):
                ownership["listener_isolation_policy"] = transport_policy["listener_isolation"]
                with self.assertRaisesRegex(RuntimeError, "exact singleton"):
                    namespace["enter_dotnet_com_operation_phase"](
                        desktop, ownership
                    )
                self.assertTrue(settings.use_multi_desktop)
        finally:
            settings.use_grpc_api = previous_grpc
            settings.use_multi_desktop = previous_multi
            if previous_loopback is None:
                os.environ.pop(
                    namespace["LOCAL_SOLVE_LOOPBACK_ENVIRONMENT"], None
                )
            else:
                os.environ[
                    namespace["LOCAL_SOLVE_LOOPBACK_ENVIRONMENT"]
                ] = previous_loopback

    def test_bootstrap_rejects_pre_grpc_environment_before_any_run_layout(self):
        source, _ = self._prepare()
        run_root = self.root / "dirty-env-run"
        environment = dict(os.environ)
        environment["PYAEDT_USE_PRE_GRPC_ARGS"] = "True"
        before = _forbidden_process_snapshot()
        completed = subprocess.run(
            [
                sys.executable,
                str(source / "bootstrap.py"),
                "--preflight",
                "--run-root",
                str(run_root),
                "--run-id",
                "dirty-env",
            ],
            cwd=source,
            env=environment,
            capture_output=True,
            text=True,
            check=False,
            timeout=60,
        )
        after = _forbidden_process_snapshot()
        self.assertEqual(after, before)
        self.assertEqual(completed.returncode, 2)
        self.assertIn("PYAEDT_USE_PRE_GRPC_ARGS is forbidden", completed.stderr)
        self.assertFalse(run_root.exists())

    def test_bootstrap_rejects_inherited_local_solve_loopback_environment(self):
        source, _ = self._prepare()
        run_root = self.root / "dirty-loopback-env-run"
        environment = dict(os.environ)
        environment["ANSYSEM_USE_LOOPBACK_FOR_LOCAL_SOLVE"] = "1"
        before = _forbidden_process_snapshot()
        completed = subprocess.run(
            [
                sys.executable,
                str(source / "bootstrap.py"),
                "--preflight",
                "--run-root",
                str(run_root),
                "--run-id",
                "dirty-loopback-env",
            ],
            cwd=source,
            env=environment,
            capture_output=True,
            text=True,
            check=False,
            timeout=60,
        )
        after = _forbidden_process_snapshot()
        self.assertEqual(after, before)
        self.assertEqual(completed.returncode, 2)
        self.assertIn(
            "ANSYSEM_USE_LOOPBACK_FOR_LOCAL_SOLVE must be absent",
            completed.stderr,
        )
        self.assertFalse(run_root.exists())

    def test_isolated_com_import_probe_is_bound_and_launch_free(self):
        before = _forbidden_process_snapshot()
        if before:
            names = sorted({item[2] for item in before})
            self.skipTest(
                "positive COM import probe requires an Ansys-process-free host; "
                f"pre-existing process names: {', '.join(names)}"
            )
        layout, snapshot, _ = self._probe_fixture()
        output_path = _run_com_import_probe(layout, snapshot, "probe-run")
        after = _forbidden_process_snapshot()
        self.assertEqual(after, before)
        evidence = native_data.loads(output_path.read_text(encoding="utf-8"))
        self.assertTrue(evidence["accepted"], evidence)
        self.assertEqual(
            evidence["schema"], "metaclaw.hfss_dotnet_com_import_probe/2.0"
        )
        self.assertEqual(evidence["encoding"], native_data.ENCODING)
        self.assertEqual(evidence["bound_input_manifest_sha256"], snapshot["manifest_sha256"])
        self.assertEqual(evidence["runner_sha256"], "2" * 64)
        self.assertFalse(evidence["probe"]["launch_performed"])
        self.assertFalse(evidence["probe"]["license_checkout_performed"])
        self.assertEqual(evidence["probe"]["ansys_processes_before"], [])
        self.assertEqual(evidence["probe"]["ansys_processes_after"], [])
        self.assertTrue(all(evidence["probe"]["checks"].values()))
        namespace = self._runner_namespace("__hydra_com_probe_validation_test__")
        validated = namespace["validate_com_import_probe"](
            report_path=output_path,
            run_id="probe-run",
            input_manifest_sha256=snapshot["manifest_sha256"],
            runner_sha256="2" * 64,
            protocol="direct",
        )
        self.assertTrue(validated["accepted"], validated)
        # Exercise the unchanged contained producer's serialization with the
        # actual import-only payload above. No second process or authority is
        # issued: only its subprocess boundary and environment are test doubles.
        from metaclaw_hfss.runtime import contained_runner

        host_temp = self.root / "contained-probe-temp"
        host_temp.mkdir()
        plan = SimpleNamespace(
            com_import_probe_stdout_path=self.root / "contained-stdout.yaml",
            com_import_probe_stderr_path=self.root / "contained-stderr.txt",
            com_import_probe_report_path=self.root / "contained-report.yaml",
            com_import_probe_host_temp_path=host_temp,
        )
        request = SimpleNamespace(
            run_id="probe-run",
            input_manifest_sha256=snapshot["manifest_sha256"],
            runner_sha256="2" * 64,
            transport_policy_id=evidence["transport_exception_policy_id"],
        )
        def replay_probe_output(command, **kwargs):
            self.assertEqual(command[1:3], ["-I", "-B"])
            kwargs["stdout"].write(native_data.document_bytes(evidence["probe"]))
            return subprocess.CompletedProcess(command, 0)

        with (
            mock.patch.object(contained_runner.subprocess, "run", side_effect=replay_probe_output),
            mock.patch.object(contained_runner, "build_pinned_runner_environment", return_value={}),
        ):
            binding, execution = contained_runner._run_late_com_import_probe(
                request=request,
                root=self.root.resolve(),
                verification={"files": {
                    contained_runner.COM_IMPORT_PROBE_RUNTIME_RELATIVE_PATH:
                        snapshot["files"]["hfss/scripts/com_import_probe.py"],
                }},
                plan=plan,
                leases=SimpleNamespace(add=lambda *_args, **_kwargs: None),
            )
        self.assertFalse(execution["launch_performed"])
        self.assertFalse(execution["license_checkout_performed"])
        self.assertNotIn("encoding", binding.document)
        contained_kwargs = dict(
            report_path=binding.path, run_id="probe-run",
            input_manifest_sha256=snapshot["manifest_sha256"],
            runner_sha256="2" * 64,
        )
        contained_validated = namespace["validate_com_import_probe"](
            **contained_kwargs, protocol="contained",
        )
        self.assertTrue(contained_validated["accepted"])
        self.assertEqual(contained_validated["schema"], contained_runner.COM_IMPORT_PROBE_SCHEMA)
        for path, protocol in ((binding.path, "direct"), (output_path, "contained")):
            with self.subTest(crossed_protocol=protocol), self.assertRaisesRegex(
                RuntimeError, "binding or status drifted"
            ):
                namespace["validate_com_import_probe"](
                    **dict(contained_kwargs, report_path=path), protocol=protocol,
                )
        for mutation in ("encoding", "wrong_schema", "unknown_key"):
            changed = deepcopy(binding.document)
            if mutation == "encoding":
                changed["encoding"] = native_data.ENCODING
            elif mutation == "wrong_schema":
                changed["schema"] = namespace["DIRECT_COM_IMPORT_PROBE_SCHEMA"]
            else:
                changed["unrecognized_field"] = True
            changed_path = self.root / ("contained-" + mutation + ".yaml")
            changed_path.write_bytes(native_data.document_bytes(changed))
            with self.subTest(contained_mutation=mutation), self.assertRaisesRegex(
                RuntimeError, "binding or status drifted"
            ):
                namespace["validate_com_import_probe"](
                    **dict(contained_kwargs, report_path=changed_path), protocol="contained",
                )
        with self.assertRaisesRegex(RuntimeError, "protocol is invalid"):
            namespace["validate_com_import_probe"](**contained_kwargs, protocol="auto")
        for mutation in ("missing_encoding", "wrong_encoding", "wrong_schema", "unknown_key"):
            with self.subTest(mutation=mutation):
                changed = deepcopy(evidence)
                if mutation == "missing_encoding":
                    changed.pop("encoding")
                elif mutation == "wrong_encoding":
                    changed["encoding"] = "metaclaw.hfss-native-yaml/unsupported"
                elif mutation == "wrong_schema":
                    changed["schema"] = "metaclaw.hfss_dotnet_com_import_probe/1.0"
                else:
                    changed["unrecognized_field"] = True
                changed_path = self.root / (mutation + ".yaml")
                changed_path.write_text(native_data.dumps(changed), encoding="utf-8")
                with self.assertRaisesRegex(RuntimeError, "binding or status drifted"):
                    namespace["validate_com_import_probe"](
                        report_path=changed_path,
                        run_id="probe-run",
                        input_manifest_sha256=snapshot["manifest_sha256"],
                        runner_sha256="2" * 64,
                        protocol="direct",
                    )

    def test_native_wave_port_records_are_concrete_and_fail_closed_on_property_drift(self):
        namespace = self._runner_namespace("__hydra_port_test__")
        simir = hydra_r3d_v2_simir(
            generate_hydra_r3d_v2_design(), profile="diagnostic"
        )
        frames = {frame["id"]: frame for frame in simir["frames"]}

        class FakeFace:
            def __init__(self, face_id):
                self.id = face_id

        class FakeSheet:
            def __init__(self, name, object_id, face_id):
                self.name = name
                self.id = object_id
                self.object_type = "Sheet"
                self.faces = [FakeFace(face_id)]

        class FakeBoundary:
            def __init__(self, name, props):
                self.name = name
                self.type = "Wave Port"
                self.props = props
                self.properties = {
                    "Name": name,
                    "Type": "Wave Port",
                    "NumModes": props["NumModes"],
                }

        class FakeBoundaryModule:
            def __init__(self, owner):
                self.owner = owner

            def GetExcitations(self):
                result = []
                for boundary in self.owner.boundaries:
                    result.extend([f"{boundary.name}:1", "Wave Port"])
                return result

        class FakeModeler:
            def __init__(self, objects):
                self.objects = objects

            @property
            def object_names(self):
                return list(self.objects)

            def __getitem__(self, name):
                return self.objects[name]

        class FakeHfss:
            def __init__(self, objects, drift=False):
                self.modeler = FakeModeler(objects)
                self.boundaries = []
                self.oboundary = FakeBoundaryModule(self)
                self.drift = drift

            def wave_port(self, **kwargs):
                characteristic = kwargs["characteristic_impedance"]
                if self.drift and kwargs["name"] == "wave_port_2":
                    characteristic = "Zwave"
                props = {
                    "Objects": [kwargs["assignment"]],
                    "NumModes": kwargs["modes"],
                    "UseLineModeAlignment": False,
                    "DoDeembed": bool(kwargs["deembed"]),
                    "RenormalizeAllTerminals": kwargs["renormalize"],
                    "Modes": {
                        "Mode1": {
                            "ModeNum": 1,
                            "UseIntLine": True,
                            "IntLine": {
                                "Start": list(kwargs["integration_line"][0]),
                                "End": list(kwargs["integration_line"][1]),
                            },
                            "AlignmentGroup": 0,
                            "CharImp": characteristic,
                        }
                    },
                }
                boundary = FakeBoundary(kwargs["name"], props)
                self.boundaries.append(boundary)
                return boundary

        objects = {
            "port_sheet_p1": FakeSheet("port_sheet_p1", 101, 201),
            "port_sheet_p2": FakeSheet("port_sheet_p2", 102, 202),
        }
        records = namespace["create_wave_port_excitations"](
            FakeHfss(objects), simir, frames, "mm", objects
        )
        self.assertEqual(len(records), 2)
        for index, record in enumerate(records, start=1):
            self.assertEqual(
                record["schema"], "metaclaw.hfss_native_wave_port_readback/1.0"
            )
            self.assertEqual(record["native_num_modes"], 1)
            self.assertEqual(record["native_mode_numbers"], [1])
            self.assertEqual(record["native_characteristic_impedances"], ["Zpi"])
            self.assertFalse(record["native_renormalize"])
            self.assertFalse(record["native_deembed"])
            self.assertEqual(len(record["native_properties_sha256"]), 64)
            self.assertEqual(record["native_target_sheet_face_ids"], [200 + index])
            self.assertTrue(record["readback_verified"])

        with self.assertRaisesRegex(RuntimeError, "property readback drifted"):
            namespace["create_wave_port_excitations"](
                FakeHfss(objects, drift=True), simir, frames, "mm", objects
            )

    def test_result_path_budget_rejects_overlong_project_before_launch(self):
        namespace = self._runner_namespace("__hydra_path_test__")
        overlong = Path("D:/") / ("a" * 210) / "hydra-r3d.aedt"
        with self.assertRaisesRegex(RuntimeError, "exceeds the conservative Windows budget"):
            namespace["require_windows_result_path_budget"](overlong)


if __name__ == "__main__":
    unittest.main()
