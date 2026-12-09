"""Durable RFIC demo admission using the existing runtime job store and owned workers.

This source-only application service never imports the numerical solver namespace.
The worker computes; this module owns bounded jobs, files, cancellation and transport.
"""
from __future__ import annotations

from datetime import datetime, timezone
from contextlib import nullcontext
import importlib.util
import math
import os
from pathlib import Path
import platform
import re
import subprocess
import sys
import threading
import time
import uuid
import zipfile
import tempfile

import numpy as np

from metaclaw_core import owned_process, yaml_io
from metaclaw_core.rfic_demo_contract import MODEL_REVISION, RESULT_SCHEMA, default_project, input_digest, resolved_physics, validate_project
try:
    from .job_store import SQLiteJobStore
except ImportError:
    from job_store import SQLiteJobStore

RUN_ID = re.compile(r"[0-9a-f]{12}\Z")
ARTIFACTS = frozenset({"input.yaml", "compiled-model.yaml", "circuit.cir", "circuit.csv", "fields.npz", "result.yaml", "run.yaml", "worker.log"})
TERMINAL = frozenset({"success", "error", "cancelled"})


class RficNotFoundError(KeyError):
    """Only deliberate missing run/artifact lookups map to HTTP 404."""


def utc_now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="milliseconds")


class RficService:
    WORKER_MODULE = "metaclaw_solvers.rfic_demo.worker"
    WORKER_TIMEOUT = 30
    HEARTBEAT_SECONDS = 5

    @staticmethod
    def _binding(job):
        return job["input_hash"]

    def __init__(self, root: Path, *, admission_guard=nullcontext):
        self.root = root.resolve()
        self.admission_guard = admission_guard
        self.root.mkdir(parents=True, exist_ok=True)
        self.store = SQLiteJobStore(self.root / "jobs.sqlite3", lease_seconds=60)
        self.lock = threading.RLock()
        self.worker_id = "rfic-" + uuid.uuid4().hex
        self.active: set[str] = set()
        # No automatic replay after restart. Preserved jobs never imply success.
        for stored in self.store.recover():
            if stored.job["status"] in {"queued", "running"}:
                job = dict(stored.job)
                job.update(status="error", phase="Interrupted", error="Runtime restarted before durable completion; rerun explicitly.", updated_at=utc_now())
                self.store.save(job, stored.owner_id, lease_owner=stored.lease_owner)
                self._finalize_manifest(job)
            elif stored.job["status"] in TERMINAL:
                self._finalize_manifest(stored.job)

    def shutdown_activity(self) -> bool:
        """A terminal receipt can still own a worker in its final cleanup."""
        # The app shutdown gate excludes production admission while we read;
        # self.lock can be held by a slow model/campaign description worker.
        return bool(self.active or any(record.job["status"] not in TERMINAL
                                       for record in self.store.recover()))

    def _finalize_manifest(self, job: dict) -> None:
        """Atomically mirror a terminal durable state into its owned YAML record.

        Success calls this under the service lock before publishing the DB
        success. Worker-exit cleanup reasserts cancellation after any late
        calculation-only manifest write. Existing environment/artifacts remain.
        """
        if job["status"] not in TERMINAL:
            return
        directory = self.root / job["id"]
        if directory.is_symlink() or directory.resolve().parent != self.root:
            raise ValueError("Invalid RFIC run directory")
        directory.mkdir(exist_ok=True)
        path = directory / "run.yaml"
        manifest = yaml_io.read_yaml(path, max_bytes=512 * 1024) if path.exists() else {}
        if not isinstance(manifest, dict):
            raise ValueError("Invalid RFIC run manifest")
        public_status = self._public(job)["status"]
        if (manifest.get("status") == public_status and manifest.get("run_id") == job["id"]
                and manifest.get("input_hash") == job.get("input_hash")):
            return
        manifest.update(schema="metahz.rfic-run/v1", run_id=job["id"],
            input_hash=job.get("input_hash"), project_revision=job.get("project_revision"),
            status=public_status, updated_at=job.get("updated_at") or utc_now(),
            admission="Admitted by the parent runtime." if public_status == "succeeded" else "No successful result admitted.")
        if job.get("error"):
            manifest["error"] = job["error"]
        if not manifest.get("created_at") and job.get("created_at"):
            manifest["created_at"] = job["created_at"]
        yaml_io.write_yaml(path, manifest, overwrite=path.exists(), max_bytes=512 * 1024)

    def readiness(self) -> dict:
        try:
            ready = importlib.util.find_spec("metaclaw_solvers.rfic_demo.worker") is not None
        except (ImportError, ModuleNotFoundError):
            ready = False
        return {"ready": ready, "capability": "rfic.demo.linear_ac_dipole", "model_revision": MODEL_REVISION,
                "engine_versions": {"python": platform.python_version(), "numpy": np.__version__},
                "preset": default_project(), "error": None if ready else "This runtime does not include the RFIC worker."}

    def _owned(self, run_id: str, owner: str):
        if not isinstance(run_id, str) or not RUN_ID.fullmatch(run_id):
            raise RficNotFoundError("Unknown RFIC run")
        stored = self.store.get(run_id)
        if stored is None or stored.owner_id != owner:
            raise RficNotFoundError("Unknown RFIC run")
        return stored

    @staticmethod
    def _public(job: dict) -> dict:
        status = {"success": "succeeded", "error": "interrupted" if job.get("phase") == "Interrupted" else "failed"}.get(job["status"], job["status"])
        return {"run_id": job["id"], "status": status, **{key: job.get(key) for key in
            ("input_hash", "project_revision", "created_at", "updated_at", "error")}}

    def list(self, owner: str) -> dict:
        return {"jobs": [self._public(stored.job) for stored in reversed(self.store.recover()) if stored.owner_id == owner][:100]}

    def status(self, run_id: str, owner: str) -> dict:
        return self._public(self._owned(run_id, owner).job)

    def submit(self, value: object, owner: str) -> dict:
        project = validate_project(value)
        with self.admission_guard(), self.lock:
            if self.active:
                raise RuntimeError("An RFIC calculation is already active; wait or cancel it.")
            run_id = uuid.uuid4().hex[:12]
            directory = self.root / run_id
            directory.mkdir()
            stamp = utc_now()
            digest = input_digest(project)
            (directory / "request.yaml").write_text(yaml_io.dumps({"run_id": run_id, "input_hash": digest, "project": project, "created_at": stamp}), encoding="utf-8")
            job = {"id": run_id, "status": "queued", "input_hash": digest, "project_revision": project["revision"], "created_at": stamp, "updated_at": stamp}
            self.store.create(job, owner)
            self.store.allocate_queue_sequence(run_id, owner, max_pending=1)
            self.active.add(run_id)
            threading.Thread(target=self._run, args=(run_id, owner), name=f"rfic-{run_id}", daemon=True).start()
            return self._public(job)

    def cancel(self, run_id: str, owner: str) -> dict:
        with self.lock:
            stored = self._owned(run_id, owner)
            if stored.job["status"] in TERMINAL:
                return self._public(stored.job)
            (self.root / run_id / "cancel.requested").write_text(utc_now(), encoding="utf-8")
            job = dict(stored.job)
            job.update(status="cancelled", updated_at=utc_now(), error="Cancelled by user; no result admitted.")
            self.store.save(job, owner, lease_owner=stored.lease_owner)
            self._finalize_manifest(job)
            return self._public(job)

    def _worker_environment(self):
        env = dict(os.environ)
        python_root = Path(__file__).resolve().parents[1]
        env["PYTHONPATH"] = str(python_root) + os.pathsep + env.get("PYTHONPATH", "")
        env.update(OPENBLAS_NUM_THREADS="1", OMP_NUM_THREADS="1", PYTHONDONTWRITEBYTECODE="1")
        return env

    def _run(self, run_id: str, owner: str) -> None:
        directory = self.root / run_id
        try:
            with self.lock:
                claimed = self.store.claim(run_id, self.worker_id, os.getpid())
                if claimed is None:
                    return
            python_root = Path(__file__).resolve().parents[1]
            env = self._worker_environment()
            with (directory / "worker.log").open("wb") as log:
                with owned_process.popen([sys.executable, "-B", "-m", self.WORKER_MODULE, "--run-dir", str(directory)],
                    cwd=str(python_root.parent), env=env, stdin=subprocess.DEVNULL, stdout=log, stderr=subprocess.STDOUT) as process:
                    deadline = time.monotonic() + self.WORKER_TIMEOUT
                    next_heartbeat = time.monotonic()
                    cancelled_at = None
                    while process.poll() is None:
                        if time.monotonic() >= next_heartbeat:
                            # SQLite owns this atomic lease operation. Do not wait on
                            # a potentially slow model-description service lock.
                            if not self.store.heartbeat(run_id, self.worker_id):
                                process.terminate()
                                raise RuntimeError('RFIC worker lease ended; late output is not admitted.')
                            next_heartbeat = time.monotonic() + self.HEARTBEAT_SECONDS
                        if (directory / "cancel.requested").exists():
                            cancelled_at = cancelled_at or time.monotonic()
                            if time.monotonic() - cancelled_at > 2:
                                process.terminate()
                                break
                        if time.monotonic() > deadline:
                            process.terminate()
                            raise TimeoutError(f"RFIC worker exceeded the {self.WORKER_TIMEOUT}-second calculation limit.")
                        time.sleep(0.05)
                    return_code = process.wait(timeout=5)
            with self.lock:
                stored = self._owned(run_id, owner)
                if stored.job["status"] != "running" or stored.lease_owner != self.worker_id:
                    return
                if return_code != 0:
                    raise RuntimeError("RFIC worker failed; inspect the retained worker.log artifact.")
                self._read_result(run_id, self._binding(stored.job))
                job = dict(stored.job)
                job.update(status="success", updated_at=utc_now())
                self._finalize_manifest(job)
                self.store.save(job, owner, lease_owner=self.worker_id)
        except Exception as exc:
            with self.lock:
                stored = self._owned(run_id, owner)
                if stored.job["status"] not in TERMINAL:
                    job = dict(stored.job)
                    job.update(status="error", error=str(exc), updated_at=utc_now())
                    self.store.save(job, owner, lease_owner=self.worker_id)
        finally:
            with self.lock:
                try:
                    self._finalize_manifest(self._owned(run_id, owner).job)
                finally:
                    self.active.discard(run_id)

    def artifact(self, run_id: str, name: str, owner: str) -> Path:
        self._owned(run_id, owner)
        if name not in ARTIFACTS:
            raise RficNotFoundError("Unknown RFIC artifact")
        path = self.root / run_id / name
        if not path.is_file() or path.is_symlink() or path.resolve().parent != self.root / run_id or path.stat().st_size > 16 * 1024 * 1024:
            raise RficNotFoundError("RFIC artifact is unavailable")
        return path

    def _read_result(self, run_id: str, digest: str) -> dict:
        directory = self.root / run_id

        def bounded_file(name: str, limit: int = 16 * 1024 * 1024) -> Path:
            path = directory / name
            if (directory.is_symlink() or directory.resolve().parent != self.root
                    or path.is_symlink() or not path.is_file()
                    or path.resolve().parent != directory or path.stat().st_size > limit):
                raise ValueError(f"RFIC result artifact is missing or outside its bound: {name}")
            return path

        result = yaml_io.loads(bounded_file("result.yaml", 2 * 1024 * 1024).read_bytes(), max_bytes=2 * 1024 * 1024)
        if not isinstance(result, dict) or result.get("schema") != RESULT_SCHEMA:
            raise ValueError("Unsupported RFIC result schema")
        project = validate_project(result["project"])
        if result["run_id"] != run_id or result["input_hash"] != digest or input_digest(project) != digest:
            raise ValueError("Result input binding mismatch")
        saved_input = validate_project(yaml_io.loads(bounded_file("input.yaml", 128 * 1024).read_bytes(), max_bytes=128 * 1024))
        request = yaml_io.loads(bounded_file("request.yaml", 128 * 1024).read_bytes(), max_bytes=128 * 1024)
        if (saved_input != project or validate_project(request["project"]) != project
                or request.get("run_id") != run_id or request.get("input_hash") != digest):
            raise ValueError("Saved input artifact binding mismatch")
        compiled = yaml_io.loads(bounded_file("compiled-model.yaml", 512 * 1024).read_bytes(), max_bytes=512 * 1024)
        if (compiled.get("run_id") != run_id or compiled.get("input_hash") != digest
                or compiled.get("resolved_physics") != resolved_physics(project)):
            raise ValueError("Compiled model artifact binding mismatch")
        circuit, field = result["circuit"], result["field"]
        for part in (circuit, field, field["driver"]):
            if part["run_id"] != run_id or part["input_hash"] != digest:
                raise ValueError("Circuit-to-field result binding mismatch")
        if field["current_peak_A"] != circuit["selected"]["feed_current_peak_A"] or field["driver"]["current_peak_A"] != field["current_peak_A"]:
            raise ValueError("Field does not use the solved feed current")
        if field["carrier_Hz"] != project["analysis"]["carrier_Hz"] or field["project_revision"] != project["revision"] or field["tilt_deg"] != project["field"]["tilt_deg"]:
            raise ValueError("Field does not match its generating project")
        if (field.get("model") != project["field"]["model"] or field.get("shape") != [129, 129]
                or field.get("order") != "z-major-x-fast"
                or field.get("phasor_convention") != project["analysis"]["phasor_convention"]
                or field.get("effective_length_m") != project["parts"]["ANT1"]["effective_length_m"]
                or field.get("exclusion_radius_m") != project["field"]["exclusion_radius_m"]
                or not isinstance(field.get("default_scale_V_m"), (int, float))
                or not math.isfinite(field["default_scale_V_m"]) or field["default_scale_V_m"] <= 0):
            raise ValueError("Invalid field model or display configuration")
        selected = circuit["selected"]
        sweep = circuit.get("sweep")
        expected_frequencies = sorted(set(np.linspace(2e9, 3e9, 101).tolist()) | {field["carrier_Hz"]})
        if (not isinstance(sweep, list) or [sample.get("frequency_Hz") for sample in sweep] != expected_frequencies
                or selected.get("frequency_Hz") != field["carrier_Hz"]
                or selected != next((sample for sample in sweep if sample.get("frequency_Hz") == field["carrier_Hz"]), None)):
            raise ValueError("Circuit selected sample or sweep binding mismatch")
        if field["driver"].get("kind") != "solved_circuit_feed_current" or field["driver"].get("branch") != "VSENSE":
            raise ValueError("Unsupported field driver")
        artifact_path = bounded_file("fields.npz")
        with zipfile.ZipFile(artifact_path) as archive:
            if sum(entry.file_size for entry in archive.infolist()) > 8 * 1024 * 1024:
                raise ValueError("Field artifact exceeds its expanded bound")
        with np.load(artifact_path, allow_pickle=False) as arrays:
            required = {"x_m", "z_m", "points_m", "E_V_m", "H_A_m", "S_average_W_m2", "valid_mask", "E_rms_V_m", "H_rms_A_m",
                        "run_id", "input_hash", "current_peak_A", "carrier_Hz", "tilt_deg"}
            if set(arrays.files) != required:
                raise ValueError("Field artifact is missing its numerical arrays or run binding")
            provenance = {key: arrays[key] for key in ("run_id", "input_hash", "current_peak_A", "carrier_Hz", "tilt_deg")}
            if any(value.shape != () for value in provenance.values()):
                raise ValueError("Invalid field artifact driver shape")
            current = complex(field["current_peak_A"]["re"], field["current_peak_A"]["im"])
            if (provenance["run_id"].item() != run_id or provenance["input_hash"].item() != digest
                    or provenance["current_peak_A"].item() != current
                    or provenance["carrier_Hz"].item() != field["carrier_Hz"]
                    or provenance["tilt_deg"].item() != field["tilt_deg"]):
                raise ValueError("Numerical field artifact driver binding mismatch")
            electric, magnetic = arrays["E_V_m"], arrays["H_A_m"]
            mask = arrays["valid_mask"]
            if (electric.shape != (129, 129, 3) or magnetic.shape != electric.shape
                    or not np.issubdtype(electric.dtype, np.complexfloating) or not np.issubdtype(magnetic.dtype, np.complexfloating)
                    or mask.shape != (129, 129) or mask.dtype != bool
                    or arrays["x_m"].shape != (129,) or arrays["z_m"].shape != (129,)
                    or arrays["points_m"].shape != (129, 129, 3)
                    or arrays["S_average_W_m2"].shape != (129, 129, 3)
                    or arrays["E_rms_V_m"].shape != (129, 129) or arrays["H_rms_A_m"].shape != (129, 129)):
                raise ValueError("Invalid field artifact shape")
            numerical = required - {"run_id", "input_hash"}
            if not all(np.issubdtype(arrays[key].dtype, np.number) or arrays[key].dtype == bool for key in numerical):
                raise ValueError("Invalid field artifact dtype")
            if not all(np.isfinite(arrays[key]).all() for key in numerical):
                raise ValueError("Nonfinite field artifact")
            axis = np.linspace(-0.4, 0.4, 129)
            x_grid, z_grid = np.meshgrid(axis, axis, indexing="xy")
            points = np.stack((x_grid, np.zeros_like(x_grid), z_grid), axis=-1)
            expected_mask = np.linalg.norm(points, axis=-1) >= field["exclusion_radius_m"]
            if (not np.array_equal(arrays["x_m"], axis) or not np.array_equal(arrays["z_m"], axis)
                    or not np.array_equal(arrays["points_m"], points) or not np.array_equal(mask, expected_mask)):
                raise ValueError("Field coordinates or source exclusion differ from the fixed physical grid")
            if np.any(electric[~mask]) or np.any(magnetic[~mask]):
                raise ValueError("Excluded source samples must not contain field values")
            expected_e_rms = np.linalg.norm(electric, axis=-1) / math.sqrt(2.0)
            expected_h_rms = np.linalg.norm(magnetic, axis=-1) / math.sqrt(2.0)
            expected_flux = 0.5 * np.real(np.cross(electric, np.conjugate(magnetic)))
            if (not np.allclose(arrays["E_rms_V_m"], expected_e_rms, rtol=1e-12, atol=1e-18)
                    or not np.allclose(arrays["H_rms_A_m"], expected_h_rms, rtol=1e-12, atol=1e-20)
                    or not np.allclose(arrays["S_average_W_m2"], expected_flux, rtol=1e-12, atol=1e-20)):
                raise ValueError("Field RMS or Poynting arrays do not match the recorded complex fields")
            field.update(x_m=arrays["x_m"].tolist(), z_m=arrays["z_m"].tolist(),
                ez_real_V_m=electric[...,2].real.ravel().tolist(), ez_imag_V_m=electric[...,2].imag.ravel().tolist(),
                e_rms_V_m=arrays["E_rms_V_m"].ravel().tolist(), h_rms_A_m=arrays["H_rms_A_m"].ravel().tolist(), valid_mask=mask.ravel().tolist())
        return result

    def result(self, run_id: str, owner: str) -> dict:
        with self.lock:
            stored = self._owned(run_id, owner)
            if stored.job["status"] != "success":
                raise RuntimeError("This RFIC run has no admitted successful result.")
            manifest = yaml_io.read_yaml(self.root / run_id / "run.yaml", max_bytes=512 * 1024)
            if (manifest.get("status") != "succeeded" or manifest.get("run_id") != run_id
                    or manifest.get("input_hash") != stored.job["input_hash"]):
                raise ValueError("RFIC run manifest has no bound successful admission")
            return self._read_result(run_id, stored.job["input_hash"])


class RficAmplifierService(RficService):
    """Source-backed native amplifier on the existing owned job lifecycle.

    Description/geometry conversion and numerical work stay in a known worker;
    this compatibility runtime imports only the solver-neutral contract.
    """
    WORKER_MODULE = 'metaclaw_solvers.rfic_amplifier.worker'
    WORKER_TIMEOUT = 900
    DESCRIPTION_SCHEMA = 'metahz.rfic-amplifier-model/v1'
    WORKER_UNAVAILABLE_MESSAGE = ('This runtime does not include the experimental RFIC native worker. '
        'Use the configured source runtime with its separately qualified solver, model and layout dependencies.')

    def _worker_environment(self):
        """Read explicit, non-secret native paths from preserved runtime state.

        No configuration or allocation is created by a readiness request.
        This file contains paths only; arbitrary environment/code injection is
        not accepted, and malformed local configuration fails closed.
        """
        env = super()._worker_environment()
        config_path = self.root / 'native-worker.yaml'
        if config_path.is_symlink():
            raise ValueError('RFIC native-worker configuration must be a regular file')
        if not config_path.exists():
            return env
        if not config_path.is_file():
            raise ValueError('RFIC native-worker configuration must be a regular file')
        config = yaml_io.read_yaml(config_path, max_bytes=16*1024)
        names = {
            'dependencies_root': 'METACLAW_RFIC_DEPENDENCIES',
            'ngspice_executable': 'METACLAW_RFIC_NGSPICE',
            'qualification_root': 'METACLAW_RFIC_QUALIFICATION_ROOT',
            'run_plan': 'METACLAW_RFIC_RUN_PLAN',
            'run_ledger': 'METACLAW_RFIC_RUN_LEDGER',
        }
        if (not isinstance(config, dict) or config.get('schema') != 'metaclaw.rfic-native-worker/1'
                or set(config) - {'schema', *names}
                or not {'qualification_root', 'run_plan', 'run_ledger'} <= set(config)):
            raise ValueError('Invalid RFIC native-worker path configuration')
        for key, variable in names.items():
            if key not in config:
                continue
            value = config[key]
            if not isinstance(value, str) or not value or not Path(value).is_absolute():
                raise ValueError(f'RFIC {key} must be an absolute local path')
            env[variable] = value
        return env

    def __init__(self, root, *, admission_guard=nullcontext):
        self._description_cache = None
        self._description_time = 0.
        self._description_lock = threading.Lock()
        super().__init__(root, admission_guard=admission_guard)

    @staticmethod
    def _binding(job):
        return job['input_id']

    @staticmethod
    def _public(job):
        status = {'success': 'succeeded', 'error': 'interrupted' if job.get('phase') == 'Interrupted' else 'failed'}.get(job['status'], job['status'])
        return {'run_id': job['id'], 'status': status, **{k: job.get(k) for k in
            ('input_id', 'project_revision', 'created_at', 'updated_at', 'error')}}

    def _finalize_manifest(self, job):
        if job['status'] not in TERMINAL:
            return
        directory = self.root / job['id']
        if directory.is_symlink() or directory.resolve().parent != self.root:
            raise ValueError('Invalid amplifier run directory')
        directory.mkdir(exist_ok=True)
        path = directory / 'run.yaml'
        manifest = yaml_io.read_yaml(path, max_bytes=512*1024) if path.exists() else {}
        if not isinstance(manifest, dict):
            raise ValueError('Invalid amplifier run manifest')
        manifest.update(schema='metahz.rfic-amplifier-run/v1', run_id=job['id'],
            input_id=job.get('input_id'), project_revision=job.get('project_revision'),
            status=self._public(job)['status'], created_at=job.get('created_at'),
            updated_at=job.get('updated_at') or utc_now(),
            admission='Parent runtime admitted native artifacts.' if job['status'] == 'success' else 'No successful result admitted.')
        if job.get('error'):
            manifest['error'] = job['error']
        yaml_io.write_yaml(path, manifest, overwrite=path.exists(), max_bytes=512*1024)

    def _describe_worker(self, project=None, *, candidate=False):
        try:
            available = importlib.util.find_spec(self.WORKER_MODULE) is not None
        except (ImportError, ModuleNotFoundError):
            available = False
        if not available:
            raise RuntimeError(self.WORKER_UNAVAILABLE_MESSAGE)
        python_root = Path(__file__).resolve().parents[1]
        env = self._worker_environment()
        with tempfile.TemporaryDirectory(prefix='model-', dir=self.root) as temporary:
            directory = Path(temporary)
            output = directory / 'model.yaml'
            args = [sys.executable, '-B', '-m', self.WORKER_MODULE, '--candidate' if candidate else '--describe', '--output', str(output)]
            if project is not None:
                yaml_io.write_yaml(directory/'project.yaml', project)
                args += ['--project', str(directory/'project.yaml')]
            with (directory/'describe.log').open('wb') as log:
                with owned_process.popen(args, cwd=str(python_root.parent), env=env,
                        stdin=subprocess.DEVNULL, stdout=log, stderr=subprocess.STDOUT) as process:
                    try:
                        code = process.wait(timeout=45)
                    except subprocess.TimeoutExpired:
                        process.terminate()
                        raise RuntimeError('Amplifier source/layout description exceeded 45 seconds')
            if code or not output.is_file():
                detail = (directory/'describe.log').read_text(encoding='utf-8', errors='replace')[-4000:]
                raise RuntimeError('Amplifier source/model unavailable: '+detail)
            model = yaml_io.read_yaml(output, max_bytes=16*1024*1024)
            expected_schema = 'metahz.rfic-amplifier-layout/v1' if candidate else self.DESCRIPTION_SCHEMA
            if model.get('schema') != expected_schema:
                raise ValueError('Invalid amplifier model description')
            return model

    def candidate(self):
        """A separate read-only generated layout, never a native result or input replacement."""
        with self._description_lock:
            return self._describe_worker(candidate=True)

    def _field_evidence_present(self):
        """Whether the operator's qualification root holds a field-overlay record.

        Only presence is read here. The worker alone decides what the record
        admits; with no record, field readiness cannot depend on circuit settings.
        """
        root = self._worker_environment().get('METACLAW_RFIC_QUALIFICATION_ROOT')
        return bool(root) and (Path(root)/'field-overlay'/'manifest.yaml').is_file()

    @staticmethod
    def _circuit_settings(project):
        return (project['parameters'], project['source'],
                {key: value for key, value in project['analysis'].items() if key != 'kind'})

    def model(self, project=None):
        from metaclaw_core.rfic_amplifier_contract import validate_project as validate_amplifier
        # A native description may take tens of seconds. Keep the job/lease
        # lock available to status, cancellation, and worker completion.
        with self._description_lock:
            if self._description_cache is None or time.monotonic()-self._description_time > 10:
                self._description_cache = self._describe_worker()
                self._description_time = time.monotonic()
            reference = self._description_cache
            if project is None:
                return reference
            if (isinstance(project, dict) and isinstance(project.get('layout_revision'), str)
                    and project['layout_revision'] != reference['project'].get('layout_revision')):
                # A saved draft may name the other offered die (the source core
                # while field evidence makes the routed die the default, or the
                # reverse). The worker validates it against the die it names and
                # refuses an unknown one; the cached default die cannot.
                return self._describe_worker(project)
            project = validate_amplifier(project, reference)
            if project['physical_parameters'] != reference['project']['physical_parameters']:
                return self._describe_worker(project)
            if self._circuit_settings(project) != self._circuit_settings(reference['project']):
                # Field readiness and its artifact are bound to exact bias,
                # drive, temperature and frequency: ask the worker for these.
                if self._field_evidence_present():
                    return self._describe_worker(project)
                # No field record: nothing in the description depends on these.
                return {**{key: value for key, value in reference.items() if key != 'field_overlay'}, 'project': project}
            return {**reference, 'project': project}

    def readiness(self):
        try:
            model = self.model()
            capabilities = model['capabilities']
            solver = model.get('solver', {})
            ready = capabilities['dc_ac']['ready']
            return dict(ready=ready, capability='rfic.amplifier.sg13g2',
                engine_versions=solver, capabilities=capabilities, preset=model['project'],
                admitted_settings=model['admitted_settings'], limitations=model.get('limitations', []),
                error=None if ready else capabilities['dc_ac'].get('reason'))
        except (OSError, ValueError, RuntimeError, ImportError) as exc:
            return dict(ready=False, capability='rfic.amplifier.sg13g2',
                engine_versions={}, capabilities={k: {'ready': False, 'reason': str(exc)} for k in ('dc_ac','nonlinear','passive_em','fields')},
                preset=None, admitted_settings={}, limitations=[str(exc)], error=str(exc))

    def submit(self, value, owner):
        from metaclaw_core.rfic_amplifier_contract import validate_project as validate_amplifier
        reference = self.model()
        if (isinstance(value, dict) and isinstance(value.get('layout_revision'), str)
                and value['layout_revision'] != reference['project'].get('layout_revision')):
            # The other offered die: its own worker description is the reference.
            reference = self.model(value)
        project = validate_amplifier(value, reference)
        capability = reference['capabilities'][project['analysis']['kind']]
        if not capability['ready']:
            raise RuntimeError(capability.get('reason') or 'Native analysis is unavailable')
        with self.admission_guard(), self.lock:
            if self.active:
                raise RuntimeError('An amplifier calculation is active; wait or cancel it')
            run_id = uuid.uuid4().hex[:12]
            input_id = uuid.uuid4().hex[:12]
            directory = self.root/run_id
            directory.mkdir()
            stamp = utc_now()
            request = dict(run_id=run_id, input_id=input_id, project=project, created_at=stamp)
            yaml_io.write_yaml(directory/'request.yaml', request)
            yaml_io.write_yaml(directory/'input.yaml', project)
            job = dict(id=run_id, input_id=input_id, project_revision=project['revision'], status='queued',created_at=stamp,updated_at=stamp)
            self.store.create(job, owner)
            self.store.allocate_queue_sequence(run_id, owner, max_pending=1)
            self.active.add(run_id)
            threading.Thread(target=self._run, args=(run_id,owner), name=f'rfic-amplifier-{run_id}', daemon=True).start()
            return self._public(job)

    def _bounded(self, run_id, name, limit=16*1024*1024):
        directory = self.root/run_id
        path = directory/name
        if (not RUN_ID.fullmatch(run_id) or directory.is_symlink() or directory.resolve().parent != self.root
                or not re.fullmatch(r'[A-Za-z0-9][A-Za-z0-9_.-]{0,127}', name)
                or path.is_symlink() or not path.is_file() or path.resolve().parent != directory
                or path.stat().st_size > limit):
            raise ValueError('Amplifier artifact missing or outside its allowed bounds')
        return path

    def _read_result(self, run_id, input_id):
        from metaclaw_core.rfic_amplifier_contract import validate_result
        request = yaml_io.read_yaml(self._bounded(run_id,'request.yaml',128*1024))
        project = yaml_io.read_yaml(self._bounded(run_id,'input.yaml',128*1024))
        if request.get('project') != project or request.get('run_id') != run_id or request.get('input_id') != input_id:
            raise ValueError('Amplifier immutable input binding mismatch')
        result = yaml_io.read_yaml(self._bounded(run_id,'result.yaml'))
        validate_result(result,project,run_id,input_id)
        artifacts = result.get('artifacts',{})
        if not isinstance(artifacts,dict) or not artifacts:
            raise ValueError('Missing native amplifier artifacts')
        for name, description in artifacts.items():
            artifact = self._bounded(run_id,name,128*1024*1024)
            if description.get('path') != name or artifact.stat().st_size != description.get('bytes'):
                raise ValueError('Amplifier artifact metadata mismatch')
        return result

    def artifact(self, run_id, name, owner):
        stored = self._owned(run_id,owner)
        if name not in ('input.yaml','run.yaml','worker.log'):
            if stored.job['status'] != 'success':
                raise RficNotFoundError('Unknown RFIC artifact')
            result = self._read_result(run_id,stored.job['input_id'])
            if name not in result['artifacts'] and name != 'result.yaml':
                raise RficNotFoundError('Unknown RFIC artifact')
        return self._bounded(run_id,name,128*1024*1024)

    def result(self,run_id,owner):
        with self.lock:
            stored = self._owned(run_id,owner)
            if stored.job['status'] != 'success':
                raise RuntimeError('This amplifier run has no admitted successful result')
            manifest = yaml_io.read_yaml(self._bounded(run_id,'run.yaml',512*1024))
            if manifest.get('status') != 'succeeded' or manifest.get('input_id') != stored.job['input_id']:
                raise ValueError('Amplifier run manifest has no bound successful admission')
            return self._read_result(run_id,stored.job['input_id'])
