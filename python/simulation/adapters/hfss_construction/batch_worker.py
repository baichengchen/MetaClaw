"""Hash-bound, supervised PyAEDT construction batches; importing never launches AEDT.

Stage this package and a tiny entrypoint under ``run_root/runtime``. The manifest
binds every staged byte and the entrypoint's hash is the license runner binding.
Completed item evidence lives beside its AEDT file; the root report stays compact.
"""
from __future__ import annotations

from contextlib import contextmanager
from datetime import datetime, timezone
import faulthandler
import hashlib
import importlib.metadata
import importlib.util
import os
from pathlib import Path, PurePosixPath
import shutil
import socket
import stat
import sys
import time
import traceback
import uuid

from . import data_protocol

AEDT_EXE = Path(r"C:\Program Files\AnsysEM\v242\Win64\ansysedt.exe")
AEDT_SHA256 = "f00687e00a7e6b7518bba2a23af542d509709839f1dbb1d80cbec95dd6731199"
TARGET_SECONDS = 60
WARM_MANIFEST_SCHEMA = "metaclaw.hfss_warm_input_manifest/1"


class EvidenceWriteError(OSError):
    """Evidence storage failed; this is not a source/model construction failure."""


def sha(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def read_data(path):
    with Path(path).open("rb") as stream:
        return data_protocol.loads(stream.read(data_protocol.MAX_BYTES + 1))


def retained_path(path):
    """Read-only history selector; an existing YAML record never falls back."""
    path = Path(path)
    try:
        path.lstat()
    except FileNotFoundError:
        return path.with_suffix('.json')
    return path


def plain_evidence(value):
    """Preserve native container values without serializing opaque AEDT objects.

    PyAEDT returns list subclasses such as AedtBlockObj for saved setup data.
    The strict evidence writer accepts plain containers; coercing only those
    containers keeps its rejection of unsupported leaf objects intact.
    """
    if isinstance(value, dict):
        return {key: plain_evidence(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [plain_evidence(item) for item in value]
    return value


def atomic_yaml(path, value, *, timeout=2.0):
    """Replace one report, tolerating short Windows reader-handle contention."""
    path = data_protocol.require_yaml_path(path)
    temporary = path.with_name(path.name + "." + uuid.uuid4().hex + ".writing")
    payload = data_protocol.document_bytes(plain_evidence(value))
    try:
        with temporary.open("xb") as stream:
            stream.write(payload)
            stream.flush()
            os.fsync(stream.fileno())
        deadline, delay = time.monotonic() + timeout, 0.01
        while True:
            try:
                os.replace(temporary, path)
                return hashlib.sha256(payload).hexdigest()
            except PermissionError:
                remaining = deadline - time.monotonic()
                if remaining <= 0:
                    raise
                time.sleep(min(delay, remaining))
                delay = min(delay * 2, 0.1)
    except OSError as error:
        raise EvidenceWriteError(f"Could not retain evidence at {path}: {error}") from error
    finally:
        if temporary.exists():
            try:
                temporary.unlink()
            except OSError:
                pass


def no_reparse(path):
    """Reject symlinks/junctions in every existing component, including ancestors."""
    path = Path(path).absolute()
    for component in (path, *path.parents):
        try:
            info = component.lstat()
        except FileNotFoundError:
            continue
        if stat.S_ISLNK(info.st_mode) or getattr(info, "st_file_attributes", 0) & stat.FILE_ATTRIBUTE_REPARSE_POINT:
            raise ValueError(f"Reparse path is not allowed: {component}")
    return path


def contained(root, relative, *, must_exist=True):
    if not isinstance(relative, str) or not relative or "\\" in relative or ":" in relative:
        raise ValueError("Bound paths must be canonical relative paths using forward slashes")
    parts = relative.split("/")
    if any(part in {"", ".", ".."} for part in parts) or PurePosixPath(relative).is_absolute():
        raise ValueError("Bound path escapes or is not canonical")
    root = no_reparse(root).resolve(strict=True)
    path = no_reparse(root.joinpath(*parts)).resolve(strict=must_exist)
    if not path.is_relative_to(root) or path == root:
        raise ValueError("Bound path escapes its root")
    return path


def _preflight_progress(callback, *, scope, stage, completed, total, member, content_verified):
    """Report completed work only; optional caller owns durable supervision."""
    if callback is None:
        return
    if not callable(callback):
        raise ValueError('Preflight progress callback must be callable')
    record = {'schema': 'metaclaw.hfss-preflight-progress/1', 'scope': str(scope),
              'stage': stage, 'completed': completed, 'total': total,
              'member': member, 'content_verified': content_verified,
              'native_launched': False}
    if callback(record) is not True:
        raise EvidenceWriteError('Preflight progress was not acknowledged by its supervisor')


def validate_inputs(run_root, *, verify_files=True, progress=None):
    """Pure filesystem admission, before importing PyAEDT or starting a process."""
    root = no_reparse(run_root).resolve(strict=True)
    runtime = contained(root, "runtime")
    manifest_path = contained(runtime, "input-manifest.yaml")
    manifest = read_data(manifest_path)
    if manifest.get("schema") != "metaclaw.hfss_bound_input_manifest/3.0" or manifest.get("encoding") != data_protocol.ENCODING:
        raise ValueError("Fresh YAML generation 3 runtime required; retained snapshots are read-only")
    files = manifest.get("files")
    if not isinstance(files, dict) or not files:
        raise ValueError("Manifest needs an exact staged file hash map")
    paths, seen = {}, set()
    for index, (relative, digest) in enumerate(files.items()):
        path = contained(runtime, relative)
        key = str(path).casefold()
        if key in seen or not path.is_file() or not isinstance(digest, str) or len(digest) != 64:
            raise ValueError("Invalid or duplicate bound staged file")
        int(digest, 16)
        seen.add(key)
        if verify_files and sha(path) != digest:
            raise RuntimeError("Bound runtime or input changed: " + relative)
        paths[relative] = path
        _preflight_progress(progress, scope=runtime, stage='manifest_members', completed=index+1,
            total=len(files), member=relative, content_verified=verify_files is True)
    entry = manifest.get("entrypoint")
    if entry not in paths or paths[entry].suffix != ".py":
        raise ValueError("Manifest entrypoint must be a bound Python source file")
    if "jobs.yaml" not in paths:
        raise ValueError("Job roster is not manifest-bound")
    jobs = read_data(paths["jobs.yaml"])
    if not isinstance(jobs, list) or not jobs:
        raise ValueError("An explicit nonempty job roster is required")
    identities, output_dirs = set(), set()
    for index, job in enumerate(jobs):
        identity = job.get("source_identity")
        if not isinstance(identity, str) or not identity or identity in identities:
            raise ValueError("Job source identities must be unique")
        identities.add(identity)
        relative = job.get("input")
        if relative not in paths or job.get("sha256") != files[relative]:
            raise ValueError("Every selected input must match its manifest hash")
        source = paths[relative]
        output = contained(root, job.get("output"), must_exist=False)
        output_parts = PurePosixPath(job["output"]).parts
        if len(output_parts) != 3 or output_parts[0] != "outputs" or output.suffix.casefold() != ".aedt":
            raise ValueError("Each output must be outputs/<unique-job>/model.aedt")
        key = str(output.parent).casefold()
        if key in output_dirs or output.exists():
            raise ValueError("Each job requires a fresh, distinct output directory")
        output_dirs.add(key)
        simir = read_data(source)
        for node in simir.get("nodes", []):
            geometry = node.get("geometry", {})
            if geometry.get("kind") == "imported_asset":
                asset = contained(source.parent, geometry.get("asset", {}).get("path"))
                rel = asset.relative_to(runtime).as_posix()
                if rel not in paths:
                    raise ValueError("Imported CAD asset is outside the bound input file roster")
        _preflight_progress(progress, scope=runtime, stage='source_jobs', completed=index+1,
            total=len(jobs), member=relative, content_verified=verify_files is True)
    from .native_validation import selected_policy
    policy = selected_policy(manifest, paths, read_data)
    from .readiness_v252 import selected_runtime_version
    runtime_version = selected_runtime_version(manifest, paths, read_data)
    return {"root": root, "runtime": runtime, "manifest": manifest, "manifest_path": manifest_path,
            "paths": paths, "jobs": jobs, "entrypoint": paths[entry], "entrypoint_sha256": files[entry],
            "native_validation_policy": policy, "runtime_version": runtime_version}


def validate_warm_inputs(run_root, code_identity):
    """Admit a warm run root: bound inputs only, bound to the host's startup code.

    SKL-002 owner decision 56 (2026-12-02): a warm export carries no code
    snapshot, so nothing here hashes construction modules. The run names the
    code identity its warm host recorded at startup; the host checks it.
    """
    root = no_reparse(run_root).resolve(strict=True)
    runtime = contained(root, "runtime")
    manifest_path = contained(runtime, "warm-input-manifest.yaml")
    manifest = read_data(manifest_path)
    if (manifest.get("schema") != WARM_MANIFEST_SCHEMA or manifest.get("encoding") != data_protocol.ENCODING
            or manifest.get("preparation_only") is not True):
        raise ValueError("Warm runtime manifest required")
    if "runtime_version" in manifest or "finite_reference" in manifest or manifest.get("require_native_validation"):
        raise ValueError("Warm runs are AEDT 2024 R2 preparation only")
    bound = manifest.get("code_identity_sha256")
    if not isinstance(bound, str) or bound != code_identity["sha256"]:
        raise RuntimeError("Warm run is bound to different host code")
    files = manifest.get("files")
    if not isinstance(files, dict) or not files:
        raise ValueError("Manifest needs an exact staged file hash map")
    paths, seen = {}, set()
    for relative, digest in files.items():
        if (not isinstance(relative, str) or relative.endswith(".py")
                or relative.startswith(("hfss_construction/", "metaclaw_core/", "hfss/"))):
            raise ValueError("Warm runs carry no code snapshot")
        path = contained(runtime, relative)
        key = str(path).casefold()
        if key in seen or not path.is_file() or not isinstance(digest, str) or len(digest) != 64:
            raise ValueError("Invalid or duplicate bound staged file")
        int(digest, 16)
        seen.add(key)
        if sha(path) != digest:
            raise RuntimeError("Bound runtime or input changed: " + relative)
        paths[relative] = path
    if "jobs.yaml" not in paths:
        raise ValueError("Job roster is not manifest-bound")
    jobs = read_data(paths["jobs.yaml"])
    if not isinstance(jobs, list) or len(jobs) != 1:
        raise ValueError("Warm runs bind exactly one job")
    for job in jobs:
        identity = job.get("source_identity")
        if not isinstance(identity, str) or not identity:
            raise ValueError("Job source identities must be unique")
        relative = job.get("input")
        if relative not in paths or job.get("sha256") != files[relative]:
            raise ValueError("Every selected input must match its manifest hash")
        source = paths[relative]
        output = contained(root, job.get("output"), must_exist=False)
        output_parts = PurePosixPath(job["output"]).parts
        if len(output_parts) != 3 or output_parts[0] != "outputs" or output.suffix.casefold() != ".aedt":
            raise ValueError("Each output must be outputs/<unique-job>/model.aedt")
        if output.exists():
            raise ValueError("Each job requires a fresh, distinct output directory")
        simir = read_data(source)
        for node in simir.get("nodes", []):
            geometry = node.get("geometry", {})
            if geometry.get("kind") == "imported_asset":
                asset = contained(source.parent, geometry.get("asset", {}).get("path"))
                if asset.relative_to(runtime).as_posix() not in paths:
                    raise ValueError("Imported CAD asset is outside the bound input file roster")
    return {"root": root, "runtime": runtime, "manifest": manifest, "manifest_path": manifest_path,
            "paths": paths, "jobs": jobs, "entrypoint": None, "entrypoint_sha256": bound,
            "native_validation_policy": None, "runtime_version": "2024.2", "code_identity_sha256": bound}


def validate_license(config, *, now=None):
    evidence = read_data(contained(config["root"], "license.yaml"))
    binding = evidence.get("run_binding", {})
    if (evidence.get("schema") != "metaclaw.hfss_v242_powershell_license_gate/2.0"
            or evidence.get("encoding") != data_protocol.ENCODING
            or evidence.get("success") is not True or binding.get("run_id") != config["root"].name):
        raise RuntimeError("Fresh positive run-bound license evidence missing")
    if binding.get("input_sha256") != sha(config["manifest_path"]) or binding.get("runner_sha256") != config["entrypoint_sha256"]:
        raise RuntimeError("License input/entrypoint binding mismatch")
    deadline = datetime.fromisoformat(evidence["launch_before_utc"].replace("Z", "+00:00"))
    if deadline.tzinfo is None or (now or datetime.now(timezone.utc)) >= deadline:
        raise RuntimeError("License evidence expired")
    return evidence


def read_bound_job(config, job):
    source = contained(config["runtime"], job["input"])
    if sha(source) != job["sha256"]:
        raise RuntimeError("Selected working input changed")
    simir = read_data(source)
    for node in simir.get("nodes", []):
        geometry = node.get("geometry", {})
        if geometry.get("kind") == "imported_asset":
            asset = contained(source.parent, geometry.get("asset", {}).get("path"))
            relative = asset.relative_to(config["runtime"]).as_posix()
            if relative not in config["paths"] or sha(asset) != config["manifest"]["files"][relative]:
                raise RuntimeError("Bound CAD asset changed before its construction job")
    return source, simir


def verify_module_bindings(config):
    package = Path(__file__).resolve().parent
    for path in package.glob("*.py"):
        if not path.is_relative_to(config["runtime"]):
            raise RuntimeError("Construction modules must run from the staged bound runtime")
        relative = path.relative_to(config["runtime"]).as_posix()
        if relative not in config["paths"] or sha(path) != config["manifest"]["files"][relative]:
            raise RuntimeError("Construction source module is not manifest-bound")


def load_bound_helper(config):
    name = config["manifest"].get("helper", "current-production-runner.py")
    if name not in config["paths"]:
        raise ValueError("Construction helper must be manifest-bound")
    spec = importlib.util.spec_from_file_location("metaclaw_bound_construction_helpers", config["paths"][name])
    helper = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(helper)
    helper.__source_sha256__ = config["manifest"]["files"][name]
    return helper


class StopRequested(RuntimeError):
    pass


def infrastructure_error(error):
    """Find coordination/storage errors wrapped by the geometry workflow."""
    seen = set()
    while error is not None and id(error) not in seen:
        seen.add(id(error))
        if isinstance(error, (EvidenceWriteError, StopRequested)):
            return error
        error = error.__cause__ or error.__context__
    return None


class Journal:
    def __init__(self, config):
        self.root, self.item, self.item_index = config["root"], None, None
        if (self.root / "native-report.yaml").exists() or (self.root / "completion.yaml").exists():
            raise FileExistsError("Batch evidence already exists; stage a fresh run for pending jobs")
        self.report = {"schema": "metaclaw.construction-pyaedt-save-reopen/3.0", "encoding": data_protocol.ENCODING, "run_id": self.root.name,
                       "status": "starting", "phase": "admission", "phase_sequence": 0, "jobs": [],
                       "counts": {"total": len(config["jobs"]), "completed": 0, "failed": 0, "interrupted": 0, "pending": len(config["jobs"])},
                       "input_sha256": sha(config["manifest_path"]), "runner_sha256": config["entrypoint_sha256"],
                       "solve_performed": False, "release": None, "current_job": None}

    def retain(self):
        self.report["updated_utc"] = datetime.now(timezone.utc).isoformat()
        atomic_yaml(self.root / "native-report.yaml", self.report)

    def stage(self, phase):
        if (self.root / "STOP").exists():
            raise StopRequested("Coordinator stop requested")
        self.report.update(phase=phase, phase_sequence=self.report["phase_sequence"] + 1)
        if self.item is not None:
            self.item["stage"] = phase
            self.report["current_job"] = {"index": self.item_index, "source_identity": self.item["source_identity"], "stage": phase}
        self.retain()

    def begin(self, job, index):
        self.item_index = index
        self.item = {"schema": "metaclaw.construction-native-item/3", "encoding": data_protocol.ENCODING,
                     "source_identity": job["source_identity"], "pilot_id": job.get("pilot_id"),
                     "status": "building", "input": job["input"], "output": job["output"],
                     "input_sha256": job["sha256"], "target_seconds": TARGET_SECONDS}
        self.report["jobs"].append({key: self.item[key] for key in ("schema", "encoding", "source_identity", "pilot_id", "status", "input", "output", "input_sha256")})
        return self.item

    def finish(self):
        try:
            self._finish_item()
        except EvidenceWriteError as error:
            # If item is already None, both the full item and its completion
            # journal were committed; only root-summary publication failed.
            if self.item is not None:
                self.item.update(status_before_evidence_failure=self.item["status"],
                                 status="interrupted_evidence_error", evidence_error=str(error))
                self.report["jobs"][-1].update(status="interrupted_evidence_error", evidence_error=str(error))
                self.report["counts"]["interrupted"] += 1
                self.report["counts"]["pending"] -= 1
                self.item, self.report["current_job"] = None, None
            raise

    def _finish_item(self):
        item = self.item
        path = contained(self.root, item["output"], must_exist=False).parent / "job-report.yaml"
        digest = atomic_yaml(path, item)
        summary = {key: item[key] for key in ("schema", "encoding", "source_identity", "pilot_id", "status", "input", "output", "input_sha256", "elapsed_seconds", "target_seconds", "performance_target_met_before_independent_audit")}
        for key in ("output_sha256", "output_bytes", "error"):
            if key in item:
                summary[key] = item[key]
        summary.update(report_path=path.relative_to(self.root).as_posix(), report_sha256=digest)
        try:
            with (self.root / "completion.yaml").open("ab") as stream:
                stream.write(b"---\n" + data_protocol.document_bytes(summary) + b"...\n")
                stream.flush()
                os.fsync(stream.fileno())
        except OSError as error:
            raise EvidenceWriteError("Could not append batch completion evidence") from error
        self.report["jobs"][-1] = summary
        counts = self.report["counts"]
        category = "completed" if item["status"] == "built_saved_reopened" else "failed" if item["status"] == "failed_needs_review" else "interrupted"
        counts[category] += 1
        counts["pending"] -= 1
        self.item, self.report["current_job"] = None, None
        self.retain()


def native_readback(project):
    result = {"project_name": project.GetName(), "project_variables": {n: project.GetVariableValue(n) for n in project.GetVariables()}, "designs": []}
    for design in project.GetDesigns():
        editor = design.SetActiveEditor("3D Modeler")
        data = {"name": design.GetName(), "type": design.GetDesignType(), "solution_type": design.GetSolutionType(),
                "variables": {n: design.GetVariableValue(n) for n in design.GetVariables()}, "units": editor.GetModelUnits(),
                "bounds": list(editor.GetModelBoundingBox()), "objects_by_group": {g: list(editor.GetObjectsInGroup(g)) for g in ("Solids", "Sheets", "Lines", "Unclassified")}, "objects": {}}
        for group, names in data["objects_by_group"].items():
            for name in names:
                obj = {"group": group, "bounds": list(editor.GetObjectBoundingBox(name))}
                properties = list(editor.GetProperties("Geometry3DAttributeTab", name))
                for native, field in (("Material", "material"), ("Solve Inside", "solve_inside")):
                    if native in properties:
                        obj[field] = editor.GetPropertyValue("Geometry3DAttributeTab", name, native)
                data["objects"][name] = obj
        boundaries, analysis = design.GetModule("BoundarySetup"), design.GetModule("AnalysisSetup")
        data.update(boundaries=list(boundaries.GetBoundaries()), excitations=list(boundaries.GetExcitations()), setups=list(analysis.GetSetups()))
        data["sweeps"] = {name: list(analysis.GetSweeps(name)) for name in data["setups"]}
        result["designs"].append(data)
    return result


def owned_process(psutil, lease):
    process = psutil.Process(lease["pid"])
    if process.create_time() != lease["creation_time"] or Path(process.exe()).resolve() != Path(lease["executable"]).resolve():
        raise RuntimeError("Owned Desktop process identity changed")
    return process


def close_project(desktop, name):
    desktop.odesktop.CloseProject(name)
    if name in list(desktop.odesktop.GetProjectList()):
        raise RuntimeError("Native project remained open after CloseProject")


def _bind_blank_design(desktop, hfss_factory, path, *, version, opened_name=None):
    before_wrapper = time.perf_counter()
    # An unspecified new project uses AEDT's global/default project directory.
    # Bind cold creation to this owned run's explicit fresh project path.
    seed = hfss_factory(version=version, project=opened_name or str(path), design="Model", solution_type="DrivenModal", non_graphical=True,
                        new_desktop=False, close_on_exit=False, machine="127.0.0.1", port=desktop.port, aedt_process_id=desktop.aedt_process_id)
    if seed.desktop_class.aedt_process_id != desktop.aedt_process_id or seed.desktop_class.port != desktop.port:
        raise RuntimeError("Template wrapper attached to another Desktop")
    native_path=Path(seed.oproject.GetPath())/(seed.oproject.GetName()+".aedt")
    if native_path.resolve()!=path.resolve():
        raise RuntimeError("Template project escaped its explicit owned path")
    wrapper_seconds = time.perf_counter() - before_wrapper
    blank = native_readback(seed.oproject)
    if blank["project_variables"] or len(blank["designs"]) != 1 or any(d[key] for d in blank["designs"] for key in ("objects", "variables", "boundaries", "excitations", "setups")):
        raise RuntimeError("Native template is not one empty design")
    return seed, blank, wrapper_seconds


def prepare_template(config, desktop, hfss_factory, journal, *, version='2024.2'):
    journal.stage("prepare_reusable_template")
    started = time.perf_counter()
    directory = config["root"] / "templates"
    no_reparse(directory)
    directory.mkdir(exist_ok=False)
    template = directory / "empty-modal.aedt"
    source = config["paths"].get("templates/empty-modal.aedt")
    name = None
    if source:
        shutil.copyfile(source, template)
        if sha(source) != sha(template):
            raise RuntimeError("Persisted template copy changed")
        opened = desktop.odesktop.OpenProject(str(template))
        if not opened:
            raise RuntimeError("Persisted native template did not open")
        name = opened.GetName()
    seed, blank, wrapper_seconds = _bind_blank_design(desktop, hfss_factory, template,
                                                      version=version, opened_name=name)
    if not source and seed.save_project(str(template)) is not True:
        raise RuntimeError("Native empty template save failed")
    close_project(desktop, seed.oproject.GetName())
    digest = sha(template)
    journal.report["reusable_template"] = {"path": str(template), "sha256": digest, "blank_readback": blank,
        "persisted_template_reused": bool(source), "native_design_insert_performed": not bool(source),
        "template_wrapper_bind_seconds": wrapper_seconds if source else 0.0, "cold_insert_seconds": 0.0 if source else wrapper_seconds,
        "preparation_seconds": time.perf_counter() - started}
    journal.retain()
    return template, digest


def _prepare_single_working_design(config, desktop, hfss_factory, journal, helper, *, version):
    if (version != '2024.2' or config["manifest"].get("preparation_only") is not True
            or len(config["jobs"]) != 1 or "templates/empty-modal.aedt" in config["paths"]
            or config["native_validation_policy"] is not None or config["manifest"].get("profile", False)):
        return None
    job, = config["jobs"]
    _, simir = read_bound_job(config, job)
    if helper.hfss_project_solution_type(simir) != "Modal":
        return None

    journal.stage("prepare_single_working_design")
    started = time.perf_counter()
    output = contained(config["root"], job["output"], must_exist=False)
    output.parent.mkdir(parents=True, exist_ok=True)
    working = no_reparse(output.parent / "seed.aedt")
    if working.exists() or working == output:
        raise FileExistsError("The working AEDT project needs a fresh path distinct from the output")
    hfss, blank, wrapper_seconds = _bind_blank_design(desktop, hfss_factory, working, version=version)
    design, = blank["designs"]
    if (design["name"], design["type"], design["solution_type"]) != ("Model", "HFSS", "HFSS Modal Network"):
        raise RuntimeError("The new working design did not read back as the owned blank HFSS Modal Model")
    journal.report["single_working_design"] = {
        "path": str(working), "blank_readback": blank,
        "native_design_insert_performed": True, "cold_insert_seconds": wrapper_seconds,
        "preparation_seconds": time.perf_counter() - started,
    }
    journal.retain()
    return hfss


@contextmanager
def profile(enabled, output):
    if not enabled:
        yield
        return
    import cProfile
    profiler = cProfile.Profile()
    profiler.enable()
    try:
        yield
    finally:
        profiler.disable()
        profiler.dump_stats(str(output))


def run(run_root, *, runtime_version='2024.2', finite_reference=False, warm=None):
    """Execute an explicitly staged/license-bound batch. Never called on import."""
    if warm is not None and (finite_reference is not False or runtime_version != '2024.2'):
        raise ValueError("Warm Desktop route is v242 preparation only")
    if warm is not None:
        # SKL-002 owner decision 56: no per-export code snapshot; bind to the
        # code identity the warm host recorded at startup.
        config = validate_warm_inputs(run_root, warm.code_identity)
        warm.verify_code()
    else:
        config = validate_inputs(run_root)
        verify_module_bindings(config)
    from . import finite_dielectric_solve
    reference_request = finite_dielectric_solve.validate_mode(config, finite_reference)
    if reference_request is not None:
        from .finite_dielectric_resources import admit as reference_admit
        from .finite_dielectric_resources import require_job_proof
        native_job_proof=require_job_proof(config)
        if native_job_proof is not None:
            atomic_yaml(config['root']/'worker-job-proof.yaml',native_job_proof)
        atomic_yaml(config['root']/'worker-resource-admission.yaml',reference_admit(config))
        for bound_job in config['jobs']:
            _, reference_source = read_bound_job(config, bound_job)
            finite_dielectric_solve.validate_source(reference_source, reference_request)
    if runtime_version != config['runtime_version']:
        raise ValueError('Requested construction runtime differs from its bound explicit profile')
    executable = AEDT_EXE
    if warm is not None:
        if read_data(Path(warm.license_receipt)).get("success") is not True:
            raise RuntimeError("Warm host licence receipt is not accepted")
    elif runtime_version == '2025.2':
        from .readiness_v252 import require_checkout
        identity = require_checkout(config)
        executable = Path(identity['executable'])
    else:
        validate_license(config)
    if sys.version_info[:3] != (3, 11, 7) or importlib.metadata.version("pyaedt") != "1.0.1":
        raise RuntimeError("Configured CPython/PyAEDT runtime tuple mismatch")
    for key in ("PYAEDT_PROCESS_ID", "PYAEDT_DESKTOP_PORT", "PYAEDT_SCRIPT_OBJECT", "PYAEDT_DOC_GENERATION"):
        if os.environ.get(key):
            raise RuntimeError("Session redirection is present: " + key)
    if runtime_version == '2024.2' and sha(AEDT_EXE) != AEDT_SHA256:
        raise RuntimeError("Unexpected AEDT executable build")
    import psutil
    os.environ["PYAEDT_USE_PRE_GRPC_ARGS"] = "True"
    from ansys.aedt.core import Desktop, Hfss
    from ansys.aedt.core.generic.settings import settings
    from .normalization import apply_normalizations, new_map, validate_map
    from .session import TemplateSession
    from .workflow import build_one
    helper = warm.helper if warm is not None else load_bound_helper(config)
    mapping_path = config["paths"].get("normalization-map.yaml")
    mapping = validate_map(read_data(mapping_path)) if mapping_path else new_map()
    journal = Journal(config)
    report = journal.report
    if runtime_version != '2024.2':
        report['runtime_version'] = runtime_version
    from . import process_scan
    preexisting = set(process_scan.native_desktop_pids())
    report["preexisting_native_pids"] = sorted(preexisting)
    if warm is None:
        settings.use_grpc_api = True
        settings.grpc_secure_mode = settings.grpc_local = settings.grpc_listen_all = False
        settings.enable_screen_logs = settings.enable_error_handler = settings.release_on_exception = False
        settings.desktop_launch_timeout = 60
        settings.aedt_log_file = str(config["root"] / "batch.log")
        faulthandler.enable()
        faulthandler.dump_traceback_later(45, repeat=True)
    desktop, lease = None, None
    started = time.perf_counter()
    try:
        journal.stage("desktop_start")
        if warm is not None:
            process = owned_process(psutil, warm.lease)
            if warm.desktop.port != warm.lease["port"] or warm.desktop.aedt_process_id != warm.lease["pid"]:
                raise RuntimeError("Warm Desktop port/pid differs from the owned lease")
            if not set(warm.desktop.odesktop.GetProjectList()) <= warm.keepalive_names:
                raise RuntimeError("Warm Desktop has foreign open projects")
            desktop = warm.desktop
            lease = dict(warm.lease, runner_pid=os.getpid(), runner_creation_time=psutil.Process().create_time())
        else:
            with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as probe:
                probe.bind(("127.0.0.1", 0))
                requested_port = probe.getsockname()[1]
            report["requested_grpc_port"] = requested_port
            journal.retain()
            desktop = Desktop(version=runtime_version, new_desktop=True, non_graphical=True, close_on_exit=True, machine="127.0.0.1", port=requested_port)
            process = psutil.Process(desktop.aedt_process_id)
            if process.pid in preexisting or Path(process.exe()).resolve() != executable.resolve() or os.getpid() not in [p.pid for p in process.parents()]:
                raise RuntimeError("Desktop ownership mismatch")
            if desktop.port != requested_port or str(desktop.aedt_version_id) != runtime_version:
                raise RuntimeError("Desktop port/version differs from the requested binding")
            lease = {"pid": process.pid, "creation_time": process.create_time(), "executable": process.exe(), "runner_pid": os.getpid(),
                     "runner_creation_time": psutil.Process().create_time(), "port": desktop.port, "version": desktop.aedt_version_id}
        atomic_yaml(config["root"] / "lease.yaml", lease)
        if reference_request is not None and reference_request['refinement'] in ('fine_vacuum','fine_vacuum_intermediate'):
            from .finite_dielectric_contract import build_reference
            from .finite_dielectric_resources import require_reference_desktop
            report['desktop_job_proof']=require_reference_desktop(build_reference(reference_request),
                pid=lease['pid'],creation_time=lease['creation_time'])
            atomic_yaml(config['root']/'desktop-job-proof.yaml',report['desktop_job_proof'])
        if warm is not None:
            report["warm_desktop"] = {"host_pid": os.getpid(), "lease": warm.lease,
                                      "license_receipt": warm.license_receipt, "export_index": warm.export_index,
                                      "keepalive_projects": sorted(warm.keepalive_names),
                                      "code_identity_sha256": warm.code_identity["sha256"]}
            report.update(lease=lease, startup_seconds=time.perf_counter() - started, listeners=[])
            scope = "Reviewed v242 legacy gRPC, loopback client, owned warm Desktop"
        else:
            report.update(lease=lease, startup_seconds=time.perf_counter() - started,
                          listeners=[{"ip": c.laddr.ip, "port": c.laddr.port} for c in process.net_connections(kind="tcp") if c.status == psutil.CONN_LISTEN])
            if not any(c["port"] == requested_port for c in report["listeners"]):
                raise RuntimeError("Owned gRPC listener missing")
            list(desktop.odesktop.GetProjectList())
            scope = ("Reviewed v242 legacy gRPC, loopback client, owned listener recorded" if runtime_version == '2024.2'
                     else f"Explicit AEDT {runtime_version} legacy gRPC, loopback client, owned listener recorded")
        report.update(status="running", connection_scope=scope)
        working_design = None if reference_request is not None else _prepare_single_working_design(
            config, desktop, Hfss, journal, helper, version=runtime_version)
        if working_design is None:
            template, template_sha = prepare_template(config, desktop, Hfss, journal, version=runtime_version)
            reusable = TemplateSession(desktop, Hfss, template, template_sha, process.pid, version=runtime_version)
        for index, job in enumerate(config["jobs"], 1):
            item = journal.begin(job, index)
            began = time.perf_counter()
            output = contained(config["root"], job["output"], must_exist=False)
            output.parent.mkdir(parents=True, exist_ok=True)
            try:
                journal.stage("validate_job_inputs")
                source, simir = read_bound_job(config, job)
                solution = helper.hfss_project_solution_type(simir)
                if not solution:
                    raise ValueError("Source has no consistent HFSS solution type")
                if reference_request is not None and config['manifest']['finite_reference'].get('checkpoint'):
                    from .finite_dielectric_resume import resume_case
                    report['solve_performed']=None
                    item['reference_solve']=resume_case(config,job,desktop=desktop,owned_pid=process.pid,Hfss=Hfss,
                        stage=journal.stage,write=atomic_yaml)
                    report['solve_performed']=item['reference_solve']['solve_called']
                    item.update(status='built_saved_reopened',output_sha256=sha(output),output_bytes=output.stat().st_size,
                        claim_scope='Same-physics checkpoint continuation; independent qualification pending')
                    continue
                if working_design is not None:
                    if solution != "Modal":
                        raise RuntimeError("Bound solution mode changed after working design creation")
                    hfss = working_design
                    item.update(native_design_insert_performed=True, single_working_design_reused=True)
                else:
                    journal.stage("open_template_copy")
                    with profile(config["manifest"].get("profile", False), output.parent / "wrapper-profile.pstats"):
                        hfss, timing = reusable.open_design(output.parent, solution_type=solution)
                        item.update(timing)
                if hfss.desktop_class.aedt_process_id != process.pid:
                    raise RuntimeError("Hfss wrapper attached to another Desktop")
                normalize = lambda document: apply_normalizations(document, job["source_identity"], job["sha256"], mapping)
                with profile(config["manifest"].get("profile", False), output.parent / "build-profile.pstats"):
                    item["build"] = build_one(hfss, simir, source.parent, output, progress=journal.stage, backend=helper,
                                              normalization=normalize, planar_step_nodes=job.get("planar_step_nodes"),
                                              planar_step_contraction_nodes=job.get("planar_step_contraction_nodes"),
                                              stl_facet_recovery=job.get("stl_facet_recovery"),
                                              terminal_sheet_recovery=job.get("terminal_sheet_recovery"),
                                              original_cad_recovery=job.get('original_cad_recovery'),
                                              source_model_units=job.get('source_model_units'))
                if reference_request is not None and reference_request['refinement'] in ('fine_vacuum','fine_vacuum_intermediate'):
                    from .finite_dielectric_region_mesh import apply_control
                    journal.stage('reference_bind_region_length')
                    item['region_mesh_control']=apply_control(hfss,simir,reference_request,item['build'],output,helper)
                if config["native_validation_policy"] is not None:
                    from . import native_validation
                    validation_dir = output.parent / "native-validation"
                    validation_dir.mkdir(exist_ok=False)
                    design_name = native_validation._design_name(hfss.odesign)
                    item["native_validation"] = {"required": True, "status": "pending", "design": design_name,
                        "solve_called": False, "scientific_validation_passed": False}
                    if runtime_version == '2025.2':
                        from .native_observations import live_readiness
                        # build_one has saved the constructed project. A fresh
                        # wrapper reads its saved native defaults rather than
                        # the builder's create_setup property cache.
                        observed_hfss = Hfss(version=runtime_version, project=hfss.oproject.GetName(),
                            design=design_name, new_desktop=False, close_on_exit=False, non_graphical=True,
                            machine='127.0.0.1', port=desktop.port, aedt_process_id=process.pid)
                        if observed_hfss.desktop_class.aedt_process_id != process.pid:
                            raise RuntimeError('Construction observation wrapper escaped its owned Desktop')
                        item["native_validation"]["before_native_readback"] = live_readiness(observed_hfss)
                    item["validation_ready_unsolved"] = False
                    journal.stage("strict_native_validation_before_final_save")
                    item["native_validation"]["before_final_save"] = native_validation.apply_and_validate(
                        hfss, validation_dir / "before-final-save.log")
                    if hfss.save_project(str(output)) is not True:
                        raise RuntimeError("Native strict-validation settings did not save")
                    item["native_validation"]["saved_validation_policy"] = native_validation.saved_policy(output, design_name)
                    # Refresh the existing saved-state receipts for the final
                    # bytes; the initial build's receipts preceded the settings save.
                    from .setups import verify_saved_setups
                    from .mesh_operations import verify_saved_mesh
                    item["build"].update(output_sha256=sha(output), output_bytes=output.stat().st_size)
                    item["build"]["saved_setup_verification"] = verify_saved_setups(output, item["build"]["setups"])
                    item["build"]["saved_mesh_verification"] = verify_saved_mesh(output,
                        item["build"]["mesh_refinements"], item["build"].get("native_mesh_readback", {"operations": []}),
                        skin_operations=item["build"].get("antenna_skin_mesh", {}).get("operations", ()))
                    if any(item["build"][key]["sha256"] != item["build"]["output_sha256"]
                           for key in ("saved_setup_verification", "saved_mesh_verification")):
                        raise RuntimeError("Final validation save changed during existing property readback")
                journal.stage("save_check")
                if not output.is_file() or not output.stat().st_size:
                    raise RuntimeError("No saved AEDT file")
                item.update(saved_sha256=sha(output), build_save_seconds=time.perf_counter() - began)
                journal.stage("close_saved_project")
                close_project(desktop, hfss.oproject.GetName())
                item.update(saved_project_closed=True, sha256_before_fresh_open=sha(output))
                if item["sha256_before_fresh_open"] != item["saved_sha256"]:
                    raise RuntimeError("Saved project changed before native reopen")
                journal.stage("fresh_native_open")
                reopened = desktop.odesktop.OpenProject(str(output))
                if not reopened:
                    raise RuntimeError("Native reopen returned no project")
                item["fresh_native_open_returned_project"] = True
                journal.stage("native_readback")
                item["reopened"] = native_readback(reopened)
                if not item["reopened"]["designs"] or not any(d["objects"] for d in item["reopened"]["designs"]) or not all(d["setups"] for d in item["reopened"]["designs"]):
                    raise RuntimeError("Reopened project is missing native geometry or setup")
                from .mesh_operations import verify_reopened_mesh, verify_saved_mesh
                item["reopened_native_mesh_verification"] = verify_reopened_mesh(
                    reopened, item["build"].get("native_mesh_readback", {"operations": []}))
                from .planar_bridge import verify_reopened
                item["reopened_planar_sheet_verification"] = verify_reopened(reopened, item["build"]["geometry_readback"])
                from .stl_recovery import verify_reopened as verify_stl_reopened
                item["reopened_stl_facet_verification"] = verify_stl_reopened(reopened, item["build"]["geometry_readback"])
                from .material_assignment import verify_reopened_assignments
                item["reopened_literal_material_verification"] = verify_reopened_assignments(
                    reopened, item["build"].get("literal_material_assignments", []))
                from .material_identity import verify_reopened_identities
                item['reopened_material_identity_verification'] = verify_reopened_identities(
                    reopened, item['build'].get('material_definitions', {}))
                from .material_constitutive import verify_reopened_constitutive
                from . import quantities
                from . import parameter_units
                item['reopened_material_constitutive_verification'] = verify_reopened_constitutive(
                    reopened, item['build'].get('material_definitions', {}), item['build'].get('design_parameters'), quantities, parameter_units)
                if config["native_validation_policy"] is not None:
                    journal.stage("strict_native_validation_after_fresh_reopen")
                    validation_hfss = Hfss(version=runtime_version, project=reopened.GetName(), design=design_name,
                        new_desktop=False, close_on_exit=False, non_graphical=True,
                        machine='127.0.0.1', port=desktop.port, aedt_process_id=process.pid)
                    if validation_hfss.desktop_class.aedt_process_id != process.pid:
                        raise RuntimeError('Reopened validation wrapper escaped its owned Desktop')
                    from .original_cad import verify_reopened as verify_original_cad
                    item['reopened_original_cad_verification'] = verify_original_cad(
                        validation_hfss,item['build']['geometry_readback'],output.parent)
                    explicit_sheet = item['build'].get('terminal_sheet_recovery')
                    if explicit_sheet is not None:
                        from .terminal_sheet import verify as verify_terminal_sheet
                        item['reopened_terminal_sheet_recovery'] = verify_terminal_sheet(validation_hfss,explicit_sheet['plan'],explicit_sheet['names'])
                        from .setups import verify_excitation_context
                        expected_context = item['build']['setup_excitation_context']
                        source_context = {key:value for key,value in expected_context.items()
                            if key not in ('native_excitation_roster','native_port_names',
                                           'native_roster_verified','terminal_source_mapping')}
                        item['reopened_setup_excitation_context'] = verify_excitation_context(
                            validation_hfss,source_context,terminal_sheet=explicit_sheet)
                        if item['reopened_setup_excitation_context'] != expected_context:
                            raise RuntimeError('Native Terminal setup source mapping changed after fresh reopen')
                    from . import transformer_feed, transformer_feed_native
                    feed_plan = transformer_feed.plan(item["build"].get("lowered_simir", {}))
                    if feed_plan is not None:
                        item["transformer_feed_reopened"] = transformer_feed_native.verify_native(
                            validation_hfss, feed_plan, item["build"]["transformer_feed_native"], phase="fresh_reopen")
                    item["native_validation"]["after_fresh_reopen"] = native_validation.validate_reopened(
                        reopened, design_name, output, validation_dir / "after-fresh-reopen.log", hfss=validation_hfss)
                    if runtime_version == '2025.2':
                        item["native_validation"]["after_native_readback"] = live_readiness(validation_hfss)
                        if (item["native_validation"]["before_native_readback"]
                                != item["native_validation"]["after_native_readback"]):
                            raise RuntimeError('Construction native definitions changed across save and fresh reopen')
                        item["native_validation"]["native_readback_preserved"] = True
                journal.stage("close_verified_project")
                close_project(desktop, reopened.GetName())
                journal.stage("verify_reopened_saved_setup_properties")
                from .setups import verify_saved_setups
                item["reopened_saved_setup_verification"] = verify_saved_setups(output, item["build"]["setups"])
                if item["reopened_saved_setup_verification"]["sha256"] != item["saved_sha256"]:
                    raise RuntimeError("Saved project changed across fresh native reopen")
                item["reopened_saved_mesh_verification"] = verify_saved_mesh(
                    output, item["build"]["mesh_refinements"], item["build"].get("native_mesh_readback", {"operations": []}))
                if item["reopened_saved_mesh_verification"]["sha256"] != item["saved_sha256"]:
                    raise RuntimeError("Saved mesh changed across fresh native reopen")
                item.update(output_sha256=sha(output), output_bytes=output.stat().st_size, status="built_saved_reopened",
                            claim_scope="Native construction/save/reopen inventory; independent source agreement separate; no solve")
                if reference_request is not None:
                    reference = finite_dielectric_solve.validate_source(simir, reference_request)
                    owned_process(psutil, lease)
                    reference_hfss = Hfss(version=runtime_version, project=str(output), design='Model',
                        new_desktop=False, close_on_exit=False, non_graphical=True,
                        machine='127.0.0.1', port=desktop.port, aedt_process_id=process.pid)
                    report['solve_performed'] = None
                    item['reference_solve'] = finite_dielectric_solve.run_case(reference_hfss, reference,
                        project=output, owned_pid=process.pid, stage=journal.stage, write=atomic_yaml,
                        construction_records=item['build'],owned_creation_time=lease['creation_time'])
                    report['solve_performed'] = item['reference_solve']['solve_called']
                    close_project(desktop, reference_hfss.oproject.GetName())
                    item.update(output_sha256=sha(output), output_bytes=output.stat().st_size,
                        claim_scope='Native reference solve with raw complex probes; convergence and scientific qualification pending')
                if config["native_validation_policy"] is not None:
                    item["native_validation"]["status"] = "passed"
                    item["validation_ready_unsolved"] = True
                    item["claim_scope"] = "Native construction and strict validation before save and after fresh reopen; no solve or scientific qualification"
            except Exception as error:
                if "native_validation" in item:
                    item["native_validation"]["status"] = "failed"
                    if hasattr(error, "native_validation"):
                        item["native_validation"]["failure"] = error.native_validation
                if hasattr(error, "report"):
                    item["build"] = error.report
                if hasattr(error, "native_source_diagnostic"):
                    item["native_source_diagnostic"] = error.native_source_diagnostic
                if hasattr(error, "native_geometry_diagnostic"):
                    item["native_geometry_diagnostic"] = error.native_geometry_diagnostic
                infrastructure = infrastructure_error(error)
                if infrastructure is not None:
                    item.update(status="interrupted_evidence_error" if isinstance(infrastructure, EvidenceWriteError) else "interrupted_coordinator_stop", error=str(error))
                    raise
                item.update(status="failed_needs_review", error=str(error), traceback=traceback.format_exc())
                owned_process(psutil, lease)
                journal.stage("close_failed_model")
                for name in list(desktop.odesktop.GetProjectList()):
                    if warm is None or name not in warm.keepalive_names:
                        close_project(desktop, name)
                if any(warm is None or name not in warm.keepalive_names for name in desktop.odesktop.GetProjectList()):
                    raise RuntimeError("Partial native project cleanup incomplete")
                item["partial_projects_closed"] = True
            finally:
                item["elapsed_seconds"] = time.perf_counter() - began
                item["performance_target_met_before_independent_audit"] = item["status"] == "built_saved_reopened" and item["elapsed_seconds"] <= TARGET_SECONDS
                journal.finish()
            print("---\n" + data_protocol.dumps({"source_identity": item["source_identity"], "status": item["status"], "seconds": item["elapsed_seconds"]}) + "...", flush=True)
        report["status"] = "completed_with_model_errors" if report["counts"]["failed"] else "completed"
    except BaseException as error:
        report.update(status="stopped_after_evidence_error" if isinstance(infrastructure_error(error), EvidenceWriteError) else "stopped_after_error", error=str(error), traceback=traceback.format_exc())
    finally:
        report.update(phase="owned_desktop_release", phase_sequence=report["phase_sequence"] + 1)
        try:
            journal.retain()
        finally:
            if warm is not None:
                report["release"] = False
                if desktop is not None:
                    report["warm_desktop_retained"] = True
                    try:
                        owned_process(psutil, lease)
                        for name in list(desktop.odesktop.GetProjectList()):
                            if name not in warm.keepalive_names:
                                close_project(desktop, name)
                        report["warm_projects_closed"] = set(desktop.odesktop.GetProjectList()) <= warm.keepalive_names
                    except BaseException as error:
                        report.update(warm_desktop_broken=True, warm_close_error=str(error))
            else:
                if desktop is not None:
                    try:
                        report["release"] = bool(desktop.release_desktop(close_projects=True, close_on_exit=True))
                    except BaseException as error:
                        report["release_error"] = str(error)
                faulthandler.cancel_dump_traceback_later()
        report.update(total_seconds=time.perf_counter() - started, phase="finished")
        completed = report["counts"]["completed"]
        report["amortized_seconds_per_completed_design"] = report["total_seconds"] / completed if completed else None
        journal.retain()
    return report
