"""Run the preregistered, local-only native Maxwell reassembly study.

The coordinator commits every scientific input, implementation source, and
runtime binary before it permits a native process to start.  Completed runs
are reusable only after the broker independently reconstructs their outputs
from retained raw U/I traces.  This is local reproducibility evidence, not an
independent evaluator attestation or a publication authorization.
"""

from __future__ import annotations

import argparse
from concurrent.futures import Future, ThreadPoolExecutor, as_completed
from dataclasses import dataclass
import hashlib
import importlib.util
import math
import os
from pathlib import Path
import re
import sys
from typing import Any, Mapping, Sequence

import numpy as np


ROOT = Path(__file__).resolve().parents[1]
SIMULATION_ROOT = ROOT / "python" / "simulation"
if str(SIMULATION_ROOT) not in sys.path:
    sys.path.insert(0, str(SIMULATION_ROOT))

from scientific_compiler import native_maxwell_protocol as protocol
from scientific_compiler.native_maxwell_reassembly import (
    NativeReassemblyError,
    NativeWorkerRequest,
    run_native_maxwell_worker,
    to_native_benchmark_run,
    verify_native_maxwell_run,
)
from scientific_compiler.native_maxwell_reassembly_benchmark import (
    FAMILIES,
    ROLES,
    build_native_maxwell_study_spec,
    build_native_run_requests,
    evaluate_native_maxwell_reassembly,
    native_request_to_worker_case,
    replay_native_maxwell_reassembly,
)


PRECOMMIT_SCHEMA = "metaclaw.native-maxwell-study-precommit/2.0"
REQUEST_SET_SCHEMA = "metaclaw.native-maxwell-study-request-set/2.0"
MANIFEST_SCHEMA = "metaclaw.native-maxwell-study-manifest/2.0"
ROBUSTNESS_SCHEMA = "metaclaw.native-maxwell-mesh-robustness/2.0"
PRIMARY_COHORT = "primary-cppw30"
SMOKE_COHORT = "smoke-cppw30"
MESH_LEVELS = (20, 30, 40)
EVALUATOR_ROLES = tuple(role for role in ROLES if role.startswith("evaluator_"))
LOCAL_SCOPE = {
    "local_native_separate_path_pilot": True,
    "independent_evaluator_attestation": False,
    "publication_authorized": False,
    "operator_matrices_exported": False,
    "native_uniform_B2_certificate": False,
    "performance_claim_authorized": False,
    "frequency_bins_counted_as_independent_cases": False,
    "mesh_levels_counted_as_independent_cases": False,
}

PARTICIPANT_SOURCE = ROOT / "scripts" / "compile_native_maxwell_participant.py"
WORKER_SOURCE = ROOT / "scripts" / "native_maxwell_openems_evaluator.py"
EVALUATOR_MAPPER_SOURCE = ROOT / "scripts" / "native_maxwell_evaluator_mapper.py"
SUT_MAPPER_SOURCE = ROOT / "scripts" / "native_maxwell_sut_mapper.py"
BROKER_SOURCE = SIMULATION_ROOT / "scientific_compiler" / "native_maxwell_reassembly.py"
BENCHMARK_SOURCE = (
    SIMULATION_ROOT / "scientific_compiler" / "native_maxwell_reassembly_benchmark.py"
)
COORDINATOR_SOURCE = Path(__file__).resolve()

SPEC_NAME = "study-spec.yaml"
DECLARATIONS_NAME = "participant-declarations.yaml"
REQUESTS_NAME = "native-run-requests.yaml"
PRECOMMIT_NAME = "native-study-precommit.yaml"
BENCHMARK_REPORT_NAME = "native-maxwell-benchmark-report.yaml"
ROBUSTNESS_REPORT_NAME = "native-maxwell-mesh-robustness.yaml"
MANIFEST_NAME = "native-maxwell-study-manifest.yaml"
ADAPTED_RUN_NAME = "benchmark-run.yaml"
WORKER_REPORT_RELATIVE = Path("solver") / "native-maxwell-report.yaml"


class NativeStudyCoordinatorError(RuntimeError):
    """The study cannot proceed without weakening its evidence contract."""


@dataclass(frozen=True)
class StudyConfig:
    output_dir: Path | str
    worker_interpreter: Path | str
    openems_executable: Path | str
    openems_install_path: Path | str | None = None
    csxcad_install_path: Path | str | None = None
    mode: str = "full"
    max_workers: int = 4
    threads_per_run: int = 1
    timeout_seconds: float = 900.0
    resume: bool = False
    prepare_only: bool = False
    include_mesh_robustness: bool = False


@dataclass(frozen=True)
class _RunTask:
    cohort: str
    request: Mapping[str, Any]
    case: Mapping[str, Any]

    @property
    def operating_point_id(self) -> str:
        return str(self.case["operating_point_id"])

    @property
    def role(self) -> str:
        return str(self.case["role"])

    @property
    def key(self) -> tuple[str, str, str]:
        return (self.cohort, self.operating_point_id, self.role)


def _sha_yaml(value: object) -> str:
    return protocol.identity(value, max_bytes=64_000_000)


def _sha_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _is_reparse(path: Path) -> bool:
    try:
        stat = path.lstat()
    except OSError:
        return False
    return path.is_symlink() or bool(getattr(stat, "st_file_attributes", 0) & 0x400)


def _regular_file(path: Path | str, label: str) -> Path:
    candidate = Path(os.path.abspath(Path(path).expanduser()))
    if not candidate.is_file() or _is_reparse(candidate):
        raise NativeStudyCoordinatorError(f"{label} must be a regular non-link file")
    return candidate


def _regular_directory(path: Path | str, label: str) -> Path:
    candidate = Path(os.path.abspath(Path(path).expanduser()))
    if not candidate.is_dir() or _is_reparse(candidate):
        raise NativeStudyCoordinatorError(
            f"{label} must be an existing regular non-link directory"
        )
    return candidate





def _load_yaml(path: Path, label: str) -> dict[str, Any]:
    source = _regular_file(path, label)
    try:
        return protocol.read_record(source)
    except ValueError as error:
        raise NativeStudyCoordinatorError(f"{label} is not current YAML") from error


def _atomic_yaml_no_clobber(path: Path, value: object) -> None:
    protocol.write_record(path, value)


def _artifact(path: Path, root: Path) -> dict[str, Any]:
    source = _regular_file(path, "artifact")
    try:
        relative = source.relative_to(root)
    except ValueError as error:
        raise NativeStudyCoordinatorError("artifact escapes study directory") from error
    return {
        "path": relative.as_posix(),
        "sha256": _sha_file(source),
        "size_bytes": source.stat().st_size,
    }


def _source_manifest() -> dict[str, dict[str, Any]]:
    sources = {
        "coordinator": COORDINATOR_SOURCE,
        "participant_compiler": PARTICIPANT_SOURCE,
        "native_worker": WORKER_SOURCE,
        "evaluator_mapper": EVALUATOR_MAPPER_SOURCE,
        "sut_mapper": SUT_MAPPER_SOURCE,
        "broker": BROKER_SOURCE,
        "benchmark": BENCHMARK_SOURCE,
        "data_protocol": protocol.SOURCE_PATH,
        "yaml_codec": protocol.CODEC_PATH,
    }
    result: dict[str, dict[str, Any]] = {}
    for name, candidate in sources.items():
        path = _regular_file(candidate, f"{name} source")
        result[name] = {
            "path": str(path.resolve()),
            "sha256": _sha_file(path),
            "size_bytes": path.stat().st_size,
        }
    if result["evaluator_mapper"]["sha256"] == result["sut_mapper"]["sha256"]:
        raise NativeStudyCoordinatorError("evaluator and SUT mapper sources coincide")
    return result


def _binding_manifest(interpreter: Path) -> list[dict[str, Any]]:
    venv_root = interpreter.parent.parent
    candidates = [venv_root / "Lib" / "site-packages"]
    lib = venv_root / "lib"
    if lib.is_dir():
        candidates.extend(sorted(lib.glob("python*/site-packages")))
    records: list[dict[str, Any]] = []
    found_packages: set[str] = set()
    for site_packages in candidates:
        for package in ("openEMS", "CSXCAD"):
            root = site_packages / package
            if not root.is_dir() or _is_reparse(root):
                continue
            found_packages.add(package)
            for path in sorted(root.rglob("*"), key=lambda item: str(item).lower()):
                if (
                    path.is_file()
                    and not _is_reparse(path)
                    and path.suffix.lower() in {".py", ".pyd", ".so"}
                ):
                    records.append(
                        {
                            "package": package,
                            "path": str(path.resolve()),
                            "sha256": _sha_file(path),
                            "size_bytes": path.stat().st_size,
                        }
                    )
    if found_packages != {"openEMS", "CSXCAD"} or not any(
        Path(item["path"]).suffix.lower() in {".pyd", ".so"} for item in records
    ):
        raise NativeStudyCoordinatorError(
            "worker interpreter lacks hashable openEMS/CSXCAD native bindings"
        )
    return records


def _runtime_manifest(
    interpreter: Path,
    executable: Path,
    openems_install: Path,
    csxcad_install: Path,
) -> dict[str, Any]:
    dlls = []
    for path in sorted(
        executable.parent.glob("*.dll"), key=lambda item: item.name.lower()
    ):
        if path.is_file() and not _is_reparse(path):
            dlls.append(
                {
                    "name": path.name,
                    "sha256": _sha_file(path),
                    "size_bytes": path.stat().st_size,
                }
            )
    if os.name == "nt" and not dlls:
        raise NativeStudyCoordinatorError("openEMS runtime DLL inventory is empty")
    return {
        "worker_interpreter": {
            "path": str(interpreter.resolve()),
            "sha256": _sha_file(interpreter),
            "size_bytes": interpreter.stat().st_size,
        },
        "openems_executable": {
            "path": str(executable.resolve()),
            "sha256": _sha_file(executable),
            "size_bytes": executable.stat().st_size,
        },
        "openems_install_path": str(openems_install.resolve()),
        "csxcad_install_path": str(csxcad_install.resolve()),
        "runtime_dll_manifest": dlls,
        "python_binding_manifest": _binding_manifest(interpreter),
    }


def _configure_runtime_environment(openems_install: Path, csxcad_install: Path) -> None:
    os.environ["OPENEMS_INSTALL_PATH"] = str(openems_install.resolve())
    os.environ["CSXCAD_INSTALL_PATH"] = str(csxcad_install.resolve())
    current = os.environ.get("PATH", "")
    entries = [str(openems_install.resolve()), str(csxcad_install.resolve())]
    existing = {item.casefold() for item in current.split(os.pathsep) if item}
    prefix = [item for item in entries if item.casefold() not in existing]
    if prefix:
        os.environ["PATH"] = os.pathsep.join(prefix + ([current] if current else []))


def _load_participant_module():
    path = _regular_file(PARTICIPANT_SOURCE, "participant compiler")
    spec = importlib.util.spec_from_file_location(
        "_metaclaw_native_participant_coordinator", path
    )
    if spec is None or spec.loader is None:
        raise NativeStudyCoordinatorError("participant compiler cannot be loaded")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _compile_declarations(study_spec: Mapping[str, Any]) -> dict[str, Any]:
    declarations = _load_participant_module().compile_declarations(dict(study_spec))
    if declarations.get("native_results_used_to_construct_declaration") is not False:
        raise NativeStudyCoordinatorError("participant declaration used native results")
    return declarations


def _replay_declarations(
    declarations: Mapping[str, Any], study_spec: Mapping[str, Any]
) -> None:
    supplied = dict(declarations)
    body_sha = supplied.pop("body_sha256", None)
    if body_sha != _sha_yaml(supplied):
        raise NativeStudyCoordinatorError("participant declaration self-hash mismatch")
    replayed = _compile_declarations(study_spec)
    semantic_keys = (
        "schema",
        "study_spec_sha256",
        "frequencies_hz",
        "declarations",
        "scope",
        "native_results_used_to_construct_declaration",
        "source",
    )
    if protocol.canonical_text({key: declarations[key] for key in semantic_keys}) != protocol.canonical_text(
        {key: replayed[key] for key in semantic_keys}
    ):
        raise NativeStudyCoordinatorError(
            "participant declaration semantic replay failed"
        )


def _tasks_for(
    study_spec: Mapping[str, Any], mode: str, include_mesh_robustness: bool
) -> list[_RunTask]:
    primary = build_native_run_requests(study_spec, mesh_cells_per_wavelength=30)
    if mode == "full":
        selected_primary = primary
        primary_cohort = PRIMARY_COHORT
    elif mode == "smoke":
        first_id = str(study_spec["operating_points"][0]["operating_point_id"])
        selected_primary = [
            request
            for request in primary
            if request["operating_point"]["operating_point_id"] == first_id
        ]
        primary_cohort = SMOKE_COHORT
    else:
        raise NativeStudyCoordinatorError("mode must be exactly 'full' or 'smoke'")
    tasks = [
        _RunTask(primary_cohort, request, native_request_to_worker_case(request))
        for request in selected_primary
    ]
    if include_mesh_robustness:
        if mode != "full":
            raise NativeStudyCoordinatorError(
                "mesh robustness is available only with the full primary study"
            )
        selected_ids = {f"{family}-006" for family in FAMILIES}
        for mesh in MESH_LEVELS:
            for request in build_native_run_requests(
                study_spec, mesh_cells_per_wavelength=mesh
            ):
                if (
                    request["operating_point"]["operating_point_id"] in selected_ids
                    and request["role"] in EVALUATOR_ROLES
                ):
                    tasks.append(
                        _RunTask(
                            f"mesh-robustness-cppw{mesh}",
                            request,
                            native_request_to_worker_case(request),
                        )
                    )
    expected = 162 if mode == "full" else 9
    expected += 54 if include_mesh_robustness else 0
    if len(tasks) != expected or len({task.key for task in tasks}) != expected:
        raise NativeStudyCoordinatorError(
            "request expansion did not match preregistration"
        )
    return tasks


def _request_set(
    mode: str, include_mesh_robustness: bool, tasks: Sequence[_RunTask]
) -> dict[str, Any]:
    body = {
        "schema": REQUEST_SET_SCHEMA,
        "mode": mode,
        "primary_mesh_cells_per_wavelength": 30,
        "include_mesh_robustness": include_mesh_robustness,
        "entries": [
            {
                "cohort": task.cohort,
                "request": dict(task.request),
                "worker_case": dict(task.case),
                "worker_case_sha256": _sha_yaml(task.case),
            }
            for task in tasks
        ],
    }
    return {**body, "request_set_sha256": _sha_yaml(body)}


def _precommit(
    *,
    config: StudyConfig,
    study_spec: Mapping[str, Any],
    declarations: Mapping[str, Any],
    request_set: Mapping[str, Any],
    sources: Mapping[str, Any],
    runtime: Mapping[str, Any],
) -> dict[str, Any]:
    primary_count = 162 if config.mode == "full" else 9
    body = {
        "schema": PRECOMMIT_SCHEMA,
        "mode": config.mode,
        "primary_study": config.mode == "full",
        "study_spec_sha256": _sha_yaml(study_spec),
        "participant_declarations_sha256": declarations["body_sha256"],
        "request_set_sha256": request_set["request_set_sha256"],
        "primary_request_count": primary_count,
        "robustness_request_count": 54 if config.include_mesh_robustness else 0,
        "total_native_request_count": len(request_set["entries"]),
        "source_manifest": dict(sources),
        "source_manifest_sha256": _sha_yaml(sources),
        "runtime_manifest": dict(runtime),
        "runtime_manifest_sha256": _sha_yaml(runtime),
        "execution_policy": {
            "max_workers": config.max_workers,
            "threads_per_run": config.threads_per_run,
            "timeout_seconds": float(config.timeout_seconds),
            "resume_requires_raw_semantic_replay": True,
            "atomic_no_clobber_outputs": True,
        },
        "scope": dict(LOCAL_SCOPE),
    }
    return {**body, "precommit_sha256": _sha_yaml(body)}


def _validate_config(config: StudyConfig) -> tuple[Path, Path, Path, Path, Path]:
    if config.mode not in {"full", "smoke"}:
        raise NativeStudyCoordinatorError("mode must be exactly 'full' or 'smoke'")
    if (
        isinstance(config.max_workers, bool)
        or not isinstance(config.max_workers, int)
        or not 1 <= config.max_workers <= 32
    ):
        raise NativeStudyCoordinatorError("max_workers must be an integer from 1 to 32")
    if (
        isinstance(config.threads_per_run, bool)
        or not isinstance(config.threads_per_run, int)
        or not 1 <= config.threads_per_run <= 64
    ):
        raise NativeStudyCoordinatorError(
            "threads_per_run must be an integer from 1 to 64"
        )
    if (
        isinstance(config.timeout_seconds, bool)
        or not isinstance(config.timeout_seconds, (int, float))
        or not math.isfinite(float(config.timeout_seconds))
        or float(config.timeout_seconds) <= 0.0
    ):
        raise NativeStudyCoordinatorError("timeout_seconds must be positive and finite")
    output = Path(os.path.abspath(Path(config.output_dir).expanduser()))
    if _is_reparse(output):
        raise NativeStudyCoordinatorError(
            "output_dir cannot be a link or reparse point"
        )
    parent = _regular_directory(output.parent, "output parent")
    del parent
    interpreter = _regular_file(config.worker_interpreter, "worker interpreter")
    executable = _regular_file(config.openems_executable, "openEMS executable")
    if executable.name.lower() != "openems.exe" and os.name == "nt":
        raise NativeStudyCoordinatorError("openems_executable must name openEMS.exe")
    openems_install = _regular_directory(
        config.openems_install_path or executable.parent, "openEMS install path"
    )
    csxcad_install = _regular_directory(
        config.csxcad_install_path or executable.parent, "CSXCAD install path"
    )
    if config.include_mesh_robustness and config.mode != "full":
        raise NativeStudyCoordinatorError("mesh robustness requires mode=full")
    return output, interpreter, executable, openems_install, csxcad_install


def _prepare(
    config: StudyConfig,
) -> tuple[
    Path, dict[str, Any], dict[str, Any], list[_RunTask], dict[str, Any], dict[str, Any]
]:
    output, interpreter, executable, openems_install, csxcad_install = _validate_config(
        config
    )
    _configure_runtime_environment(openems_install, csxcad_install)
    sources = _source_manifest()
    runtime = _runtime_manifest(
        interpreter, executable, openems_install, csxcad_install
    )
    study_spec = build_native_maxwell_study_spec()
    tasks = _tasks_for(study_spec, config.mode, config.include_mesh_robustness)
    request_set = _request_set(config.mode, config.include_mesh_robustness, tasks)

    if config.resume:
        if not output.is_dir() or _is_reparse(output):
            raise NativeStudyCoordinatorError(
                "resume requires an existing regular study directory"
            )
        stored_spec = _load_yaml(output / SPEC_NAME, "study spec")
        declarations = _load_yaml(
            output / DECLARATIONS_NAME, "participant declarations"
        )
        stored_requests = _load_yaml(output / REQUESTS_NAME, "request set")
        stored_precommit = _load_yaml(output / PRECOMMIT_NAME, "study precommit")
        _replay_declarations(declarations, stored_spec)
        if protocol.canonical_text(stored_spec) != protocol.canonical_text(study_spec):
            raise NativeStudyCoordinatorError("preregistered study spec drifted")
        if protocol.canonical_text(stored_requests) != protocol.canonical_text(request_set):
            raise NativeStudyCoordinatorError("preregistered request inventory drifted")
        expected_precommit = _precommit(
            config=config,
            study_spec=stored_spec,
            declarations=declarations,
            request_set=stored_requests,
            sources=sources,
            runtime=runtime,
        )
        if protocol.canonical_text(stored_precommit) != protocol.canonical_text(expected_precommit):
            raise NativeStudyCoordinatorError(
                "precommit/source/runtime semantic replay failed"
            )
        return output, stored_spec, declarations, tasks, stored_precommit, sources

    if output.exists() or output.is_symlink():
        raise NativeStudyCoordinatorError("output_dir already exists; use --resume")
    declarations = _compile_declarations(study_spec)
    _replay_declarations(declarations, study_spec)
    precommit = _precommit(
        config=config,
        study_spec=study_spec,
        declarations=declarations,
        request_set=request_set,
        sources=sources,
        runtime=runtime,
    )
    output.mkdir()
    _atomic_yaml_no_clobber(output / SPEC_NAME, study_spec)
    _atomic_yaml_no_clobber(output / DECLARATIONS_NAME, declarations)
    _atomic_yaml_no_clobber(output / REQUESTS_NAME, request_set)
    # This is deliberately the last preparation write and native execution is
    # forbidden until it exists durably.
    _atomic_yaml_no_clobber(output / PRECOMMIT_NAME, precommit)
    return output, study_spec, declarations, tasks, precommit, sources


def _safe_component(value: str) -> str:
    if not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9._-]{0,127}", value):
        raise NativeStudyCoordinatorError("unsafe run path component")
    return value


def _run_dir(output: Path, task: _RunTask) -> Path:
    return (
        output
        / "runs"
        / _safe_component(task.cohort)
        / _safe_component(task.operating_point_id)
        / _safe_component(task.role)
    )


def _ensure_run_parent(output: Path, task: _RunTask) -> None:
    """Create fixed hierarchy components without traversing links/reparse points."""

    current = output
    for component in (
        "runs",
        _safe_component(task.cohort),
        _safe_component(task.operating_point_id),
    ):
        current = current / component
        try:
            current.mkdir()
        except FileExistsError:
            pass
        if not current.is_dir() or _is_reparse(current):
            raise NativeStudyCoordinatorError("run parent is not a regular directory")


def _mapper_hash(task: _RunTask, sources: Mapping[str, Any]) -> str:
    key = (
        "evaluator_mapper"
        if task.case["assembly_role"] == "evaluator"
        else "sut_mapper"
    )
    return str(sources[key]["sha256"])


def _replay_one(
    output: Path,
    task: _RunTask,
    sources: Mapping[str, Any],
    openems_hash: str,
) -> tuple[dict[str, Any], dict[str, Any]]:
    directory = _run_dir(output, task)
    report_path = directory / WORKER_REPORT_RELATIVE
    verified = verify_native_maxwell_run(
        report_path,
        expected_case=task.case,
        trusted_worker_source_sha256=str(sources["native_worker"]["sha256"]),
        trusted_assembly_source_sha256=_mapper_hash(task, sources),
        trusted_openems_executable_sha256=openems_hash,
        trusted_protocol_source_sha256=sources["data_protocol"]["sha256"],
        trusted_codec_source_sha256=sources["yaml_codec"]["sha256"],
    )
    adapted = to_native_benchmark_run(verified, task.request)
    adapted_path = directory / ADAPTED_RUN_NAME
    if adapted_path.exists() or adapted_path.is_symlink():
        stored = _load_yaml(adapted_path, "adapted benchmark run")
        if protocol.canonical_text(stored) != protocol.canonical_text(adapted):
            raise NativeStudyCoordinatorError(
                f"adapted report replay mismatch for {task.key}"
            )
    else:
        _atomic_yaml_no_clobber(adapted_path, adapted)
    return verified, adapted


def _launch_one(
    output: Path,
    task: _RunTask,
    config: StudyConfig,
    sources: Mapping[str, Any],
    runtime: Mapping[str, Any],
) -> None:
    directory = _run_dir(output, task)
    _ensure_run_parent(output, task)
    request = NativeWorkerRequest(
        case=task.case,
        evidence_dir=directory,
        worker_interpreter=runtime["worker_interpreter"]["path"],
        worker_source=sources["native_worker"]["path"],
        openems_executable=runtime["openems_executable"]["path"],
        expected_worker_source_sha256=sources["native_worker"]["sha256"],
        expected_assembly_source_sha256=_mapper_hash(task, sources),
        expected_openems_executable_sha256=runtime["openems_executable"]["sha256"],
        expected_protocol_source_sha256=sources["data_protocol"]["sha256"],
        expected_codec_source_sha256=sources["yaml_codec"]["sha256"],
        timeout_seconds=float(config.timeout_seconds),
        threads=config.threads_per_run,
    )
    run_native_maxwell_worker(request)


def _execute_and_replay(
    output: Path,
    tasks: Sequence[_RunTask],
    config: StudyConfig,
    precommit: Mapping[str, Any],
    sources: Mapping[str, Any],
) -> tuple[
    dict[tuple[str, str, str], dict[str, Any]],
    dict[tuple[str, str, str], dict[str, Any]],
]:
    # A durable precommit must be present and byte-valid before this function
    # is allowed to inspect or start any native execution.
    committed = _load_yaml(output / PRECOMMIT_NAME, "study precommit")
    if protocol.canonical_text(committed) != protocol.canonical_text(precommit):
        raise NativeStudyCoordinatorError("durable precommit mismatch")
    runtime = committed["runtime_manifest"]
    openems_hash = str(runtime["openems_executable"]["sha256"])
    verified_by_key: dict[tuple[str, str, str], dict[str, Any]] = {}
    adapted_by_key: dict[tuple[str, str, str], dict[str, Any]] = {}
    missing: list[_RunTask] = []

    # Resume is fail-closed: replay every completed run before starting even
    # one missing run.  A partial directory is never overwritten or deleted.
    for task in tasks:
        directory = _run_dir(output, task)
        if directory.exists() or directory.is_symlink():
            if not directory.is_dir() or _is_reparse(directory):
                raise NativeStudyCoordinatorError(
                    f"invalid existing run path: {directory}"
                )
            if not (directory / WORKER_REPORT_RELATIVE).is_file():
                raise NativeStudyCoordinatorError(
                    f"partial native run cannot be resumed in place: {task.key}"
                )
            verified, adapted = _replay_one(output, task, sources, openems_hash)
            verified_by_key[task.key] = verified
            adapted_by_key[task.key] = adapted
        else:
            missing.append(task)

    if missing:
        futures: dict[Future[None], _RunTask] = {}
        with ThreadPoolExecutor(max_workers=config.max_workers) as executor:
            for task in missing:
                futures[
                    executor.submit(_launch_one, output, task, config, sources, runtime)
                ] = task
            first_error: Exception | None = None
            failed_task: _RunTask | None = None
            for future in as_completed(futures):
                try:
                    future.result()
                except Exception as error:  # preserve evidence; fail closed
                    if first_error is None:
                        first_error = error
                        failed_task = futures[future]
                        for pending in futures:
                            pending.cancel()
            if first_error is not None:
                assert failed_task is not None
                raise NativeStudyCoordinatorError(
                    f"native worker failed for {failed_task.key}: "
                    f"{type(first_error).__name__}:{first_error}"
                ) from first_error

    # Trust no in-memory worker return: replay every artifact from retained raw
    # evidence after the parallel batch has quiesced.
    for task in tasks:
        verified, adapted = _replay_one(output, task, sources, openems_hash)
        verified_by_key[task.key] = verified
        adapted_by_key[task.key] = adapted
    if set(verified_by_key) != {task.key for task in tasks}:
        raise NativeStudyCoordinatorError("verified run inventory is incomplete")
    return verified_by_key, adapted_by_key


def _decode_complex(value: Mapping[str, Any]) -> np.ndarray:
    if not isinstance(value, Mapping) or set(value) != {"real", "imag"}:
        raise NativeStudyCoordinatorError("complex vector encoding is invalid")
    real = np.asarray(value["real"], dtype=float)
    imag = np.asarray(value["imag"], dtype=float)
    result = real + 1j * imag
    if real.ndim != 1 or imag.shape != real.shape or not np.all(np.isfinite(result)):
        raise NativeStudyCoordinatorError("complex vector is non-finite or malformed")
    return result


def _relative(error: np.ndarray, reference: np.ndarray) -> float:
    return float(np.linalg.norm(error) / max(float(np.linalg.norm(reference)), 1.0e-15))


def _mesh_robustness_report(
    declarations: Mapping[str, Any],
    adapted: Mapping[tuple[str, str, str], Mapping[str, Any]],
) -> dict[str, Any]:
    declaration_by_id = {
        row["operating_point_id"]: _decode_complex(row["tangent_d_s21_d_epsilon"])
        for row in declarations["declarations"]
    }
    families = []
    for family in FAMILIES:
        case_id = f"{family}-006"
        mesh_values: dict[int, dict[str, Any]] = {}
        arrays: dict[int, dict[str, np.ndarray]] = {}
        tangent = declaration_by_id[case_id]
        for mesh in MESH_LEVELS:
            cohort = f"mesh-robustness-cppw{mesh}"
            rows = {role: adapted[(cohort, case_id, role)] for role in EVALUATOR_ROLES}
            s21 = {role: _decode_complex(row["s21"]) for role, row in rows.items()}
            s11 = {role: _decode_complex(row["s11"]) for role, row in rows.items()}
            nominal = 0.5 * (s21["evaluator_nominal_a"] + s21["evaluator_nominal_b"])
            coarse = 0.5 * (
                s21["evaluator_plus_coarse"] - s21["evaluator_minus_coarse"]
            )
            fine = s21["evaluator_plus_fine"] - s21["evaluator_minus_fine"]
            half_errors = []
            for role, epsilon in (
                ("evaluator_minus_fine", -0.5),
                ("evaluator_plus_fine", 0.5),
            ):
                effect = s21[role] - nominal
                half_errors.append(
                    float(
                        np.linalg.norm(effect - epsilon * tangent)
                        / max(
                            float(np.linalg.norm(effect)),
                            abs(epsilon) * float(np.linalg.norm(tangent)),
                            1.0e-15,
                        )
                    )
                )
            mesh_values[mesh] = {
                "mesh_cells_per_wavelength": mesh,
                "pristine_relative_l2_drift": _relative(
                    s21["evaluator_nominal_a"] - s21["evaluator_nominal_b"], nominal
                ),
                "declared_vs_native_fine_tangent_relative_l2_error": _relative(
                    fine - tangent, tangent
                ),
                "coarse_vs_fine_tangent_relative_l2_error": _relative(
                    coarse - fine, fine
                ),
                "signed_half_step_prediction_relative_l2_error_max": max(half_errors),
                "maximum_power_sum_abs_s11_sq_plus_abs_s21_sq": max(
                    float(np.max(np.abs(s11[role]) ** 2 + np.abs(s21[role]) ** 2))
                    for role in EVALUATOR_ROLES
                ),
                "execution_count": len(rows),
            }
            arrays[mesh] = {"nominal": nominal, "coarse": coarse, "fine": fine}
        reference = arrays[40]
        for mesh in MESH_LEVELS:
            mesh_values[mesh].update(
                {
                    "nominal_s21_relative_l2_drift_vs_cppw40": _relative(
                        arrays[mesh]["nominal"] - reference["nominal"],
                        reference["nominal"],
                    ),
                    "coarse_tangent_relative_l2_drift_vs_cppw40": _relative(
                        arrays[mesh]["coarse"] - reference["coarse"],
                        reference["coarse"],
                    ),
                    "fine_tangent_relative_l2_drift_vs_cppw40": _relative(
                        arrays[mesh]["fine"] - reference["fine"], reference["fine"]
                    ),
                }
            )
        conformance_keys = (
            "declared_vs_native_fine_tangent_relative_l2_error",
            "coarse_vs_fine_tangent_relative_l2_error",
            "signed_half_step_prediction_relative_l2_error_max",
        )
        families.append(
            {
                "family": family,
                "operating_point_id": case_id,
                "mesh_results": [mesh_values[mesh] for mesh in MESH_LEVELS],
                "conformance_metric_absolute_range_across_mesh": {
                    key: float(
                        max(mesh_values[mesh][key] for mesh in MESH_LEVELS)
                        - min(mesh_values[mesh][key] for mesh in MESH_LEVELS)
                    )
                    for key in conformance_keys
                },
            }
        )
    body = {
        "schema": ROBUSTNESS_SCHEMA,
        "terminal": "local_native_mesh_robustness_pilot",
        "design": {
            "families": list(FAMILIES),
            "fixed_case_per_family": "case-006",
            "mesh_cells_per_wavelength": list(MESH_LEVELS),
            "roles": list(EVALUATOR_ROLES),
            "physical_solver_execution_count": 54,
            "fixed_port_plane_increment_across_mesh": True,
            "one_factor_at_a_time_mesh_only": True,
        },
        "family_results": families,
        "scope": dict(LOCAL_SCOPE),
        "limitations": [
            "mesh_levels_are_repeated_measures_not_independent_cases",
            "frequency_bins_are_repeated_measures_not_independent_cases",
            "one_fixed_case_per_family_is_not_a_population_sample",
            "no_performance_or_solver_speedup_claim",
        ],
    }
    return {**body, "report_sha256": _sha_yaml(body)}


def _write_or_replay(path: Path, value: Mapping[str, Any], label: str) -> None:
    if path.exists() or path.is_symlink():
        stored = _load_yaml(path, label)
        if protocol.canonical_text(stored) != protocol.canonical_text(value):
            raise NativeStudyCoordinatorError(f"{label} semantic replay mismatch")
    else:
        _atomic_yaml_no_clobber(path, value)


def run_study(config: StudyConfig) -> dict[str, Any]:
    """Prepare, execute/replay, evaluate, and manifest one local study."""

    output, study_spec, declarations, tasks, precommit, sources = _prepare(config)
    if config.prepare_only:
        return {
            "terminal": "precommitted_no_native_execution",
            "output_dir": str(output.resolve()),
            "precommit_sha256": precommit["precommit_sha256"],
            "native_execution_count": 0,
            "publication_authorized": False,
        }

    verified, adapted = _execute_and_replay(output, tasks, config, precommit, sources)
    primary_cohort = PRIMARY_COHORT if config.mode == "full" else SMOKE_COHORT
    primary_tasks = [task for task in tasks if task.cohort == primary_cohort]
    primary_runs = [adapted[task.key] for task in primary_tasks]

    benchmark_report: dict[str, Any] | None = None
    if config.mode == "full":
        if len(primary_runs) != 162:
            raise NativeStudyCoordinatorError("full primary run inventory is not 162")
        benchmark_report = evaluate_native_maxwell_reassembly(
            study_spec, declarations, primary_runs
        )
        replay = replay_native_maxwell_reassembly(
            benchmark_report, study_spec, declarations, primary_runs
        )
        if (
            replay.get("valid") is not True
            or replay.get("publication_authorized") is not False
        ):
            raise NativeStudyCoordinatorError("benchmark semantic replay failed")
        _write_or_replay(
            output / BENCHMARK_REPORT_NAME, benchmark_report, "benchmark report"
        )

    robustness_report: dict[str, Any] | None = None
    if config.include_mesh_robustness:
        robustness_report = _mesh_robustness_report(declarations, adapted)
        _write_or_replay(
            output / ROBUSTNESS_REPORT_NAME,
            robustness_report,
            "mesh robustness report",
        )

    # Freeze all source/runtime bytes again after execution; any mutation while
    # workers ran invalidates the study instead of being silently manifested.
    if protocol.canonical_text(_source_manifest()) != protocol.canonical_text(precommit["source_manifest"]):
        raise NativeStudyCoordinatorError("source bytes changed during study execution")
    runtime = precommit["runtime_manifest"]
    current_runtime = _runtime_manifest(
        _regular_file(runtime["worker_interpreter"]["path"], "worker interpreter"),
        _regular_file(runtime["openems_executable"]["path"], "openEMS executable"),
        _regular_directory(runtime["openems_install_path"], "openEMS install path"),
        _regular_directory(runtime["csxcad_install_path"], "CSXCAD install path"),
    )
    if protocol.canonical_text(current_runtime) != protocol.canonical_text(runtime):
        raise NativeStudyCoordinatorError(
            "runtime bytes changed during study execution"
        )

    run_entries = []
    for task in tasks:
        adapted_path = _run_dir(output, task) / ADAPTED_RUN_NAME
        run_entries.append(
            {
                "cohort": task.cohort,
                "operating_point_id": task.operating_point_id,
                "role": task.role,
                "execution_id": verified[task.key]["execution_id"],
                "worker_report_sha256": verified[task.key]["report_sha256"],
                "adapted_report": _artifact(adapted_path, output),
            }
        )
    body = {
        "schema": MANIFEST_SCHEMA,
        "terminal": (
            "local_native_separate_path_pilot"
            if config.mode == "full"
            else "local_native_smoke_only"
        ),
        "mode": config.mode,
        "primary_study_completed": config.mode == "full",
        "precommit": _artifact(output / PRECOMMIT_NAME, output),
        "study_spec": _artifact(output / SPEC_NAME, output),
        "participant_declarations": _artifact(output / DECLARATIONS_NAME, output),
        "request_set": _artifact(output / REQUESTS_NAME, output),
        "benchmark_report": (
            _artifact(output / BENCHMARK_REPORT_NAME, output)
            if benchmark_report is not None
            else None
        ),
        "mesh_robustness_report": (
            _artifact(output / ROBUSTNESS_REPORT_NAME, output)
            if robustness_report is not None
            else None
        ),
        "primary_physical_case_count": 18 if config.mode == "full" else 1,
        "primary_physical_solver_execution_count": len(primary_runs),
        "mesh_robustness_physical_solver_execution_count": (
            54 if config.include_mesh_robustness else 0
        ),
        "total_physical_solver_execution_count": len(tasks),
        "run_entries": run_entries,
        "source_manifest_sha256": precommit["source_manifest_sha256"],
        "runtime_manifest_sha256": precommit["runtime_manifest_sha256"],
        "scope": dict(LOCAL_SCOPE),
        "limitations": [
            "same_team_local_execution_is_not_independent_evaluator_attestation",
            "production_openems_translator_is_outside_this_research_pilot",
            "native_evidence_is_output_level_and_does_not_export_A_D_C",
            "case_catalog_is_fixed_and_not_a_sampled_population",
            "frequency_signed_endpoint_and_mesh_measurements_are_repeated_measures",
            "shared_openems_backend_does_not_prove_disjoint_implementation_ancestry",
            "no_solver_run_reduction_or_performance_claim",
        ],
    }
    manifest = {**body, "manifest_sha256": _sha_yaml(body)}
    _write_or_replay(output / MANIFEST_NAME, manifest, "study manifest")
    return manifest


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--worker-interpreter", type=Path, required=True)
    parser.add_argument("--openems-executable", type=Path, required=True)
    parser.add_argument("--openems-install-path", type=Path)
    parser.add_argument("--csxcad-install-path", type=Path)
    parser.add_argument("--mode", choices=("full", "smoke"), default="full")
    parser.add_argument("--max-workers", type=int, default=4)
    parser.add_argument("--threads-per-run", type=int, default=1)
    parser.add_argument("--timeout-seconds", type=float, default=900.0)
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--prepare-only", action="store_true")
    parser.add_argument("--include-mesh-robustness", action="store_true")
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    args = _parser().parse_args(argv)
    try:
        result = run_study(
            StudyConfig(
                output_dir=args.output_dir,
                worker_interpreter=args.worker_interpreter,
                openems_executable=args.openems_executable,
                openems_install_path=args.openems_install_path,
                csxcad_install_path=args.csxcad_install_path,
                mode=args.mode,
                max_workers=args.max_workers,
                threads_per_run=args.threads_per_run,
                timeout_seconds=args.timeout_seconds,
                resume=args.resume,
                prepare_only=args.prepare_only,
                include_mesh_robustness=args.include_mesh_robustness,
            )
        )
    except (
        FileExistsError,
        NativeReassemblyError,
        NativeStudyCoordinatorError,
        OSError,
        ValueError,
    ) as error:
        print(
            protocol.canonical_text(
                {
                    "terminal": "native_study_failed_closed",
                    "error": f"{type(error).__name__}:{error}",
                    "publication_authorized": False,
                },
            ),
            file=sys.stderr,
        )
        return 1
    print(protocol.canonical_text(result))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
