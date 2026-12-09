"""Filesystem-bound verification of two independent Hydra-R3D v2 HFSS runs.

The generated HFSS runner intentionally stops at
``native_solve_verified_pending_result_semantics``.  This module is the
independent, no-launch promotion boundary.  It reads only immutable run-root
artifacts, re-hashes every bound input and exported result, reconstructs the
Hydra design contract locally, and then delegates only the declared two-port
Touchstone files to :func:`evaluate_hydra_touchstone`.

The verifier never accepts a caller-provided ``verified`` boolean as proof.
Retained booleans are checked only after the concrete identities, hashes,
native property values, inventories, and numerical records that produced them
have independently recomputed.
"""

from __future__ import annotations

from copy import deepcopy
from dataclasses import dataclass
from datetime import datetime, timezone
from functools import lru_cache
from hashlib import sha256
from metaclaw_core import yaml_io
from metaclaw_hfss.runtime import native_protocol
from .artifact_io import ENCODING, artifact_identity
import math
import os
from pathlib import Path, PurePosixPath
import re
import stat
import sys
from typing import Any, Mapping, Sequence

import numpy as np

from adapters.hfss_adapter import render_hfss_pyaedt_script

from .hydra_r3d import NODE_LABELS
from .hydra_r3d_v2 import (
    generate_hydra_r3d_v2_design,
    hydra_r3d_v2_simir,
    validate_hydra_r3d_v2_construction,
)
from .hydra_r3d_hfss import _diagnostic_simir
from .hydra_r3d_verification import (
    HydraElectricalLimits,
    _db,
    _deembed_wr90_and_fit_modal_phase_gauge,
    _immutable_touchstone,
    _nearest_index,
    canonical_hydra_limits,
    evaluate_hydra_touchstone,
)
from .parallel_paths import synthesize_hydra6, three_path_sparameters


BOUND_VERIFICATION_SCHEMA = "metaclaw.hydra-r3d-bound-fullwave-verification/1.1"
BOUND_RUN_INSPECTION_SCHEMA = "metaclaw.hydra-r3d-bound-run-inspection/1.1"
BOUND_DIAGNOSTIC_SCHEMA = "metaclaw.hydra-r3d-bound-diagnostic-evaluation/1.1"
BOUND_INPUT_MANIFEST_SCHEMA = "metaclaw.hfss_bound_input_manifest/3.0"
BOUND_RUNTIME_BOOTSTRAP_SCHEMA = "metaclaw.hfss_bound_runtime_bootstrap/2.0"
RUN_REPORT_SCHEMA = "metaclaw.hfss_generated_runner_report/3.0"
OUTPUT_MANIFEST_SCHEMA = "metaclaw.hfss_output_manifest/3.0"
LICENSE_SCHEMA = "metaclaw.hfss_v242_powershell_license_gate/2.0"
CHECKPOINT_SCHEMA = "metaclaw.hfss_pre_solve_checkpoint/1.0"
POST_BOOLEAN_SCHEMA = "metaclaw.hfss_hydra_v2_post_boolean_geometry/1.0"
NATIVE_PORT_SCHEMA = "metaclaw.hfss_native_wave_port_readback/1.0"

EXACT_AEDT_PATH = r"C:\Program Files\AnsysEM\v242\Win64\ansysedt.exe"
EXACT_AEDT_FILE_VERSION = "2024.2.0.1"
EXACT_AEDT_SHA256 = (
    "f00687e00a7e6b7518bba2a23af542d509709839f1dbb1d80cbec95dd6731199"
)
EXACT_LICENSE_CLIENT_PATH = (
    r"C:\Program Files\ANSYS Inc\v242\licensingclient\winx64\ansysli_util.exe"
)
EXACT_LICENSE_CLIENT_FILE_VERSION = "2024.2.0.0"
EXACT_LICENSE_CLIENT_SHA256 = (
    "7364e19b5fc9a75e86291228525b1f4907aa9681368989eebd156bc97a9dcb19"
)
EXACT_RUNTIME_EXCEPTION_POLICY = (
    "aedt-v242-base-2024.2.0.1-local-loopback-explicit-exception-v1"
)
EXACT_COM_RUNTIME_EXCEPTION_POLICY = (
    "aedt-v242-base-2024.2.0.1-local-dotnet-com-explicit-exception-v1"
)
GRPC_TRANSPORT = "grpc_plaintext_loopback"
COM_TRANSPORT = "dotnet_com_local_process"
COM_PROCESS_OWNERSHIP_SCHEMA = "metaclaw.hfss_owned_aedt_com_session/1.0"
EXACT_CORE_COM_SCRIPTING_DLL = (
    r"C:\Program Files\AnsysEM\v242\Win64\Ansys.Ansoft.CoreCOMScripting.dll"
)
EXACT_CORE_COM_SCRIPTING_DLL_SHA256 = (
    "93aada6576f54b43cd10b02832e029b63ad24b79c6b354fcb9d92d60f3378cd7"
)
EXACT_AEDT_COM_PROGID = "Ansoft.ElectronicsDesktop.2024.2"
EXACT_AEDT_COM_CLSID = "{24250A93-D758-44BA-B64E-670E26ECCB98}"
COM_PROBE_PYTHON_ENV = "METACLAW_HYDRA_COM_PROBE_PYTHON"


def _resolve_com_probe_python(
    *,
    environ: Mapping[str, str] | None = None,
    fallback_executable: str | Path | None = None,
) -> str:
    """Resolve the interpreter identity required by the COM-probe evidence.

    A verifier normally expects the probe to have used its own interpreter.
    An operator verifying evidence created by a separate, reviewed interpreter
    may pin that executable explicitly through ``COM_PROBE_PYTHON_ENV``.  Both
    routes resolve an existing regular file so exact-path evidence comparison
    remains fail closed without embedding a developer-specific source path.
    """

    active_environment = os.environ if environ is None else environ
    configured = active_environment.get(COM_PROBE_PYTHON_ENV)
    selected = (
        configured.strip()
        if isinstance(configured, str) and configured.strip()
        else str(sys.executable if fallback_executable is None else fallback_executable)
    )
    candidate = Path(selected).expanduser()
    if not candidate.is_absolute():
        raise ValueError(
            f"{COM_PROBE_PYTHON_ENV} must identify an absolute Python executable path"
        )
    try:
        resolved = candidate.resolve(strict=True)
    except OSError as exc:
        raise ValueError(
            f"{COM_PROBE_PYTHON_ENV} must identify an existing Python executable"
        ) from exc
    if not resolved.is_file():
        raise ValueError(
            f"{COM_PROBE_PYTHON_ENV} must identify an existing regular file"
        )
    return str(resolved)


EXACT_COM_PROBE_PYTHON = _resolve_com_probe_python()
COM_IMPORT_PROBE_SCHEMA = "metaclaw.hfss_dotnet_com_import_probe/2.0"
REQUIRED_FEATURES = ("electronics_desktop", "elec_solve_hfss")
MAX_YAML_BYTES = 128 * 1024 * 1024
MAX_BOUND_MEMBER_BYTES = 64 * 1024 * 1024
MAX_ARTIFACT_BYTES = 256 * 1024 * 1024
MAX_RUN_TREE_ENTRIES = 250_000

REQUIRED_BOUND_MEMBERS = frozenset(
    {
        "bootstrap/bound_runtime_bootstrap.py",
        "hfss/adapter-manifest.yaml",
        "hfss/hydra-v2-design.yaml",
        "hfss/runner.py",
        "hfss/scripts/hfss_run_gates.py",
        "hfss/simir.schema.yaml",
        "hfss/simir_input.yaml",
        "license/lib/HfssV242LicenseGate.psm1",
        "license/license_gate_v242.ps1",
    }
)


class HydraBoundEvidenceError(ValueError):
    """Raised when retained evidence is unsafe, unbound, or self-inconsistent."""


def _require(condition: Any, message: str) -> None:
    if not condition:
        raise HydraBoundEvidenceError(message)


def _canonical_bytes(value: Any) -> bytes:
    return native_protocol.canonical_bytes(value)


def _canonical_sha256(value: Any) -> str:
    return native_protocol.canonical_sha256(value)


def _is_sha256(value: Any) -> bool:
    return isinstance(value, str) and re.fullmatch(r"[0-9a-f]{64}", value) is not None


def _is_reparse(path: Path) -> bool:
    try:
        metadata = path.lstat()
    except OSError:
        return False
    return path.is_symlink() or bool(
        int(getattr(metadata, "st_file_attributes", 0)) & 0x400
    )


def _same_path(left: str | Path, right: str | Path) -> bool:
    try:
        return os.path.normcase(str(Path(left).resolve(strict=False))) == os.path.normcase(
            str(Path(right).resolve(strict=False))
        )
    except (OSError, TypeError, ValueError):
        return False


def _within(path: Path, root: Path) -> bool:
    try:
        path.resolve(strict=False).relative_to(root.resolve(strict=True))
        return True
    except (OSError, ValueError):
        return False


def _scan_for_reparse_points(root: Path) -> None:
    count = 0
    for directory, directories, filenames in os.walk(root, followlinks=False):
        for name in [*directories, *filenames]:
            count += 1
            _require(count <= MAX_RUN_TREE_ENTRIES, "run tree exceeds the bounded verifier inventory")
            candidate = Path(directory) / name
            _require(not _is_reparse(candidate), f"run tree contains a symlink/reparse point: {candidate}")


def _stable_bytes(
    path: Path,
    *,
    maximum_bytes: int,
    required_root: Path | None = None,
) -> tuple[bytes, dict[str, Any]]:
    _require(path.exists(), f"required evidence file is missing: {path}")
    _require(not _is_reparse(path), f"evidence file is symlink/reparse-backed: {path}")
    metadata_before = path.stat()
    _require(stat.S_ISREG(metadata_before.st_mode), f"evidence path is not a regular file: {path}")
    _require(
        0 < metadata_before.st_size <= maximum_bytes,
        f"evidence file size is outside its bounded range: {path}",
    )
    if required_root is not None:
        _require(_within(path, required_root), f"evidence path escapes its run directory: {path}")
    first = path.read_bytes()
    metadata_middle = path.stat()
    second = path.read_bytes()
    metadata_after = path.stat()
    signature = lambda item: (
        int(item.st_size),
        int(item.st_mtime_ns),
        int(getattr(item, "st_ino", 0)),
    )
    _require(
        signature(metadata_before) == signature(metadata_middle) == signature(metadata_after)
        and first == second
        and len(first) == metadata_before.st_size,
        f"evidence file changed while read: {path}",
    )
    return first, {
        "path": str(path.resolve(strict=True)),
        "size_bytes": len(first),
        "sha256": sha256(first).hexdigest(),
        "mtime_ns": int(metadata_after.st_mtime_ns),
    }


def _read_yaml(path: Path, *, required_root: Path, maximum_bytes: int = MAX_YAML_BYTES) -> tuple[dict[str, Any], dict[str, Any]]:
    _require(path.suffix.lower() in {".yaml", ".yml"}, "Current evidence requires a YAML filename")
    raw, attestation = _stable_bytes(path, maximum_bytes=maximum_bytes, required_root=required_root)
    try:
        value = yaml_io.loads(raw, max_bytes=maximum_bytes)
    except (UnicodeError, ValueError) as exc:
        raise HydraBoundEvidenceError(f"evidence YAML is invalid: {path}") from exc
    _require(isinstance(value, dict), f"evidence YAML root must be a mapping: {path}")
    return value, attestation


def _safe_relative(value: Any) -> PurePosixPath:
    _require(isinstance(value, str) and value and "\\" not in value, "bound relative path is invalid")
    relative = PurePosixPath(value)
    _require(
        not relative.is_absolute()
        and ".." not in relative.parts
        and all(part not in {"", "."} and ":" not in part for part in relative.parts)
        and relative.as_posix() == value,
        f"bound relative path is unsafe or noncanonical: {value!r}",
    )
    return relative


def _finite(value: Any) -> bool:
    return isinstance(value, (int, float)) and not isinstance(value, bool) and math.isfinite(float(value))


def _finite_vector(value: Any, length: int) -> bool:
    return isinstance(value, (list, tuple)) and len(value) == length and all(
        _finite(item) for item in value
    )


def _close(left: Any, right: Any, tolerance: float = 1.0e-9) -> bool:
    return _finite(left) and _finite(right) and abs(float(left) - float(right)) <= tolerance


def _int_equal(value: Any, expected: int) -> bool:
    if isinstance(value, bool):
        return False
    try:
        return int(value) == expected
    except (TypeError, ValueError, OverflowError):
        return False


def _parse_utc(value: Any, label: str) -> datetime:
    _require(isinstance(value, str) and value.strip(), f"{label} timestamp is missing")
    try:
        parsed = datetime.fromisoformat(value.replace("Z", "+00:00"))
    except ValueError as exc:
        raise HydraBoundEvidenceError(f"{label} timestamp is invalid") from exc
    _require(parsed.tzinfo is not None, f"{label} timestamp is timezone-naive")
    return parsed.astimezone(timezone.utc)


def _normalized_status(value: Any) -> str:
    return " ".join(str(value or "").split()).casefold()


def _gate(name: str, passed: bool, **evidence: Any) -> dict[str, Any]:
    return {"name": name, "passed": bool(passed), "evidence": evidence}


@lru_cache(maxsize=1)
def _canonical_case() -> tuple[dict[str, Any], dict[str, Any], dict[str, Any]]:
    design_object = generate_hydra_r3d_v2_design()
    design = design_object.to_dict()
    construction = validate_hydra_r3d_v2_construction(design_object)
    _require(construction.get("passed") is True, "local canonical Hydra v2 construction is invalid")
    production = hydra_r3d_v2_simir(design_object, profile="production")
    diagnostic = hydra_r3d_v2_simir(design_object, profile="diagnostic")
    return design, production, diagnostic


def _mesh_records(simir: Mapping[str, Any]) -> dict[str, dict[str, Any]]:
    studies = simir.get("studies")
    _require(isinstance(studies, list) and len(studies) == 1, "Hydra SimIR must contain exactly one study")
    mesh = studies[0].get("mesh") if isinstance(studies[0], Mapping) else None
    refinements = mesh.get("local_refinements") if isinstance(mesh, Mapping) else None
    _require(isinstance(refinements, list) and refinements, "Hydra SimIR mesh refinements are missing")
    records: dict[str, dict[str, Any]] = {}
    for item in refinements:
        _require(isinstance(item, dict), "Hydra mesh refinement is not an object")
        identifier = item.get("id")
        _require(isinstance(identifier, str) and identifier not in records, "Hydra mesh IDs are empty or duplicated")
        maximum = item.get("max_length")
        _require(
            isinstance(maximum, Mapping)
            and maximum.get("unit") == "mm"
            and _finite(maximum.get("value"))
            and float(maximum["value"]) > 0.0,
            f"Hydra mesh refinement {identifier!r} has no positive mm length",
        )
        _require(item.get("maximum_elements") is None, "Hydra mesh element ceiling must remain disabled")
        records[identifier] = item
    return records


def _classify_and_verify_simir(simir: dict[str, Any]) -> tuple[str, dict[str, float]]:
    _, production, diagnostic = _canonical_case()
    # The currently shipped case-source builder retains the exact canonical
    # diagnostic SimIR under a second, hash-bound execution-admission envelope.
    # Comparing only to ``hydra_r3d_v2_simir(..., profile="diagnostic")`` would
    # therefore reject the actual immutable snapshot layout.  Rebuild the
    # envelope locally as well so neither its source hashes nor its gate roster
    # are trusted merely because the retained JSON asserts them.
    if simir in (diagnostic, _diagnostic_simir(diagnostic)):
        values = {
            key: float(value["max_length"]["value"])
            for key, value in _mesh_records(simir).items()
        }
        return "diagnostic_interpolating", values

    actual_mesh = _mesh_records(simir)
    expected_mesh = _mesh_records(production)
    _require(set(actual_mesh) == set(expected_mesh), "production mesh refinement roster drift")
    normalized = deepcopy(simir)
    normalized_mesh = _mesh_records(normalized)
    values: dict[str, float] = {}
    for identifier, expected in expected_mesh.items():
        actual = actual_mesh[identifier]
        actual_value = float(actual["max_length"]["value"])
        expected_value = float(expected["max_length"]["value"])
        _require(
            0.0 < actual_value <= expected_value,
            f"production/fine mesh {identifier!r} is coarser than the reviewed production policy",
        )
        values[identifier] = actual_value
        normalized_mesh[identifier]["max_length"]["value"] = expected_value
    _require(normalized == production, "Hydra production SimIR drift outside approved mesh-length tightening")
    sweeps = production["studies"][0]["sweeps"]
    _require(
        len(sweeps) == 5
        and [item.get("name") for item in sweeps]
        == ["HydraWide", "HydraNotch1", "HydraNotch2", "HydraNotch3", "HydraNotch4"]
        and all(item.get("sweep_type") == "Discrete" for item in sweeps),
        "local production sweep contract drift",
    )
    return "production_discrete", values


def _verify_snapshot(run_root: Path) -> dict[str, Any]:
    runtime_root = run_root / "bound-runtime"
    _require(runtime_root.is_dir() and not _is_reparse(runtime_root), "bound-runtime directory is missing or unsafe")
    manifest_path = runtime_root / "bound-input-manifest.yaml"
    manifest, manifest_file = _read_yaml(manifest_path, required_root=runtime_root)
    _require(
        set(manifest) == {"schema", "encoding", "entrypoint", "python_import_root", "files"},
        "bound-input manifest key-set drift",
    )
    _require(manifest.get("schema") == BOUND_INPUT_MANIFEST_SCHEMA and manifest.get("encoding") == native_protocol.ENCODING, "bound-input manifest schema drift")
    _require(
        manifest.get("entrypoint") == "hfss/runner.py"
        and manifest.get("python_import_root") == "hfss",
        "bound-input execution layout drift",
    )
    files = manifest.get("files")
    _require(isinstance(files, dict) and REQUIRED_BOUND_MEMBERS.issubset(files), "bound-input member roster is incomplete")
    _require(len(files) == len(set(str(key).casefold() for key in files)), "bound-input paths collide case-insensitively")

    verified: dict[str, dict[str, Any]] = {}
    for relative_name in sorted(files):
        relative = _safe_relative(relative_name)
        expected_hash = files[relative_name]
        _require(_is_sha256(expected_hash), f"bound member hash is malformed: {relative_name}")
        member = runtime_root.joinpath(*relative.parts)
        raw, attestation = _stable_bytes(
            member, maximum_bytes=MAX_BOUND_MEMBER_BYTES, required_root=runtime_root
        )
        _require(attestation["sha256"] == expected_hash, f"bound member SHA-256 drift: {relative_name}")
        verified[relative_name] = attestation

    actual_files = {
        item.relative_to(runtime_root).as_posix()
        for item in runtime_root.rglob("*")
        if item.is_file()
    }
    expected_files = set(files) | {"bound-input-manifest.yaml"}
    _require(actual_files == expected_files, "bound-runtime contains missing or unmanifested files")
    manifest_sha = _canonical_sha256(manifest)

    bootstrap_path = run_root / "evidence" / "bound-runtime-bootstrap.yaml"
    bootstrap, bootstrap_file = _read_yaml(bootstrap_path, required_root=run_root)
    _require(bootstrap.get("schema") == BOUND_RUNTIME_BOOTSTRAP_SCHEMA and bootstrap.get("encoding") == native_protocol.ENCODING, "bootstrap evidence schema drift")
    _require(
        bootstrap.get("accepted") is True
        and _same_path(bootstrap.get("root", ""), runtime_root)
        and _same_path(bootstrap.get("manifest_path", ""), manifest_path)
        and bootstrap.get("manifest") == manifest
        and bootstrap.get("manifest_sha256") == manifest_sha,
        "bootstrap evidence root/manifest binding drift",
    )
    bootstrap_files = bootstrap.get("files")
    _require(isinstance(bootstrap_files, dict) and set(bootstrap_files) == set(verified), "bootstrap file roster drift")
    for relative_name, attestation in verified.items():
        retained = bootstrap_files.get(relative_name)
        _require(
            isinstance(retained, Mapping)
            and retained.get("sha256") == attestation["sha256"]
            and retained.get("size_bytes") == attestation["size_bytes"]
            and _same_path(retained.get("path", ""), attestation["path"]),
            f"bootstrap member binding drift: {relative_name}",
        )

    runner = verified["hfss/runner.py"]
    trusted_runner = render_hfss_pyaedt_script().encode("utf-8")
    _require(
        runner["sha256"] == sha256(trusted_runner).hexdigest()
        and runner["size_bytes"] == len(trusted_runner),
        "bound runner is not the current trusted HfssPyaedtAdapter rendering",
    )
    return {
        "runtime_root": runtime_root,
        "manifest": manifest,
        "manifest_sha256": manifest_sha,
        "manifest_file": manifest_file,
        "files": verified,
        "bootstrap": bootstrap,
        "bootstrap_file": bootstrap_file,
    }


def _verify_design_and_simir(snapshot: Mapping[str, Any]) -> dict[str, Any]:
    runtime_root = Path(snapshot["runtime_root"])
    design_path = runtime_root / "hfss" / "hydra-v2-design.yaml"
    simir_path = runtime_root / "hfss" / "simir_input.yaml"
    adapter_path = runtime_root / "hfss" / "adapter-manifest.yaml"
    design, design_file = _read_yaml(design_path, required_root=runtime_root)
    simir, simir_file = _read_yaml(simir_path, required_root=runtime_root)
    adapter, adapter_file = _read_yaml(adapter_path, required_root=runtime_root)

    canonical_design, _, _ = _canonical_case()
    _require(design == canonical_design, "bound Hydra v2 design differs from local deterministic reconstruction")
    geometry = design.get("geometry")
    circuit_payload = design.get("circuit_payload")
    _require(isinstance(geometry, dict) and isinstance(circuit_payload, dict), "Hydra design hash payloads are missing")
    geometry_sha = artifact_identity(geometry)
    circuit_sha = artifact_identity(circuit_payload)
    _require(
        design.get("geometry_sha256") == geometry_sha
        and design.get("circuit_design_sha256") == circuit_sha,
        "Hydra design circuit/geometry self-hash drift",
    )

    labels = tuple(NODE_LABELS)
    matrix = design.get("circuit_matrix")
    _require(
        isinstance(matrix, list)
        and len(matrix) == len(labels)
        and all(isinstance(row, list) and len(row) == len(labels) for row in matrix),
        "Hydra circuit matrix shape drift",
    )
    active_edges = {
        tuple(sorted((labels[i], labels[j])))
        for i in range(len(labels))
        for j in range(i + 1, len(labels))
        if _finite(matrix[i][j]) and abs(float(matrix[i][j])) > 1.0e-10
    }
    bindings = design.get("coupling_bindings")
    boxes = {
        item.get("id")
        for item in geometry.get("air_void_primitives", [])
        if isinstance(item, Mapping)
    }
    _require(isinstance(bindings, list) and len(bindings) == 12, "Hydra must retain exactly 12 bindings")
    bound_edges: set[tuple[str, str]] = set()
    feature_ids: set[str] = set()
    for item in bindings:
        _require(isinstance(item, Mapping), "Hydra coupling binding is malformed")
        edge = item.get("circuit_edge")
        feature = item.get("physical_feature_id") or item.get("feature_id")
        _require(
            isinstance(edge, list)
            and len(edge) == 2
            and all(value in labels for value in edge)
            and isinstance(feature, str)
            and feature in boxes,
            "Hydra coupling binding edge/feature drift",
        )
        normalized = tuple(sorted((edge[0], edge[1])))
        _require(normalized not in bound_edges and feature not in feature_ids, "Hydra binding is duplicated")
        bound_edges.add(normalized)
        feature_ids.add(feature)
        i, j = labels.index(edge[0]), labels.index(edge[1])
        _require(
            _finite(item.get("normalized_matrix_value"))
            and _close(item["normalized_matrix_value"], matrix[i][j], 1.0e-12),
            "Hydra binding matrix value drift",
        )
    _require(bound_edges == active_edges and len(active_edges) == 12, "Hydra active circuit edges are not exactly bound")

    profile, mesh_values = _classify_and_verify_simir(simir)
    bindings_meta = simir.get("metadata", {}).get("bindings", {})
    _require(
        bindings_meta.get("artifact_id") == design.get("artifact_id")
        and bindings_meta.get("circuit_design_sha256") == circuit_sha
        and bindings_meta.get("geometry_sha256") == geometry_sha,
        "Hydra SimIR/design binding drift",
    )

    _require(adapter.get("schema_version") == "3.0" and adapter.get("encoding") == native_protocol.ENCODING, "adapter manifest schema version drift")
    adapter_bindings = adapter.get("bindings")
    _require(isinstance(adapter_bindings, Mapping), "adapter manifest bindings are missing")
    for key, relative_name in (
        ("generated_runner", "hfss/runner.py"),
        ("simir_input", "hfss/simir_input.yaml"),
    ):
        retained = adapter_bindings.get(key)
        observed = snapshot["files"][relative_name]
        _require(
            isinstance(retained, Mapping)
            and retained.get("sha256") == observed["sha256"]
            and retained.get("size_bytes") == observed["size_bytes"],
            f"adapter {key} binding drift",
        )
    exception = adapter.get("case_runtime_exception")
    _require(isinstance(exception, Mapping), "adapter exact-runtime exception is missing")
    policy_id = exception.get("policy_id")
    if policy_id == EXACT_RUNTIME_EXCEPTION_POLICY:
        _require(
            exception.get("aedt_file_version") == EXACT_AEDT_FILE_VERSION
            and exception.get("aedt_sha256") == EXACT_AEDT_SHA256
            and exception.get("loopback_only") is True
            and exception.get("legacy_com_forbidden") is True,
            "adapter exact gRPC-runtime exception drift",
        )
        transport = GRPC_TRANSPORT
    elif policy_id == EXACT_COM_RUNTIME_EXCEPTION_POLICY:
        _require(
            exception.get("aedt_file_version") == EXACT_AEDT_FILE_VERSION
            and exception.get("aedt_sha256") == EXACT_AEDT_SHA256
            and exception.get("transport") == COM_TRANSPORT
            and exception.get("standard_production_compliant") is False
            and exception.get("legacy_transport") is True
            and exception.get("bare_desktop_before_project_required") is True
            and exception.get("explicit_opt_in_required") is True
            and exception.get("legacy_com_environment_switch_forbidden") is True
            and exception.get("legacy_grpc_args_forbidden") is True
            and exception.get("owned_tcp_listeners_forbidden") is True,
            "adapter exact DotNet COM-runtime exception drift",
        )
        transport = COM_TRANSPORT
    else:
        raise HydraBoundEvidenceError("adapter selected an unreviewed runtime exception")
    return {
        "design": design,
        "design_file": design_file,
        "simir": simir,
        "simir_file": simir_file,
        "simir_canonical_sha256": _canonical_sha256(simir),
        "adapter": adapter,
        "adapter_file": adapter_file,
        "profile": profile,
        "mesh_values_mm": mesh_values,
        "geometry_sha256": geometry_sha,
        "circuit_sha256": circuit_sha,
        "active_edges": sorted(active_edges),
        "physical_feature_ids": sorted(feature_ids),
        "transport": transport,
        "transport_exception_policy_id": policy_id,
    }


def _verify_report_bound_runtime(
    report: Mapping[str, Any], snapshot: Mapping[str, Any], case: Mapping[str, Any]
) -> None:
    retained = report.get("bound_runtime")
    _require(isinstance(retained, Mapping), "run report bound-runtime evidence is missing")
    _require(
        retained.get("schema") == BOUND_RUNTIME_BOOTSTRAP_SCHEMA
        and retained.get("accepted") is True
        and _same_path(retained.get("root", ""), snapshot["runtime_root"])
        and retained.get("manifest") == snapshot["manifest"]
        and retained.get("manifest_sha256") == snapshot["manifest_sha256"],
        "run report bound-runtime manifest drift",
    )
    files = retained.get("files")
    _require(isinstance(files, Mapping) and set(files) == set(snapshot["files"]), "run report bound file roster drift")
    for name, observed in snapshot["files"].items():
        item = files.get(name)
        _require(
            isinstance(item, Mapping)
            and item.get("sha256") == observed["sha256"]
            and item.get("size_bytes") == observed["size_bytes"]
            and _same_path(item.get("path", ""), observed["path"]),
            f"run report bound member drift: {name}",
        )
    _require(
        retained.get("module_origins")
        == {"__main__": snapshot["files"]["hfss/runner.py"]["path"]},
        "executed HFSS module origin escaped the bound snapshot",
    )
    validation = retained.get("simir_validation")
    _require(
        isinstance(validation, Mapping)
        and validation.get("schema") == "metaclaw.hfss_bound_simir_validation/1.0"
        and validation.get("accepted") is True
        and validation.get("error_count") == 0
        and validation.get("simir_sha256") == case["simir_canonical_sha256"]
        and validation.get("schema_sha256") == snapshot["files"]["hfss/simir.schema.yaml"]["sha256"]
        and _same_path(validation.get("schema_path", ""), Path(snapshot["runtime_root"]) / "hfss" / "simir.schema.yaml"),
        "bound SimIR validation binding drift",
    )
    design_binding = retained.get("hydra_v2_design_binding")
    expected_edges = [list(item) for item in case["active_edges"]]
    _require(
        isinstance(design_binding, Mapping)
        and design_binding.get("schema") == "metaclaw.hydra-r3d-hfss-design-binding/1.1"
        and design_binding.get("accepted") is True
        and _same_path(
            design_binding.get("design_path", ""),
            Path(snapshot["runtime_root"]) / "hfss" / "hydra-v2-design.yaml",
        )
        and design_binding.get("design_file_sha256") == case["design_file"]["sha256"]
        and design_binding.get("artifact_id") == case["design"].get("artifact_id")
        and design_binding.get("circuit_design_sha256") == case["circuit_sha256"]
        and design_binding.get("geometry_sha256") == case["geometry_sha256"]
        and design_binding.get("coupling_binding_count") == 12
        and design_binding.get("circuit_edges") == expected_edges
        and design_binding.get("physical_feature_ids") == case["physical_feature_ids"],
        "run report Hydra design binding drift",
    )


def _verify_path_gate(run_root: Path, report: Mapping[str, Any]) -> dict[str, Any]:
    path_record, path_file = _read_yaml(
        run_root / "evidence" / "path-budget.yaml", required_root=run_root
    )
    project_path = run_root / "project" / "hydra-r3d.aedt"
    projected = (
        project_path.with_suffix(project_path.suffix + "results")
        / "HFSSDesign1.results"
        / "DV16_S15_V99_F99"
        / "matrixReordering_1x1_CotreeOff_Full.datx"
    )
    expected = {
        "project_path": str(project_path.resolve(strict=False)),
        "projected_deep_result_path": str(projected.resolve(strict=False)),
        "projected_deep_result_path_length": len(str(projected.resolve(strict=False))),
        "safe_result_path_limit": 240,
    }
    _require(path_record.get("schema") == "metaclaw.hfss_windows_result_path_gate/1.0", "path-budget schema drift")
    _require(
        path_record.get("accepted") is True
        and _same_path(path_record.get("project_path", ""), expected["project_path"])
        and _same_path(path_record.get("projected_deep_result_path", ""), expected["projected_deep_result_path"])
        and path_record.get("projected_deep_result_path_length") == expected["projected_deep_result_path_length"]
        and path_record.get("safe_result_path_limit") == 240
        and path_record.get("headroom") == 240 - expected["projected_deep_result_path_length"]
        and expected["projected_deep_result_path_length"] <= 240,
        "path-budget evidence does not recompute",
    )
    retained = report.get("path_gate")
    _require(
        isinstance(retained, Mapping)
        and retained.get("accepted") is True
        and _same_path(retained.get("project_path", ""), project_path)
        and retained.get("design_name") == "HFSSDesign1"
        and retained.get("projected_deep_result_path_length") == expected["projected_deep_result_path_length"],
        "run report path-gate binding drift",
    )
    return {"record": path_record, "file": path_file}


def _verify_authorization(
    run_root: Path, run_id: str, manifest_sha: str, policy_id: str
) -> tuple[dict[str, Any], dict[str, Any]]:
    authorization, attestation = _read_yaml(
        run_root / "evidence" / "launch-authorization.yaml", required_root=run_root
    )
    _require(
        authorization.get("schema") == "metaclaw.hydra-r3d-hfss-launch-authorization/1.1" and authorization.get("encoding") == native_protocol.ENCODING
        and authorization.get("accepted") is True
        and authorization.get("run_id") == run_id
        and authorization.get("bound_input_manifest_sha256") == manifest_sha
        and authorization.get("authorized_scope")
        == "one_exact_local_v242_base_hydra_v2_diagnostic_solve"
        and authorization.get("transport_exception_policy_id") == policy_id
        and authorization.get("standard_production_compliant") is False
        and _is_sha256(authorization.get("authorization_note_sha256"))
        and isinstance(authorization.get("authorization_note_length"), int)
        and authorization["authorization_note_length"] > 0,
        "launch authorization is missing or cross-run",
    )
    _parse_utc(authorization.get("created_at_utc"), "authorization")
    return authorization, attestation


def _verify_license(
    run_root: Path,
    report: Mapping[str, Any],
    run_id: str,
    manifest_sha: str,
    runner_sha: str,
    authorization: Mapping[str, Any],
    policy_id: str,
) -> dict[str, Any]:
    license_path = run_root / "evidence" / "license-gate-v242.yaml"
    license_report, license_file = _read_yaml(license_path, required_root=run_root)
    binding = {"run_id": run_id, "input_sha256": manifest_sha, "runner_sha256": runner_sha}
    _require(
        license_report.get("schema") == LICENSE_SCHEMA and license_report.get("encoding") == native_protocol.ENCODING
        and license_report.get("success") is True
        and license_report.get("status") == "passed"
        and license_report.get("launch_performed") is False
        and license_report.get("license_checkout_performed") is True
        and license_report.get("run_binding") == binding
        and license_report.get("required_features") == list(REQUIRED_FEATURES),
        "fresh positive license report failed its run binding",
    )
    identity = license_report.get("binary_identity")
    _require(
        isinstance(identity, Mapping)
        and os.path.normcase(str(identity.get("aedt_path"))) == os.path.normcase(EXACT_AEDT_PATH)
        and identity.get("aedt_file_version") == EXACT_AEDT_FILE_VERSION
        and identity.get("aedt_sha256") == EXACT_AEDT_SHA256
        and os.path.normcase(str(identity.get("client_path")))
        == os.path.normcase(EXACT_LICENSE_CLIENT_PATH)
        and identity.get("client_file_version") == EXACT_LICENSE_CLIENT_FILE_VERSION
        and identity.get("client_sha256") == EXACT_LICENSE_CLIENT_SHA256,
        "license report binary identity is not the exact installed v242 tuple",
    )
    version = license_report.get("version_probe")
    _require(
        isinstance(version, Mapping)
        and version.get("ready") is True
        and version.get("exit_code") == 0
        and version.get("has_2024_2_token") is True
        and version.get("has_2024_r2_token") is True
        and _is_sha256(version.get("output_sha256")),
        "license client version probe is not concrete positive evidence",
    )
    checkouts = license_report.get("checkouts")
    _require(
        isinstance(checkouts, list)
        and [item.get("feature") for item in checkouts if isinstance(item, Mapping)]
        == list(REQUIRED_FEATURES),
        "license checkout feature roster drift",
    )
    probe_started = _parse_utc(license_report.get("started_at_utc"), "license start")
    previous_finish = probe_started
    for feature, checkout in zip(REQUIRED_FEATURES, checkouts):
        _require(
            isinstance(checkout, Mapping)
            and checkout.get("feature") == feature
            and checkout.get("ready") is True
            and checkout.get("reason") == "positive_v242_test_checkout"
            and checkout.get("exit_code") == 0
            and checkout.get("out_record_present") is True
            and checkout.get("feature_record_present") is True
            and checkout.get("error_text_present") is False
            and _is_sha256(checkout.get("output_sha256")),
            f"license checkout evidence is incomplete for {feature}",
        )
        checkout_started = _parse_utc(
            checkout.get("started_at_utc"), f"{feature} checkout start"
        )
        checkout_finished = _parse_utc(
            checkout.get("finished_at_utc"), f"{feature} checkout finish"
        )
        _require(
            previous_finish <= checkout_started <= checkout_finished,
            f"license checkout timestamps are inverted for {feature}",
        )
        previous_finish = checkout_finished
    _require(
        license_report.get("post_probe_client_processes") == []
        and license_report.get("client_release_verified") is True,
        "license client release was not concretely clean",
    )
    completed = _parse_utc(license_report.get("completed_at_utc"), "license completion")
    launch_before = _parse_utc(license_report.get("launch_before_utc"), "license launch deadline")
    started = _parse_utc(report.get("started_at"), "runner start")
    authorized_at = _parse_utc(authorization.get("created_at_utc"), "authorization")
    _require(
        _same_path(license_report.get("report_path", ""), license_path)
        and authorized_at <= probe_started <= previous_finish <= completed <= started < launch_before,
        "license gate was stale, path-unbound, or temporally cross-run",
    )

    retained = report.get("license_gate")
    _require(
        isinstance(retained, Mapping)
        and retained.get("schema") == LICENSE_SCHEMA
        and retained.get("accepted") is True
        and _same_path(retained.get("path", ""), license_path)
        and retained.get("sha256") == license_file["sha256"]
        and retained.get("run_binding") == binding
        and retained.get("binary_identity") == identity
        and retained.get("required_features") == list(REQUIRED_FEATURES)
        and retained.get("checkouts") == checkouts
        and retained.get("launch_before_utc") == license_report.get("launch_before_utc")
        and retained.get("transport_exception_policy_id") == policy_id
        and retained.get("standard_production_compliant") is False,
        "runner-retained license evidence is not byte/run bound",
    )
    return {"record": license_report, "file": license_file, "completed": completed, "launch_before": launch_before}


def _verify_com_import_probe(
    run_root: Path,
    report: Mapping[str, Any],
    run_id: str,
    manifest_sha: str,
    runner_sha: str,
    authorization: Mapping[str, Any],
    license_evidence: Mapping[str, Any],
) -> None:
    probe_path = run_root / "evidence" / "com-runtime-import-probe.yaml"
    standalone, standalone_file = _read_yaml(probe_path, required_root=run_root)
    probe = standalone.get("probe")
    checks = probe.get("checks") if isinstance(probe, Mapping) else None
    methods = probe.get("methods") if isinstance(probe, Mapping) else None
    required_checks = {
        "python_exact",
        "dll_sha256_exact",
        "assembly_full_name_exact",
        "namespace_imported",
        "wrapper_type_exact",
        "create_object_new_boolean_exact",
        "create_object_string_exact",
        "no_ansys_process_before",
        "no_ansys_process_after",
        "legacy_grpc_environment_absent",
        "legacy_com_environment_absent",
    }
    expected_methods = [
        {"name": "CreateObject", "parameter_types": ["System.String"]},
        {"name": "CreateObjectNew", "parameter_types": ["System.Boolean"]},
    ]
    _require(
        standalone.get("schema") == COM_IMPORT_PROBE_SCHEMA
        and standalone.get("accepted") is True
        and standalone.get("run_id") == run_id
        and standalone.get("bound_input_manifest_sha256") == manifest_sha
        and standalone.get("runner_sha256") == runner_sha
        and standalone.get("transport_exception_policy_id")
        == EXACT_COM_RUNTIME_EXCEPTION_POLICY
        and standalone.get("standard_production_compliant") is False
        and standalone.get("subprocess_returncode") == 0
        and standalone.get("subprocess_stderr_sha256") == sha256(b"").hexdigest()
        and isinstance(probe, Mapping)
        and probe.get("accepted") is True
        and probe.get("launch_performed") is False
        and probe.get("license_checkout_performed") is False
        and _same_path(probe.get("python_executable", ""), EXACT_COM_PROBE_PYTHON)
        and _same_path(probe.get("dll_path", ""), EXACT_CORE_COM_SCRIPTING_DLL)
        and probe.get("dll_sha256") == EXACT_CORE_COM_SCRIPTING_DLL_SHA256
        and probe.get("assembly_full_name")
        == "Ansys.Ansoft.CoreCOMScripting, Version=1.0.0.0, Culture=neutral, PublicKeyToken=null"
        and probe.get("wrapper_type")
        == "Ansys.Ansoft.CoreCOMScripting.COM.StandalonePyScriptWrapper"
        and methods == expected_methods
        and probe.get("ansys_processes_before") == []
        and probe.get("ansys_processes_after") == []
        and isinstance(checks, Mapping)
        and set(checks) == required_checks
        and all(value is True for value in checks.values()),
        "isolated no-launch DotNet COM import probe drift",
    )
    created = _parse_utc(standalone.get("created_at_utc"), "COM import probe")
    authorized = _parse_utc(authorization.get("created_at_utc"), "authorization")
    license_started = _parse_utc(
        license_evidence["record"].get("started_at_utc"), "license start"
    )
    runner_started = _parse_utc(report.get("started_at"), "runner start")
    _require(
        created <= authorized <= license_started <= runner_started
        and 0.0 <= (runner_started - created).total_seconds() <= 300.0,
        "DotNet COM import probe is stale or was not completed before authorization/license/launch",
    )
    retained = report.get("com_import_probe")
    _require(
        isinstance(retained, Mapping)
        and retained.get("schema") == COM_IMPORT_PROBE_SCHEMA
        and retained.get("accepted") is True
        and _same_path(retained.get("path", ""), probe_path)
        and retained.get("sha256") == standalone_file["sha256"]
        and retained.get("run_id") == run_id
        and retained.get("bound_input_manifest_sha256") == manifest_sha
        and retained.get("runner_sha256") == runner_sha
        and retained.get("transport_exception_policy_id")
        == EXACT_COM_RUNTIME_EXCEPTION_POLICY
        and retained.get("probe") == probe
        and _finite(retained.get("age_seconds"))
        and -5.0 <= float(retained["age_seconds"]) <= 300.0,
        "runner-retained COM import probe is not byte/run/policy bound",
    )


def _verify_grpc_runtime_and_ownership(
    report: Mapping[str, Any], run_id: str, license_window: Mapping[str, Any]
) -> None:
    compatibility = report.get("aedt_transport_compatibility")
    _require(
        isinstance(compatibility, Mapping)
        and compatibility.get("accepted") is True
        and compatibility.get("policy_id") == EXACT_RUNTIME_EXCEPTION_POLICY
        and compatibility.get("policy_exception") is True
        and compatibility.get("aedt_file_version") == EXACT_AEDT_FILE_VERSION
        and compatibility.get("aedt_sha256") == EXACT_AEDT_SHA256
        and compatibility.get("reason") == "accepted_exact_local_v242_base_exception"
        and compatibility.get("legacy_com_requested") is False
        and compatibility.get("legacy_grpc_args_present") is False
        and compatibility.get("legacy_grpc_args_allowed") is True
        and compatibility.get("standard_production_compliant") is False,
        "exact current-runtime exception evidence drift",
    )
    scope = compatibility.get("exception_scope")
    _require(
        isinstance(scope, Mapping)
        and scope.get("canonical_executable_only") is True
        and scope.get("exact_sha256_only") is True
        and scope.get("exact_file_version_only") is True
        and scope.get("host") == "127.0.0.1"
        and scope.get("transport") == "grpc_plaintext_loopback"
        and scope.get("legacy_com_forbidden") is True
        and scope.get("post_launch_owned_loopback_listener_proof_required") is True,
        "runtime exception scope is broader than the user-authorized local binary",
    )
    runtime = report.get("runtime_contract")
    observed = runtime.get("observed") if isinstance(runtime, Mapping) else None
    _require(
        isinstance(runtime, Mapping)
        and runtime.get("valid") is True
        and isinstance(observed, Mapping)
        and observed.get("python") == "3.11.7"
        and observed.get("pyaedt") == "1.0.1"
        and observed.get("pythonnet") == "3.1.0"
        and observed.get("requested_aedt") == "2024.2",
        "runner runtime tuple drift",
    )
    transport = report.get("grpc_transport_policy")
    _require(
        isinstance(transport, Mapping)
        and report.get("transport_policy") == transport
        and transport.get("accepted") is True
        and transport.get("policy_id") == EXACT_RUNTIME_EXCEPTION_POLICY
        and transport.get("policy_exception") is True
        and transport.get("transport") == "grpc_plaintext_loopback"
        and transport.get("machine") == "127.0.0.1"
        and transport.get("grpc_local") is False
        and transport.get("grpc_listen_all") is False
        and transport.get("grpc_secure_mode") is False
        and transport.get("legacy_grpc_args_present") is True
        and transport.get("wildcard_listener_allowed") is False
        and transport.get("launch_request_bound") is True,
        "actual PyAEDT transport policy is not the scoped loopback exception",
    )
    restore = report.get("transport_settings_restore")
    _require(
        isinstance(restore, Mapping)
        and restore.get("attempted") is False
        and restore.get("success") is True
        and restore.get("reason") == "grpc_policy_has_no_use_grpc_restore",
        "gRPC transport settings finalization evidence drift",
    )

    ownership = report.get("process_ownership")
    _require(
        isinstance(ownership, Mapping)
        and ownership.get("schema") == "metaclaw.hfss_owned_aedt_session/1.0"
        and ownership.get("run_id") == run_id
        and ownership.get("accepted") is True
        and ownership.get("new_owned_process_verified") is True
        and ownership.get("canonical_executable_verified") is True
        and ownership.get("requested_machine_verified") is True
        and ownership.get("parent_process_verified") is True
        and ownership.get("windows_session_verified") is True
        and ownership.get("grpc_transport_verified") is True
        and ownership.get("grpc_listener_owned") is True
        and ownership.get("grpc_listener_loopback_only") is True,
        "owned AEDT session evidence is missing or cross-run",
    )
    process = ownership.get("process")
    _require(
        isinstance(process, Mapping)
        and process.get("identity_readable") is True
        and os.path.normcase(str(process.get("executable"))) == os.path.normcase(EXACT_AEDT_PATH)
        and process.get("executable_sha256") == EXACT_AEDT_SHA256
        and isinstance(process.get("process_id"), int)
        and not isinstance(process.get("process_id"), bool)
        and process.get("process_id") > 0
        and _finite(process.get("creation_time")),
        "owned AEDT process identity drift",
    )
    runner_process_id = ownership.get("runner_process_id")
    runner_session_id = ownership.get("runner_windows_session_id")
    command_line = process.get("command_line_tokens")
    _require(
        isinstance(runner_process_id, int)
        and not isinstance(runner_process_id, bool)
        and runner_process_id > 0
        and isinstance(runner_session_id, int)
        and not isinstance(runner_session_id, bool)
        and runner_session_id >= 0
        and process.get("parent_process_id") == runner_process_id
        and process.get("windows_session_id") == runner_session_id
        and str(process.get("name", "")).casefold() == "ansysedt.exe"
        and isinstance(command_line, list)
        and command_line
        and all(isinstance(value, str) for value in command_line)
        and process.get("command_line_sha256")
        == sha256("\0".join(command_line).encode("utf-8")).hexdigest()
        and process.get("grpc_launch_argument_present") is True
        and isinstance(process.get("grpc_launch_argument_tokens"), list)
        and process.get("grpc_launch_argument_tokens"),
        "owned AEDT root ancestry/session/command-line binding drift",
    )
    launch_epoch = ownership.get("launch_started_epoch")
    _require(_finite(launch_epoch), "owned AEDT launch timestamp is missing")
    launch_time = datetime.fromtimestamp(float(launch_epoch), tz=timezone.utc)
    runner_started = _parse_utc(report.get("started_at"), "runner start")
    _require(
        license_window["completed"] <= runner_started <= launch_time < license_window["launch_before"],
        "owned AEDT launch fell outside the fresh license window",
    )
    owned = ownership.get("owned_processes")
    _require(isinstance(owned, list) and owned, "owned AEDT process tree is empty")
    owned_keys = {
        (item.get("process_id"), item.get("creation_time"))
        for item in owned
        if isinstance(item, Mapping) and item.get("identity_readable") is True
    }
    _require(
        (process.get("process_id"), process.get("creation_time")) in owned_keys,
        "owned AEDT root is absent from its process tree",
    )
    for item in owned:
        item_command = item.get("command_line_tokens") if isinstance(item, Mapping) else None
        _require(
            isinstance(item, Mapping)
            and item.get("identity_readable") is True
            and isinstance(item.get("process_id"), int)
            and not isinstance(item.get("process_id"), bool)
            and item.get("process_id") > 0
            and _finite(item.get("creation_time"))
            and item.get("windows_session_id") == runner_session_id
            and _finite(item.get("creation_time"))
            and float(item["creation_time"]) + 2.0 >= float(launch_epoch)
            and isinstance(item_command, list)
            and item_command
            and all(isinstance(value, str) for value in item_command)
            and item.get("command_line_sha256")
            == sha256("\0".join(item_command).encode("utf-8")).hexdigest(),
            "owned AEDT process-tree identity drift",
        )
    initial_owned = ownership.get("initial_owned_processes")
    _require(
        isinstance(initial_owned, list)
        and initial_owned
        and {
            (item.get("process_id"), item.get("creation_time"))
            for item in initial_owned
            if isinstance(item, Mapping)
        }.issubset(owned_keys),
        "initial owned AEDT process roster is not retained before release",
    )
    baseline = ownership.get("baseline_aedt_processes")
    _require(
        isinstance(baseline, list)
        and all(
            isinstance(item, Mapping) and item.get("identity_readable") is True
            for item in baseline
        ),
        "AEDT baseline process inventory is missing or unreadable",
    )
    baseline_keys = {
        (item.get("process_id"), item.get("creation_time"))
        for item in baseline
        if isinstance(item, Mapping)
    }
    _require(owned_keys.isdisjoint(baseline_keys), "owned AEDT process predates the run")
    grpc_port = ownership.get("grpc_port")
    listeners = ownership.get("grpc_listeners")
    _require(
        isinstance(grpc_port, int)
        and not isinstance(grpc_port, bool)
        and 1 <= grpc_port <= 65535
        and isinstance(listeners, list)
        and listeners,
        "owned gRPC listener evidence is missing",
    )
    _require(
        transport.get("grpc_port") == grpc_port
        and transport.get("desktop_machine") == "127.0.0.1"
        and transport.get("requested_server_argument")
        == f"127.0.0.1:{grpc_port}:InsecureMode",
        "gRPC transport request/readback is not bound to the owned listener",
    )
    for listener in listeners:
        _require(
            isinstance(listener, Mapping)
            and listener.get("port") == grpc_port
            and listener.get("process_id") in {key[0] for key in owned_keys}
            and listener.get("loopback") is True
            and str(listener.get("address")) in {"127.0.0.1", "::1"},
            "gRPC listener is not exact-process loopback-only evidence",
        )


def _process_identity_key(item: Mapping[str, Any]) -> tuple[int, float]:
    process_id = item.get("process_id")
    creation_time = item.get("creation_time")
    _require(
        isinstance(process_id, int)
        and not isinstance(process_id, bool)
        and process_id > 0
        and _finite(creation_time),
        "owned process has no stable PID/creation-time identity",
    )
    return int(process_id), float(creation_time)


def _verify_process_identity_record(
    item: Any, *, runner_session_id: int, grpc_arguments_absent: bool
) -> tuple[int, float]:
    _require(isinstance(item, Mapping), "owned process identity is malformed")
    key = _process_identity_key(item)
    command_line = item.get("command_line_tokens")
    grpc_tokens = item.get("grpc_launch_argument_tokens")
    executable = item.get("executable")
    _require(
        item.get("identity_readable") is True
        and isinstance(item.get("parent_process_id"), int)
        and not isinstance(item.get("parent_process_id"), bool)
        and item.get("parent_process_id") >= 0
        and item.get("windows_session_id") == runner_session_id
        and isinstance(item.get("name"), str)
        and bool(item.get("name"))
        and isinstance(executable, str)
        and Path(executable).is_absolute()
        and _is_sha256(item.get("executable_sha256"))
        and isinstance(command_line, list)
        and command_line
        and all(isinstance(value, str) for value in command_line)
        and item.get("command_line_sha256")
        == sha256("\0".join(command_line).encode("utf-8")).hexdigest()
        and isinstance(item.get("grpc_launch_argument_present"), bool)
        and isinstance(grpc_tokens, list)
        and all(isinstance(value, str) for value in grpc_tokens),
        "owned process concrete identity/command-line evidence drift",
    )
    if grpc_arguments_absent:
        _require(
            item.get("grpc_launch_argument_present") is False and grpc_tokens == [],
            "DotNet COM owned process contains a gRPC launch argument",
        )
    return key


def _listener_key(item: Any) -> tuple[int | None, str, int]:
    _require(isinstance(item, Mapping), "TCP listener evidence is malformed")
    process_id = item.get("process_id")
    _require(
        (process_id is None or (isinstance(process_id, int) and not isinstance(process_id, bool) and process_id > 0))
        and isinstance(item.get("address"), str)
        and bool(item.get("address"))
        and isinstance(item.get("port"), int)
        and not isinstance(item.get("port"), bool)
        and 1 <= item.get("port") <= 65535
        and isinstance(item.get("loopback"), bool),
        "TCP listener concrete identity is incomplete",
    )
    return process_id, str(item["address"]), int(item["port"])


def _listener_roster(value: Any, label: str) -> set[tuple[int | None, str, int]]:
    _require(isinstance(value, list), f"{label} listener roster is missing")
    keys = {_listener_key(item) for item in value}
    _require(len(keys) == len(value), f"{label} listener roster contains duplicates")
    return keys


def _verify_com_listener_stabilization(
    value: Any,
    *,
    root_key: tuple[int, float],
    runner_session_id: int,
    launch_epoch: float,
    finished_epoch: float,
    label: str,
) -> tuple[dict[tuple[int, float], Mapping[str, Any]], list[Mapping[str, Any]]]:
    _require(isinstance(value, Mapping), f"{label} listener stabilization evidence is missing")
    samples = value.get("samples")
    _require(
        value.get("sample_count") == 5
        and value.get("required_sample_count") == 5
        and _close(value.get("sample_interval_seconds"), 0.5, 1.0e-12)
        and _finite(value.get("elapsed_seconds"))
        and 2.0 <= float(value["elapsed_seconds"]) <= 60.0
        and isinstance(samples, list)
        and len(samples) == 5
        and value.get("owned_tcp_listeners") == []
        and value.get("all_direct_process_queries_succeeded") is True
        and value.get("all_samples_zero_listener_verified") is True
        and value.get("no_owned_tcp_listener_verified") is True,
        f"{label} repeated zero-listener contract drift",
    )
    union: dict[tuple[int, float], Mapping[str, Any]] = {}
    flattened_queries: list[Mapping[str, Any]] = []
    previous_sample_time = float(launch_epoch)
    first_sample_keys: set[tuple[int, float]] | None = None
    for expected_index, sample in enumerate(samples):
        _require(isinstance(sample, Mapping), f"{label} listener sample is malformed")
        sampled_at = sample.get("sampled_at_epoch")
        _require(
            sample.get("sample_index") == expected_index
            and _finite(sampled_at)
            and previous_sample_time <= float(sampled_at) <= finished_epoch
            and sample.get("owned_tcp_listeners") == []
            and sample.get("zero_listener_sample") is True,
            f"{label} listener sample timing/status drift",
        )
        previous_sample_time = float(sampled_at)
        sample_owned = sample.get("owned_processes")
        sample_queries = sample.get("direct_process_queries")
        _require(
            isinstance(sample_owned, list)
            and sample_owned
            and isinstance(sample_queries, list),
            f"{label} listener sample lacks owned/query rosters",
        )
        owned_by_key: dict[tuple[int, float], Mapping[str, Any]] = {}
        for item in sample_owned:
            key = _verify_process_identity_record(
                item,
                runner_session_id=runner_session_id,
                grpc_arguments_absent=True,
            )
            _require(key not in owned_by_key, f"{label} sample owned roster contains duplicates")
            owned_by_key[key] = item
            union[key] = item
        _require(root_key in owned_by_key, f"{label} listener sample omitted the COM root PID")
        query_by_key: dict[tuple[int, float], Mapping[str, Any]] = {}
        for item in sample_queries:
            _require(isinstance(item, Mapping), f"{label} direct query record is malformed")
            key = _process_identity_key(item)
            _require(
                key in owned_by_key
                and key not in query_by_key
                and _same_path(item.get("executable", ""), owned_by_key[key].get("executable", ""))
                and item.get("executable_sha256")
                == owned_by_key[key].get("executable_sha256"),
                f"{label} direct query is not exact-owned-process bound",
            )
            query_by_key[key] = item
            flattened_queries.append(item)
        _require(
            set(query_by_key) == set(owned_by_key),
            f"{label} did not directly query every exact owned PID",
        )
        if first_sample_keys is None:
            first_sample_keys = set(owned_by_key)

    retained_owned = value.get("owned_processes")
    _require(isinstance(retained_owned, list), f"{label} retained owned roster is missing")
    retained_by_key: dict[tuple[int, float], Mapping[str, Any]] = {}
    for item in retained_owned:
        key = _verify_process_identity_record(
            item,
            runner_session_id=runner_session_id,
            grpc_arguments_absent=True,
        )
        _require(key not in retained_by_key, f"{label} retained owned roster has duplicates")
        retained_by_key[key] = item
    _require(
        retained_by_key == union,
        f"{label} retained owned roster does not equal the sampled identity union",
    )
    return retained_by_key, flattened_queries


def _verify_com_desktop_registry(value: Any, native_pid: int, label: str) -> None:
    checks = value.get("checks") if isinstance(value, Mapping) else None
    expected_checks = {
        "singleton_registry": True,
        "exact_pid_key": True,
        "exact_desktop_object": True,
        "native_odesktop_pid": True,
        "desktop_is_com": True,
    }
    _require(
        isinstance(value, Mapping)
        and value.get("accepted") is True
        and checks == expected_checks
        and value.get("registry_count") == 1
        and value.get("registry_process_ids") == [native_pid]
        and value.get("expected_process_id") == native_pid
        and value.get("native_odesktop_process_id") == native_pid
        and value.get("exact_desktop_object_reused") is True
        and value.get("desktop_public_machine_getter_read") is False
        and value.get("desktop_public_port_getter_read") is False,
        f"{label} singleton COM Desktop registry evidence drift",
    )


def _verify_dotnet_com_runtime(value: Any) -> None:
    _require(isinstance(value, Mapping), "DotNet COM runtime evidence is missing")
    methods = value.get("standalone_wrapper_methods")
    method_contracts = {
        (item.get("name"), tuple(item.get("parameter_types", [])))
        for item in methods
        if isinstance(item, Mapping) and isinstance(item.get("parameter_types"), list)
    } if isinstance(methods, list) else set()
    registration = value.get("com_registration")
    checks = value.get("checks")
    required_checks = {
        "windows",
        "legacy_grpc_environment_absent",
        "legacy_com_environment_absent",
        "core_com_scripting_dll_exact",
        "core_com_scripting_dll_hash_exact",
        "pythonnet_clr_initialized",
        "pythonnet_add_reference_available",
        "create_object_new_boolean_exact",
        "create_object_string_exact",
        "pythoncom_importable",
        "registered_clsid_exact",
        "registered_local_server_exact",
    }
    _require(
        value.get("schema") == "metaclaw.hfss_dotnet_com_runtime_preflight/1.0"
        and value.get("accepted") is True
        and value.get("windows_required") is True
        and _same_path(value.get("core_com_scripting_dll", ""), EXACT_CORE_COM_SCRIPTING_DLL)
        and value.get("core_com_scripting_dll_sha256") == EXACT_CORE_COM_SCRIPTING_DLL_SHA256
        and isinstance(value.get("clr_module"), Mapping)
        and value["clr_module"].get("is_clr") is True
        and isinstance(value.get("pythoncom_module"), str)
        and Path(value["pythoncom_module"]).is_absolute()
        and ("CreateObjectNew", ("System.Boolean",)) in method_contracts
        and ("CreateObject", ("System.String",)) in method_contracts
        and len(method_contracts) == len(methods)
        and isinstance(registration, Mapping)
        and registration.get("progid") == EXACT_AEDT_COM_PROGID
        and str(registration.get("observed_clsid", "")).casefold()
        == EXACT_AEDT_COM_CLSID.casefold()
        and str(registration.get("expected_clsid", "")).casefold()
        == EXACT_AEDT_COM_CLSID.casefold()
        and _same_path(registration.get("resolved_local_server", ""), EXACT_AEDT_PATH)
        and registration.get("resolved_local_server_sha256") == EXACT_AEDT_SHA256
        and isinstance(registration.get("observed_local_server"), str)
        and _same_path(
            str(registration.get("observed_local_server")).strip().strip('"'),
            EXACT_AEDT_PATH,
        )
        and isinstance(checks, Mapping)
        and required_checks.issubset(checks)
        and all(checks.get(name) is True for name in required_checks)
        and all(value is True for value in checks.values()),
        "exact local DotNet COM runtime/registration evidence drift",
    )


def _verify_com_runtime_and_ownership(
    report: Mapping[str, Any], run_id: str, license_window: Mapping[str, Any]
) -> None:
    compatibility = report.get("aedt_transport_compatibility")
    _require(isinstance(compatibility, Mapping), "COM runtime compatibility evidence is missing")
    com_runtime = compatibility.get("dotnet_com_runtime")
    _verify_dotnet_com_runtime(com_runtime)
    scope = compatibility.get("exception_scope")
    _require(
        compatibility.get("accepted") is True
        and compatibility.get("policy_id") == EXACT_COM_RUNTIME_EXCEPTION_POLICY
        and compatibility.get("required_transport") == COM_TRANSPORT
        and _same_path(compatibility.get("canonical_executable", ""), EXACT_AEDT_PATH)
        and compatibility.get("aedt_file_version") == EXACT_AEDT_FILE_VERSION
        and compatibility.get("aedt_sha256") == EXACT_AEDT_SHA256
        and compatibility.get("classification")
        == "aedt_2024_r2_base_legacy_dotnet_com_exception"
        and compatibility.get("identity_metadata_matches") is True
        and compatibility.get("policy_exception") is True
        and compatibility.get("standard_production_compliant") is False
        and compatibility.get("supported_aedt_release") == "2024.2"
        and compatibility.get("exact_build_allowlist_required") is True
        and compatibility.get("legacy_grpc_args_allowed") is False
        and compatibility.get("legacy_grpc_args_present") is False
        and compatibility.get("legacy_grpc_args_will_be_set_by_runner") is False
        and compatibility.get("legacy_com_requested") is False
        and compatibility.get("explicit_local_base_exception_requested") is False
        and compatibility.get("explicit_local_base_com_exception_requested") is True
        and compatibility.get("reason")
        == "accepted_exact_local_v242_base_dotnet_com_exception"
        and isinstance(scope, Mapping)
        and scope.get("canonical_executable_only") is True
        and scope.get("exact_sha256_only") is True
        and scope.get("exact_file_version_only") is True
        and scope.get("transport") == COM_TRANSPORT
        and scope.get("new_desktop_only") is True
        and scope.get("legacy_environment_switch_forbidden") is True
        and scope.get("legacy_grpc_args_forbidden") is True
        and scope.get("grpc_launch_arguments_forbidden") is True
        and scope.get("owned_tcp_listeners_forbidden") is True
        and scope.get("native_odesktop_pid_parent_session_proof_required") is True
        and scope.get("public_desktop_machine_port_getters_forbidden") is True
        and scope.get("singleton_desktop_registry_required") is True
        and scope.get("multi_desktop_launch_phase") is True
        and scope.get("multi_desktop_operation_phase") is False
        and scope.get("multi_desktop_release_phase") is True,
        "exact current-machine COM exception evidence drift",
    )

    policy = report.get("com_transport_policy")
    _require(
        isinstance(policy, Mapping)
        and report.get("transport_policy") == policy
        and policy.get("policy_id") == EXACT_COM_RUNTIME_EXCEPTION_POLICY
        and policy.get("transport") == COM_TRANSPORT
        and policy.get("accepted") is True
        and policy.get("standard_production_compliant") is False
        and policy.get("policy_exception") is True
        and policy.get("new_desktop_required") is True
        and policy.get("legacy_grpc_args_allowed") is False
        and policy.get("legacy_grpc_args_present") is False
        and policy.get("legacy_com_environment_present") is False
        and policy.get("grpc_launch_arguments_allowed") is False
        and policy.get("owned_tcp_listeners_allowed") is False
        and policy.get("requested_use_grpc_api") is False
        and policy.get("observed_use_grpc_api") is False
        and policy.get("requested_use_multi_desktop") is True
        and policy.get("observed_use_multi_desktop") is True
        and policy.get("capability") == com_runtime,
        "PyAEDT COM settings/capability evidence drift",
    )
    previous_grpc = policy.get("previous_use_grpc_api")
    previous_multi = policy.get("previous_use_multi_desktop")
    _require(
        previous_grpc is None or isinstance(previous_grpc, bool),
        "previous PyAEDT use_grpc_api setting is not a stable JSON primitive",
    )
    _require(isinstance(previous_multi, bool), "previous PyAEDT multi-desktop setting is invalid")
    restore = report.get("transport_settings_restore")
    _require(
        isinstance(restore, Mapping)
        and restore.get("attempted") is True
        and restore.get("success") is True
        and restore.get("restored_use_grpc_api") == previous_grpc
        and restore.get("restored_use_multi_desktop") == previous_multi,
        "PyAEDT COM transport settings were not exactly restored",
    )

    runtime = report.get("runtime_contract")
    observed = runtime.get("observed") if isinstance(runtime, Mapping) else None
    _require(
        isinstance(runtime, Mapping)
        and runtime.get("valid") is True
        and isinstance(observed, Mapping)
        and observed.get("python") == "3.11.7"
        and observed.get("pyaedt") == "1.0.1"
        and observed.get("pythonnet") == "3.1.0"
        and observed.get("requested_aedt") == "2024.2",
        "runner runtime tuple drift",
    )

    ownership = report.get("process_ownership")
    _require(
        isinstance(ownership, Mapping)
        and ownership.get("schema") == COM_PROCESS_OWNERSHIP_SCHEMA
        and ownership.get("run_id") == run_id
        and ownership.get("transport") == COM_TRANSPORT
        and ownership.get("transport_exception_policy_id")
        == EXACT_COM_RUNTIME_EXCEPTION_POLICY
        and ownership.get("standard_production_compliant") is False
        and ownership.get("accepted") is True
        and ownership.get("reason") == "accepted"
        and ownership.get("cleanup_authorized") is False
        and ownership.get("failed_checks") == []
        and ownership.get("new_desktop_session") is True
        and ownership.get("new_owned_process_verified") is True
        and ownership.get("canonical_executable_verified") is True
        and ownership.get("parent_process_verified") is True
        and ownership.get("windows_session_verified") is True
        and ownership.get("dotnet_com_transport_verified") is True
        and ownership.get("pyaedt_use_grpc_api") is False
        and ownership.get("pyaedt_use_multi_desktop") is True
        and ownership.get("desktop_is_grpc_api") is False
        and ownership.get("desktop_launched_by_pyaedt") is True
        and ownership.get("constructor_non_graphical") is (not report.get("graphical"))
        and ownership.get("desktop_public_machine_getter_read") is False
        and ownership.get("desktop_public_port_getter_read") is False
        and "desktop_machine" not in ownership
        and "desktop_port" not in ownership
        and ownership.get("desktop_private_cached_transport_metadata_authoritative")
        is False
        and ownership.get("desktop_transport_acceptance_source")
        == "native_odesktop_pid_plus_repeated_direct_process_tcp_inventory"
        and ownership.get("grpc_launch_arguments_absent") is True
        and ownership.get("legacy_grpc_environment_absent") is True
        and ownership.get("legacy_com_environment_absent") is True
        and ownership.get("owned_tcp_listener_count") == 0
        and ownership.get("owned_tcp_listeners") == []
        and ownership.get("no_owned_tcp_listener_verified") is True
        and ownership.get("no_grpc_listener_verified") is True,
        "owned DotNet COM AEDT session evidence is missing or asserted-only",
    )
    runner_process_id = ownership.get("runner_process_id")
    runner_session_id = ownership.get("runner_windows_session_id")
    _require(
        isinstance(runner_process_id, int)
        and not isinstance(runner_process_id, bool)
        and runner_process_id > 0
        and isinstance(runner_session_id, int)
        and not isinstance(runner_session_id, bool)
        and runner_session_id >= 0,
        "COM runner process/session identity is invalid",
    )
    root_process = ownership.get("process")
    root_key = _verify_process_identity_record(
        root_process,
        runner_session_id=runner_session_id,
        grpc_arguments_absent=True,
    )
    _require(
        root_process.get("parent_process_id") == runner_process_id
        and str(root_process.get("name", "")).casefold() == "ansysedt.exe"
        and _same_path(root_process.get("executable", ""), EXACT_AEDT_PATH)
        and root_process.get("executable_sha256") == EXACT_AEDT_SHA256,
        "COM AEDT root binary/parent identity drift",
    )
    launch_epoch = ownership.get("launch_started_epoch")
    _require(_finite(launch_epoch), "COM AEDT launch timestamp is missing")
    launch_time = datetime.fromtimestamp(float(launch_epoch), tz=timezone.utc)
    runner_started = _parse_utc(report.get("started_at"), "runner start")
    runner_finished = _parse_utc(report.get("finished_at"), "runner finish")
    _require(
        license_window["completed"] <= runner_started <= launch_time < license_window["launch_before"]
        and root_key[1] + 2.0 >= float(launch_epoch),
        "COM AEDT launch fell outside the fresh license/run window",
    )

    owned = ownership.get("owned_processes")
    _require(isinstance(owned, list) and owned, "COM owned process roster is empty")
    owned_by_key: dict[tuple[int, float], Mapping[str, Any]] = {}
    for item in owned:
        key = _verify_process_identity_record(
            item,
            runner_session_id=runner_session_id,
            grpc_arguments_absent=True,
        )
        _require(key not in owned_by_key, "COM owned process roster contains duplicate identities")
        _require(key[1] + 2.0 >= float(launch_epoch), "COM owned process predates this launch")
        owned_by_key[key] = item
    _require(root_key in owned_by_key and owned_by_key[root_key] == root_process, "COM root process is not exact-roster bound")
    owned_pids = {key[0] for key in owned_by_key}
    for key, item in owned_by_key.items():
        if key != root_key:
            _require(item.get("parent_process_id") in owned_pids, "COM descendant ancestry escapes owned roster")

    capture_owned_by_key, capture_direct = _verify_com_listener_stabilization(
        ownership.get("listener_stabilization"),
        root_key=root_key,
        runner_session_id=runner_session_id,
        launch_epoch=float(launch_epoch),
        finished_epoch=runner_finished.timestamp(),
        label="COM construction",
    )
    _require(
        set(capture_owned_by_key).issubset(owned_by_key),
        "COM construction sample contains a process absent from the final owned roster",
    )

    initial = ownership.get("initial_owned_processes")
    _require(isinstance(initial, list) and initial, "COM initial owned roster is missing")
    initial_keys = {
        _verify_process_identity_record(
            item,
            runner_session_id=runner_session_id,
            grpc_arguments_absent=True,
        )
        for item in initial
    }
    _require(
        len(initial_keys) == len(initial)
        and initial == ownership["listener_stabilization"]["samples"][0]["owned_processes"]
        and initial_keys.issubset(owned_by_key),
        "COM initial owned roster does not equal the first stabilized sample",
    )
    baseline = ownership.get("baseline_aedt_processes")
    _require(isinstance(baseline, list), "COM baseline AEDT process roster is missing")
    baseline_keys: set[tuple[int, float]] = set()
    for item in baseline:
        key = _verify_process_identity_record(
            item,
            runner_session_id=item.get("windows_session_id") if isinstance(item, Mapping) else -1,
            grpc_arguments_absent=False,
        )
        _require(key not in baseline_keys, "COM baseline AEDT roster contains duplicates")
        baseline_keys.add(key)
    _require(owned_by_key.keys().isdisjoint(baseline_keys), "COM session predates the run")
    root_checks = ownership.get("root_checks")
    expected_root_checks = {
        "absent_from_baseline": root_key not in baseline_keys,
        "canonical_executable": _same_path(root_process.get("executable", ""), EXACT_AEDT_PATH),
        "canonical_executable_sha256": root_process.get("executable_sha256") == EXACT_AEDT_SHA256,
        "created_for_this_launch": root_key[1] + 2.0 >= float(launch_epoch),
        "direct_runner_parent": root_process.get("parent_process_id") == runner_process_id,
        "windows_session": root_process.get("windows_session_id") == runner_session_id,
        "grpc_launch_arguments_absent": root_process.get("grpc_launch_argument_present") is False,
        "all_owned_windows_session": all(
            item.get("windows_session_id") == runner_session_id
            for item in capture_owned_by_key.values()
        ),
        "all_owned_grpc_launch_arguments_absent": all(
            item.get("grpc_launch_argument_present") is False
            for item in capture_owned_by_key.values()
        ),
    }
    _require(
        root_checks == expected_root_checks
        and all(value is True for value in expected_root_checks.values()),
        "COM root checks do not recompute from concrete process rosters",
    )

    native_pid = ownership.get("native_odesktop_process_id")
    desktop_pid = ownership.get("desktop_aedt_process_id")
    _require(
        native_pid == root_key[0] and desktop_pid in (None, 0, native_pid),
        "native COM ODesktop PID is not bound to the exact AEDT root",
    )
    operation_phase = report.get("com_operation_phase")
    _require(
        isinstance(operation_phase, Mapping)
        and operation_phase.get("schema")
        == "metaclaw.hfss_dotnet_com_operation_phase/1.0"
        and operation_phase.get("accepted") is True
        and operation_phase.get("run_id") == run_id
        and operation_phase.get("transport_exception_policy_id")
        == EXACT_COM_RUNTIME_EXCEPTION_POLICY
        and operation_phase.get("reason")
        == "disable_multi_desktop_for_com_design_access"
        and operation_phase.get("source_guard")
        == "PyAEDT_1.0.1_Design_oproject_odesign_grpc_plugin_branch"
        and operation_phase.get("use_grpc_api") is False
        and operation_phase.get("use_multi_desktop") is False
        and operation_phase.get("public_desktop_machine_or_port_getters_read")
        is False,
        "guarded DotNet COM operation-phase evidence drift",
    )
    _verify_com_desktop_registry(
        operation_phase.get("registry_before"), native_pid, "COM operation-before"
    )
    _verify_com_desktop_registry(
        operation_phase.get("registry_after"), native_pid, "COM operation-after"
    )
    direct = ownership.get("owned_tcp_listener_direct_queries")
    _require(
        isinstance(direct, list) and direct == capture_direct,
        "COM flattened direct-query roster differs from its repeated samples",
    )

    baseline_listener_keys = _listener_roster(ownership.get("baseline_tcp_listeners"), "baseline")
    post_listener_keys = _listener_roster(
        ownership.get("post_launch_global_tcp_listeners"), "post-launch global"
    )
    new_listener_keys = _listener_roster(ownership.get("new_global_tcp_listeners"), "new global")
    _require(
        new_listener_keys == post_listener_keys - baseline_listener_keys
        and not any(key[0] in owned_pids for key in post_listener_keys),
        "COM global TCP listener roster does not recompute or includes an owned PID",
    )

    attachment = ownership.get("hfss_attachment")
    _require(isinstance(attachment, Mapping), "HFSS COM attachment evidence is missing")
    attachment_owned_by_key, attachment_direct = _verify_com_listener_stabilization(
        attachment.get("listener_stabilization"),
        root_key=root_key,
        runner_session_id=runner_session_id,
        launch_epoch=float(launch_epoch),
        finished_epoch=runner_finished.timestamp(),
        label="HFSS COM attachment",
    )
    _require(
        attachment.get("verified") is True
        and attachment.get("exact_desktop_object_reused") is True
        and attachment.get("new_desktop") is False
        and attachment.get("close_on_exit") is False
        and attachment.get("aedt_process_id_requested") == native_pid
        and attachment.get("native_odesktop_process_id") == native_pid
        and attachment.get("desktop_is_grpc_api") is False
        and attachment.get("desktop_aedt_process_id") in (None, 0, native_pid)
        and attachment.get("use_grpc_api") is False
        and attachment.get("use_multi_desktop") is False
        and attachment.get("desktop_public_port_getter_read") is False
        and attachment.get("owned_processes") == owned
        and attachment_owned_by_key == owned_by_key
        and attachment.get("owned_tcp_listeners") == []
        and attachment.get("owned_tcp_listener_direct_queries") == attachment_direct
        and attachment.get("no_owned_tcp_listener_verified") is True,
        "HFSS object is not exact-session attached with a fresh zero-listener readback",
    )
    _verify_com_desktop_registry(
        attachment.get("desktop_registry"), native_pid, "HFSS COM attachment"
    )


def _verify_runtime_and_ownership(
    report: Mapping[str, Any], run_id: str, license_window: Mapping[str, Any], case: Mapping[str, Any]
) -> None:
    if case.get("transport") == COM_TRANSPORT:
        _verify_com_runtime_and_ownership(report, run_id, license_window)
        return
    _require(case.get("transport") == GRPC_TRANSPORT, "unreviewed AEDT transport")
    _verify_grpc_runtime_and_ownership(report, run_id, license_window)


def _expected_bounds(case: Mapping[str, Any]) -> dict[str, list[list[float]]]:
    design = case["design"]
    result = {
        str(item["id"]): [list(item["bounds_mm"][0]), list(item["bounds_mm"][1])]
        for item in design["geometry"]["air_void_primitives"]
    }
    for port in design["geometry"]["ports"]:
        node_id = f"port_sheet_{str(port['id']).lower()}"
        x = float(port["x_mm"])
        y = float(port["center_yz_mm"][0])
        z = float(port["center_yz_mm"][1])
        sy, sz = (float(item) for item in port["size_yz_mm"])
        result[node_id] = [[x, y - sy / 2.0, z - sz / 2.0], [x, y + sy / 2.0, z + sz / 2.0]]
    return result


def _flat_bounds(bounds: Sequence[Sequence[float]]) -> list[float]:
    return [*map(float, bounds[0]), *map(float, bounds[1])]


def _bounded_vector_close(actual: Any, expected: Sequence[float], tolerance: float) -> bool:
    return (
        isinstance(actual, (list, tuple))
        and len(actual) == len(expected)
        and all(
            _finite(observed)
            and abs(float(observed) - float(target)) <= tolerance
            for observed, target in zip(actual, expected)
        )
    )


def _verify_geometry_material_pec_ports(report: Mapping[str, Any], case: Mapping[str, Any]) -> None:
    simir = case["simir"]
    expected = _expected_bounds(case)
    geometry_kind_by_node = {
        str(node["id"]): str(node["geometry"]["kind"])
        for node in simir["nodes"]
        if isinstance(node, Mapping)
        and isinstance(node.get("geometry"), Mapping)
        and node.get("id") in expected
    }
    readbacks = report.get("geometry_readback")
    _require(isinstance(readbacks, list) and len(readbacks) == len(expected), "native geometry readback roster drift")
    by_node = {item.get("node_id"): item for item in readbacks if isinstance(item, Mapping)}
    _require(set(by_node) == set(expected), "native geometry node inventory drift")
    for node_id, bounds in expected.items():
        record = by_node[node_id]
        readback = record.get("readback")
        span = max(1.0, *(abs(float(value)) for side in bounds for value in side))
        tolerance = max(1.0e-7, span * 1.0e-7)
        actual_bounds = readback.get("actual_bounds") if isinstance(readback, Mapping) else None
        _require(
            isinstance(readback, Mapping)
            and readback.get("bounds_checked") is True
            and readback.get("verified") is True
            and readback.get("model_units") == "mm"
            and readback.get("expected_bounds") == bounds
            and _close(readback.get("absolute_tolerance"), tolerance, 1.0e-15)
            and isinstance(actual_bounds, list)
            and len(actual_bounds) == 2
            and _bounded_vector_close(actual_bounds[0], bounds[0], tolerance)
            and _bounded_vector_close(actual_bounds[1], bounds[1], tolerance)
            and record.get("geometry_kind") == geometry_kind_by_node[node_id]
            and record.get("object_name") == node_id
            and record.get("object_names") == [node_id],
            f"native geometry bounds drift: {node_id}",
        )

    relations = simir.get("relations")
    trace = report.get("geometry_booleans")
    _require(isinstance(relations, list) and isinstance(trace, list) and len(relations) == len(trace) == 29, "native Boolean roster drift")
    for index, (relation, record) in enumerate(zip(relations, trace)):
        call = record.get("call") if isinstance(record, Mapping) else None
        _require(
            isinstance(record, Mapping)
            and record.get("relation_index") == index
            and record.get("relation_id") == relation.get("id")
            and record.get("operation") == "unite"
            and record.get("source") == relation.get("source")
            and record.get("target") == relation.get("target") == "air_input_lead"
            and record.get("keep_originals") is False
            and record.get("source_consumed") is True
            and record.get("verified") is True
            and record.get("result_object") == "air_input_lead"
            and isinstance(call, Mapping)
            and call.get("command") == "hfss.modeler.unite"
            and call.get("assignment")
            == ["air_input_lead", relation.get("source")]
            and call.get("keep_originals") is False,
            f"native Boolean trace drift at relation {index}",
        )

    post = report.get("post_boolean_geometry_readback")
    solid_ids = sorted(
        node["id"] for node in simir["nodes"] if node["geometry"]["kind"] == "box"
    )
    sheet_ids = ["port_sheet_p1", "port_sheet_p2"]
    _require(
        isinstance(post, Mapping)
        and post.get("schema") == POST_BOOLEAN_SCHEMA
        and post.get("accepted") is True
        and post.get("root_node_id") == "air_input_lead"
        and post.get("solid_source_node_count") == 30
        and post.get("solid_source_node_ids") == solid_ids
        and post.get("unexpected_objects") == []
        and post.get("connected_component_count") == 1,
        "post-Boolean Hydra survivor topology drift",
    )
    survivor = post.get("survivor")
    global_bounds = [
        [min(expected[node][0][axis] for node in solid_ids) for axis in range(3)],
        [max(expected[node][1][axis] for node in solid_ids) for axis in range(3)],
    ]
    global_flat = _flat_bounds(global_bounds)
    global_span = max(1.0, *(abs(value) for value in global_flat))
    global_tolerance = max(1.0e-7, global_span * 1.0e-7)
    _require(
        isinstance(survivor, Mapping)
        and survivor.get("object_name") == "air_input_lead"
        and isinstance(survivor.get("object_id"), int)
        and not isinstance(survivor.get("object_id"), bool)
        and str(survivor.get("object_type", "")).casefold() == "solid"
        and str(survivor.get("material", "")).casefold() == "vacuum"
        and survivor.get("expected_bounding_box") == global_flat
        and _close(survivor.get("bounding_box_tolerance"), global_tolerance, 1.0e-15)
        and _bounded_vector_close(
            survivor.get("bounding_box"), global_flat, global_tolerance
        )
        and _finite(survivor.get("volume"))
        and float(survivor["volume"]) > 0.0
        and isinstance(survivor.get("face_ids"), list)
        and survivor.get("face_ids")
        and len(set(survivor["face_ids"])) == len(survivor["face_ids"])
        and all(isinstance(value, int) and not isinstance(value, bool) for value in survivor["face_ids"]),
        "post-Boolean survivor native properties drift",
    )
    port_sheets = post.get("port_sheets")
    _require(isinstance(port_sheets, list) and [item.get("node_id") for item in port_sheets] == sheet_ids, "post-Boolean port sheet roster drift")
    post_sheet_by_node = {item.get("node_id"): item for item in port_sheets}
    for item in port_sheets:
        node_id = item["node_id"]
        bounds = expected[node_id]
        center = [(bounds[0][axis] + bounds[1][axis]) / 2.0 for axis in range(3)]
        _require(
            item.get("object_name") == node_id
            and isinstance(item.get("object_id"), int)
            and not isinstance(item.get("object_id"), bool)
            and str(item.get("object_type", "")).casefold() == "sheet"
            and _bounded_vector_close(
                item.get("bounding_box"), _flat_bounds(bounds), global_tolerance
            )
            and isinstance(item.get("face_ids"), list)
            and len(item["face_ids"]) == 1
            and isinstance(item["face_ids"][0], int)
            and not isinstance(item["face_ids"][0], bool)
            and isinstance(item.get("face_centers"), list)
            and len(item["face_centers"]) == 1
            and _bounded_vector_close(
                item["face_centers"][0], center, global_tolerance
            )
            and item.get("expected_center") == center,
            f"post-Boolean native port-sheet drift: {node_id}",
        )
    expected_inventory = sorted(["air_input_lead", *sheet_ids])
    _require(
        post.get("native_object_inventory") == expected_inventory
        and post.get("native_solid_inventory") == ["air_input_lead"]
        and post.get("native_sheet_inventory") == sheet_ids,
        "post-Boolean native object inventory drift",
    )
    consumed = post.get("consumed_source_inventory")
    consumed_by_node = {
        item.get("node_id"): item for item in consumed if isinstance(item, Mapping)
    } if isinstance(consumed, list) else {}
    expected_consumed = {
        str(relation["source"]): str(relation["id"])
        for relation in relations
    }
    _require(
        isinstance(consumed, list)
        and set(consumed_by_node) == set(solid_ids) - {"air_input_lead"}
        and set(consumed_by_node) == set(expected_consumed)
        and len(consumed) == 29,
        "post-Boolean consumed-source inventory drift",
    )
    for node_id, relation_id in expected_consumed.items():
        _require(
            consumed_by_node[node_id].get("native_object_name_before_union") == node_id
            and consumed_by_node[node_id].get("relation_id") == relation_id,
            f"post-Boolean consumed-source trace drift: {node_id}",
        )
    probe = post.get("connected_component_probe")
    _require(
        isinstance(probe, Mapping)
        and probe.get("method") == "clone_then_native_separate_bodies_then_delete"
        and isinstance(probe.get("component_names"), list)
        and len(probe["component_names"]) == 1
        and probe.get("cleanup_verified") is True
        and probe.get("restored_inventory") == expected_inventory,
        "native connected-component probe did not restore the model",
    )

    materials = report.get("material_definitions")
    vacuum = materials.get("vacuum") if isinstance(materials, Mapping) else None
    expected_material = {
        "permittivity": 1.0,
        "permeability": 1.0,
        "conductivity": 0.0,
        "dielectric_loss_tangent": 0.0,
    }
    _require(
        isinstance(vacuum, Mapping)
        and vacuum.get("material_id") == "vacuum"
        and str(vacuum.get("native_name", "")).casefold() == "vacuum"
        and vacuum.get("properties") == expected_material
        and vacuum.get("verified") is True,
        "native vacuum material definition drift",
    )
    material_readback = vacuum.get("readback")
    _require(isinstance(material_readback, Mapping) and set(material_readback) == set(expected_material), "vacuum material readback roster drift")
    for name, expected_value in expected_material.items():
        observed = material_readback[name]
        _require(
            isinstance(observed, Mapping)
            and _close(observed.get("evaluated"), expected_value, 1.0e-12),
            f"vacuum native material value drift: {name}",
        )

    pec = report.get("pec_boundaries")
    _require(isinstance(pec, list) and len(pec) == 1, "exactly one explicit native PEC boundary is required")
    pec_record = pec[0]
    excluded = pec_record.get("excluded_port_faces")
    excluded_ids = pec_record.get("excluded_port_face_ids")
    wall_ids = pec_record.get("wall_face_ids")
    _require(
        pec_record.get("boundary_id") == "hydra_v2_pec_walls"
        and pec_record.get("boundary_name") == "hydra_v2_pec_walls"
        and pec_record.get("target_node") == "air_input_lead"
        and pec_record.get("selection") == "exterior_faces_except_ports"
        and pec_record.get("exclude_nodes") == sheet_ids
        and pec_record.get("object_name") == "air_input_lead"
        and isinstance(excluded, list)
        and [item.get("node_id") for item in excluded] == sheet_ids
        and isinstance(excluded_ids, list)
        and len(excluded_ids) == 2
        and len(set(excluded_ids)) == 2
        and all(isinstance(value, int) and not isinstance(value, bool) for value in excluded_ids)
        and isinstance(wall_ids, list)
        and wall_ids
        and len(set(wall_ids)) == len(wall_ids)
        and all(isinstance(value, int) and not isinstance(value, bool) for value in wall_ids)
        and set(wall_ids).isdisjoint(excluded_ids)
        and pec_record.get("native_face_count") == len(wall_ids) + len(excluded_ids)
        and pec_record.get("readback_verified") is True,
        "native PEC exterior-minus-ports assignment drift",
    )
    aperture_by_node = {item["node_id"]: item["native_face_id"] for item in excluded}
    for item in excluded:
        bounds = expected[item["node_id"]]
        center = [(bounds[0][axis] + bounds[1][axis]) / 2.0 for axis in range(3)]
        _require(item.get("expected_center") == center, "PEC excluded-port center drift")

    ports = report.get("port_excitations")
    excitations = simir.get("excitations")
    _require(isinstance(ports, list) and isinstance(excitations, list) and len(ports) == len(excitations) == 2, "native wave-port roster drift")
    by_excitation = {item.get("excitation_id"): item for item in ports if isinstance(item, Mapping)}
    _require(set(by_excitation) == {item["id"] for item in excitations}, "native wave-port IDs drift")
    for excitation in excitations:
        item = by_excitation[excitation["id"]]
        waveform = excitation["waveform"]
        target = excitation["target_node"]
        assignment = item.get("native_assignment")
        raw_props = item.get("native_properties")
        raw_modes = raw_props.get("Modes") if isinstance(raw_props, Mapping) else None
        raw_mode = next(iter(raw_modes.values())) if isinstance(raw_modes, Mapping) and len(raw_modes) == 1 else None
        raw_line = raw_mode.get("IntLine") if isinstance(raw_mode, Mapping) else None
        raw_objects = raw_props.get("Objects") if isinstance(raw_props, Mapping) else None
        line_expressions = item.get("native_integration_line_expressions")
        expected_line_expressions = [
            [f"{float(value)}mm" for value in waveform["integration_line"][endpoint]]
            for endpoint in ("start", "end")
        ]
        post_sheet = post_sheet_by_node[target]
        _require(
            item.get("schema") == NATIVE_PORT_SCHEMA
            and item.get("target_node") == target
            and item.get("boundary_name") == excitation["id"]
            and isinstance(assignment, Mapping)
            and assignment.get("kind") == "object"
            and assignment.get("name") == target
            and str(assignment.get("object_type", "")).casefold() == "sheet"
            and assignment.get("object_id") == post_sheet.get("object_id")
            and assignment.get("face_ids") == item.get("native_target_sheet_face_ids")
            and assignment.get("face_ids") == post_sheet.get("face_ids")
            and isinstance(item.get("native_target_sheet_face_ids"), list)
            and len(item["native_target_sheet_face_ids"]) == 1
            and item.get("native_assigned_objects") == [target]
            and item.get("native_assigned_faces") == []
            and item.get("native_exterior_aperture_face_id") == aperture_by_node[target]
            and "wave" in str(item.get("native_boundary_type", "")).casefold()
            and item.get("native_num_modes") == waveform["modes"] == 1
            and item.get("native_mode_numbers") == [1]
            and item.get("native_characteristic_impedances") == ["Zpi"]
            and item.get("native_renormalize") is waveform["renormalize"] is False
            and item.get("native_deembed") is False
            and item.get("native_deembed_distance") in {0, 0.0, "0", "0mm", "0.0mm"}
            and item.get("native_integration_line")
            == [waveform["integration_line"]["start"], waveform["integration_line"]["end"]]
            and isinstance(line_expressions, list)
            and len(line_expressions) == 2
            and line_expressions == expected_line_expressions
            and item.get("native_create_port_sheet") is False
            and item.get("native_create_pec_cap") is False,
            f"native one-mode Zpi wave-port drift: {excitation['id']}",
        )
        _require(
            isinstance(raw_props, Mapping)
            and raw_props
            and item.get("native_properties_sha256") == _canonical_sha256(raw_props)
            and raw_objects in ([target], target)
            and raw_props.get("Faces") in (None, [])
            and _int_equal(raw_props.get("NumModes"), 1)
            and raw_props.get("RenormalizeAllTerminals") is False
            and raw_props.get("DoDeembed") is False
            and isinstance(raw_mode, Mapping)
            and _int_equal(raw_mode.get("ModeNum"), 1)
            and raw_mode.get("CharImp") == "Zpi"
            and raw_mode.get("UseIntLine") is True
            and isinstance(raw_line, Mapping)
            and raw_line.get("Start") == line_expressions[0]
            and raw_line.get("End") == line_expressions[1]
            and isinstance(item.get("native_oo_properties"), Mapping)
            and item.get("native_oo_properties"),
            f"native raw wave-port properties drift: {excitation['id']}",
        )
        mode_readback = item.get("native_mode_readback")
        registry = item.get("native_registry")
        _require(
            isinstance(mode_readback, list)
            and len(mode_readback) == 1
            and mode_readback[0].get("mode_number") == 1
            and mode_readback[0].get("characteristic_impedance") == "Zpi"
            and mode_readback[0].get("use_integration_line") is True
            and mode_readback[0].get("integration_line_start") == line_expressions[0]
            and mode_readback[0].get("integration_line_end") == line_expressions[1]
            and isinstance(registry, list)
            and len(registry) == 1
            and registry[0].get("name", "").split(":", 1)[0] == excitation["id"]
            and "wave" in str(registry[0].get("type", "")).casefold()
            and item.get("object_inventory_before") == item.get("object_inventory_after")
            and item.get("readback_verified") is True,
            f"native wave-port mode/registry evidence drift: {excitation['id']}",
        )


def _mesh_expression(value: float) -> str:
    return f"{value:g}mm"


def _verify_mesh_setup_convergence(report: Mapping[str, Any], case: Mapping[str, Any]) -> None:
    simir = case["simir"]
    mesh = _mesh_records(simir)
    applied = report.get("mesh_refinements")
    _require(isinstance(applied, list) and len(applied) == len(mesh), "native mesh-operation roster drift")
    by_name = {item.get("name"): item for item in applied if isinstance(item, Mapping)}
    _require(set(by_name) == set(mesh), "native mesh-operation names drift")
    selections = report.get("pre_union_mesh_selections")
    _require(isinstance(selections, list), "pre-union mesh selection evidence is missing")
    selection_by_target = {item.get("target_node"): item for item in selections if isinstance(item, Mapping)}
    for identifier, request in mesh.items():
        item = by_name[identifier]
        length = float(request["max_length"]["value"])
        expression = _mesh_expression(length)
        _require(
            item.get("target_node") == request.get("target")
            and str(item.get("maximum_length", "")).casefold() == expression.casefold()
            and item.get("maximum_elements") is None
            and item.get("inside_selection") is request.get("inside_selection") is True
            and item.get("requires_pre_union_named_selection")
            is bool(request.get("requires_pre_union_named_selection", False)),
            f"native requested mesh operation drift: {identifier}",
        )
        immediate = item.get("immediate_readback")
        props = immediate.get("props") if isinstance(immediate, Mapping) else None
        if request.get("requires_pre_union_named_selection") is True:
            selection = selection_by_target.get(request.get("target"))
            _require(
                isinstance(selection, Mapping)
                and selection.get("name") == f"selection_{identifier}"
                and isinstance(selection.get("entity_list_id"), int)
                and not isinstance(selection.get("entity_list_id"), bool)
                and selection["entity_list_id"] > 0
                and selection.get("type") == "Object"
                and selection.get("created_before_boolean_union") is True
                and selection.get("source_object_names") == [request.get("target")]
                and selection.get("verified") is True
                and item.get("assignment_name") == selection.get("name")
                and item.get("assignment_names") == [selection.get("name")]
                and item.get("named_selection") == selection,
                f"pre-union native mesh selection drift: {identifier}",
            )
        else:
            _require(
                item.get("assignment_name") == request.get("target")
                and item.get("assignment_names") == [request.get("target")]
                and item.get("named_selection") is None,
                f"native global mesh assignment drift: {identifier}",
            )
        if isinstance(props, Mapping) and props:
            _require(
                immediate.get("verified") is True
                and props.get("Type") == "LengthBased"
                and props.get("RefineInside") is True
                and props.get("Enabled") is True
                and props.get("Objects") == item.get("assignment_names")
                and props.get("RestrictElem") is False
                and props.get("NumMaxElem") == "1000"
                and props.get("RestrictLength") is True
                and str(props.get("MaxLength", "")).casefold() == expression.casefold(),
                f"native immediate mesh properties drift: {identifier}",
            )
        else:
            _require(
                request.get("requires_pre_union_named_selection") is not True
                and isinstance(immediate, Mapping)
                and immediate.get("verified") is False
                and immediate.get("reason")
                == "mesh_operation_properties_not_exposed_by_test_or_backend"
                and props == {},
                f"native immediate mesh evidence is missing: {identifier}",
            )

    native = report.get("native_mesh_readback")
    operations = native.get("operations") if isinstance(native, Mapping) else None
    _require(
        isinstance(native, Mapping)
        and native.get("schema") == "metaclaw.hfss_native_length_mesh_readback/1.0"
        and native.get("accepted") is True
        and native.get("operation_names") == list(mesh)
        and native.get("pre_union_named_selections") == selections
        and native.get("readback_stage") == "after_boolean_union_before_setup"
        and isinstance(operations, list)
        and len(operations) == len(mesh),
        "post-Boolean native mesh readback roster drift",
    )
    for identifier, operation in zip(mesh, operations):
        expected_length = _mesh_expression(float(mesh[identifier]["max_length"]["value"]))
        request = mesh[identifier]
        if request.get("requires_pre_union_named_selection") is True:
            selection = selection_by_target[request["target"]]
            expected_assignment_kind = "geometry_entity_list"
            expected_tokens = [str(selection["entity_list_id"])]
        else:
            expected_assignment_kind = "object_ids"
            expected_tokens = [
                str(report["post_boolean_geometry_readback"]["survivor"]["object_id"])
            ]
        _require(
            operation.get("name") == identifier
            and str(operation.get("maximum_length", "")).casefold()
            == expected_length.casefold()
            and operation.get("maximum_elements") is None
            and operation.get("element_ceiling_disabled") is True
            and operation.get("verified_after_boolean_union") is True
            and operation.get("assignment_kind") == expected_assignment_kind
            and operation.get("native_assignment_id_tokens")
            == operation.get("expected_assignment_id_tokens")
            and isinstance(operation.get("native_assignment_id_tokens"), list)
            and operation.get("native_assignment_id_tokens") == expected_tokens
            and all(
                isinstance(value, str)
                and re.fullmatch(r"[1-9][0-9]*", value) is not None
                for value in operation["native_assignment_id_tokens"]
            ),
            f"post-Boolean native mesh assignment drift: {identifier}",
        )

    setups = report.get("setups")
    _require(isinstance(setups, list) and len(setups) == 1, "Hydra native setup roster drift")
    setup = setups[0]
    study = simir["studies"][0]
    policy = study["solver_hints"]["evidence_policy"]
    expected_props = {
        "MaxDeltaS": float(policy["max_delta_s"]),
        "MinimumPasses": int(policy["minimum_passes"]),
        "MinimumConvergedPasses": int(policy["minimum_converged_passes"]),
        "MaximumPasses": int(policy["maximum_passes"]),
        "PercentRefinement": float(policy["percent_refinement"]),
        "BasisOrder": int(policy["basis_order"]),
    }
    setup_policy = setup.get("setup_policy")
    frequency = study.get("frequency", {})
    expected_frequency = f"{frequency.get('value')}{frequency.get('unit')}"
    _require(
        setup.get("setup") == "hydra_r3d_v2_setup"
        and setup.get("study_id") == "hydra_r3d_v2_setup"
        and setup.get("solve_requested") is True
        and setup.get("frequency_expression") == expected_frequency
        and setup.get("frequency_expression_readback") == expected_frequency
        and setup.get("setup_update_returned_true") is True
        and setup.get("analyze_setup_returned_true") is True
        and isinstance(setup_policy, Mapping)
        and setup_policy.get("expected_props") == expected_props
        and setup_policy.get("observed_props") == expected_props,
        "native adaptive setup readback drift",
    )
    sweeps = report.get("frequency_sweeps")
    expected_sweeps = study["sweeps"]
    _require(
        isinstance(sweeps, list)
        and sweeps == setup.get("frequency_sweeps")
        and len(sweeps) == len(expected_sweeps),
        "native frequency-sweep roster drift",
    )
    for expected_sweep, observed in zip(expected_sweeps, sweeps):
        _require(
            observed.get("study_id") == study["id"]
            and observed.get("setup") == study["id"]
            and observed.get("name") == expected_sweep["name"]
            and observed.get("unit") == expected_sweep["start"]["unit"]
            and _close(observed.get("start_frequency"), expected_sweep["start"]["value"])
            and _close(observed.get("stop_frequency"), expected_sweep["stop"]["value"])
            and observed.get("points") == expected_sweep["points"]
            and observed.get("sweep_type") == expected_sweep["sweep_type"]
            and observed.get("save_fields") is expected_sweep["save_fields"]
            and observed.get("save_rad_fields") is expected_sweep["save_rad_fields"],
            f"native frequency-sweep readback drift: {expected_sweep['name']}",
        )
    convergence = setup.get("convergence")
    _require(isinstance(convergence, Mapping) and convergence.get("schema") == "metaclaw.hfss_convergence_gate/1.0", "native convergence evidence is missing")
    deltas = convergence.get("delta_s_values")
    recomputed_streak = 0
    if isinstance(deltas, list):
        for value in reversed(deltas):
            if _finite(value) and float(value) <= expected_props["MaxDeltaS"]:
                recomputed_streak += 1
            else:
                break
    _require(
        convergence.get("criterion") == expected_props["MaxDeltaS"]
        and convergence.get("minimum_passes") == expected_props["MinimumPasses"]
        and convergence.get("minimum_converged_passes") == expected_props["MinimumConvergedPasses"]
        and convergence.get("maximum_passes") == expected_props["MaximumPasses"]
        and convergence.get("fresh_error_count") == 0
        and convergence.get("fresh_errors") == []
        and _normalized_status(convergence.get("raw_status")) in {"normal completion", "converged"}
        and _normalized_status(convergence.get("status")) in {"normal completion", "converged"}
        and isinstance(convergence.get("adaptive_passes"), int)
        and expected_props["MinimumPasses"]
        <= convergence["adaptive_passes"]
        <= expected_props["MaximumPasses"]
        and isinstance(deltas, list)
        and len(deltas) >= convergence["adaptive_passes"]
        and all(_finite(value) and float(value) >= 0.0 for value in deltas)
        and convergence.get("final_delta_s") == deltas[-1]
        and convergence.get("terminal_passing_streak") == recomputed_streak
        and convergence["terminal_passing_streak"]
        >= expected_props["MinimumConvergedPasses"]
        and convergence.get("reasons") == [],
        "native convergence values do not independently satisfy the setup policy",
    )


def _verify_checkpoint(
    run_root: Path,
    report: Mapping[str, Any],
    run_id: str,
    manifest_sha: str,
    runner_sha: str,
) -> dict[str, Any]:
    setup = report["setups"][0]
    embedded = setup.get("pre_solve_checkpoint")
    standalone, standalone_file = _read_yaml(
        run_root / "evidence" / "pre-solve-checkpoint.yaml", required_root=run_root
    )
    _require(embedded == standalone, "standalone and setup checkpoint evidence differ")
    checkpoint_path = run_root / "checkpoints" / "pre-solve.aedt"
    checkpoint_bytes, checkpoint_file = _stable_bytes(
        checkpoint_path, maximum_bytes=MAX_ARTIFACT_BYTES, required_root=run_root
    )
    project_path = run_root / "project" / "hydra-r3d.aedt"
    _require(
        standalone.get("schema") == CHECKPOINT_SCHEMA
        and standalone.get("accepted") is True
        and standalone.get("immutable_copy_verified") is True
        and standalone.get("run_id") == run_id
        and standalone.get("input_sha256") == manifest_sha
        and standalone.get("bound_input_manifest_sha256") == manifest_sha
        and standalone.get("runner_sha256") == runner_sha
        and _same_path(standalone.get("project_path", ""), project_path)
        and _same_path(standalone.get("checkpoint_path", ""), checkpoint_path)
        and standalone.get("checkpoint_sha256") == checkpoint_file["sha256"]
        and standalone.get("checkpoint_size_bytes") == checkpoint_file["size_bytes"]
        and standalone.get("project_sha256") == checkpoint_file["sha256"]
        and standalone.get("project_size_bytes") == checkpoint_file["size_bytes"],
        "pre-solve checkpoint bytes/binding drift",
    )
    _parse_utc(standalone.get("created_at"), "checkpoint")
    return {
        "record": standalone,
        "file": standalone_file,
        "checkpoint_file": checkpoint_file,
    }


def _safe_name(value: Any, max_length: int = 64) -> str:
    text = re.sub(r"[^A-Za-z0-9_]+", "_", str(value or "")).strip("_") or "metaclaw_item"
    if len(text) <= max_length:
        return text
    suffix = sha256(text.encode("utf-8")).hexdigest()[:10]
    return f"{text[: max_length - 11].rstrip('_')}_{suffix}"


def _expected_touchstone_names(simir: Mapping[str, Any]) -> list[str]:
    study = simir["studies"][0]
    result = []
    for index, output in enumerate(study.get("outputs", [])):
        if (
            isinstance(output, Mapping)
            and str(output.get("kind", "")).casefold() in {"s_parameters", "s_parameter", "sparameter", "sparameters"}
            and str(output.get("format", "")).casefold() == "touchstone"
        ):
            target = str(output.get("target") or output.get("properties", {}).get("target") or "network_parameters")
            result.append(
                f"{_safe_name(study.get('id'))}_{_safe_name(target)}_{index}.s2p"
            )
    return result


def _verify_release_and_batch(
    run_root: Path, report: Mapping[str, Any], run_id: str, transport: str
) -> None:
    ownership = report["process_ownership"]
    release = report.get("release_desktop")
    owned = ownership["owned_processes"]
    expected_states = {
        (item.get("process_id"), item.get("creation_time")) for item in owned
    }
    states = release.get("owned_process_states") if isinstance(release, Mapping) else None
    observed_states = {
        (item.get("process_id"), item.get("creation_time"))
        for item in states
        if isinstance(item, Mapping) and item.get("state") == "exited"
    } if isinstance(states, list) else set()
    _require(
        isinstance(release, Mapping)
        and release.get("run_id") == run_id
        and release.get("transport") == transport
        and release.get("attempted") is True
        and release.get("api_release_returned_true") is True
        and release.get("ownership_refresh_verified") is True
        and release.get("owned_processes_exit_verified") is True
        and release.get("grpc_listener_closed_verified") is True
        and release.get("transport_listener_close_verified") is True
        and release.get("com_release_quit_application_route_verified") is True
        and release.get("baseline_processes_untouched") is True
        and release.get("unexpected_new_processes") == []
        and release.get("post_grpc_listeners") == []
        and release.get("pre_release_owned_processes") == owned
        and release.get("success") is True
        and observed_states == expected_states,
        "owned AEDT release/exit evidence drift",
    )
    if transport == COM_TRANSPORT:
        native_pid = ownership.get("native_odesktop_process_id")
        phase = release.get("com_release_phase")
        _require(
            release.get("ownership_gate_accepted") is True
            and release.get("rejected_session_cleanup_authorized") is False
            and release.get("owned_process_exit_verified") is True
            and release.get("post_owned_tcp_listeners") == []
            and release.get("post_grpc_listeners") == []
            and release.get("release_owner_kind") == "desktop_session"
            and release.get("release_api")
            == "Desktop.release_desktop(close_projects=True, close_on_exit=True)"
            and release.get("close_projects_requested") is True
            and release.get("close_on_exit_requested") is True
            and release.get("close_desktop_requested") is None
            and release.get("com_release_use_multi_desktop") is True
            and isinstance(phase, Mapping)
            and phase.get("schema") == "metaclaw.hfss_dotnet_com_release_phase/1.0"
            and phase.get("accepted") is True
            and phase.get("run_id") == run_id
            and phase.get("transport_exception_policy_id")
            == EXACT_COM_RUNTIME_EXCEPTION_POLICY
            and phase.get("reason")
            == "enable_multi_desktop_for_quit_application_release"
            and phase.get("use_grpc_api") is False
            and phase.get("use_multi_desktop") is True
            and phase.get("release_api")
            == "Desktop.release_desktop(close_projects=True, close_on_exit=True)"
            and phase.get("public_desktop_machine_or_port_getters_read") is False,
            "COM release lacks exact owned-process/no-listener/quit-route proof",
        )
        _require(
            isinstance(native_pid, int) and not isinstance(native_pid, bool) and native_pid > 0,
            "COM release has no native Desktop PID binding",
        )
        _verify_com_desktop_registry(
            phase.get("registry_before"), native_pid, "COM release-before"
        )
        _verify_com_desktop_registry(
            phase.get("registry_after"), native_pid, "COM release-after"
        )
    else:
        _require(transport == GRPC_TRANSPORT, "unreviewed release transport")
    baseline_keys = {
        (item.get("process_id"), item.get("creation_time"))
        for item in ownership.get("baseline_aedt_processes", [])
        if isinstance(item, Mapping)
    }
    post = release.get("post_aedt_processes")
    post_keys = {
        (item.get("process_id"), item.get("creation_time"))
        for item in post
        if isinstance(item, Mapping) and item.get("identity_readable") is True
    } if isinstance(post, list) else set()
    _require(
        isinstance(post, list)
        and baseline_keys.issubset(post_keys)
        and expected_states.isdisjoint(post_keys),
        "post-release AEDT process inventory is not the exact restored baseline",
    )
    batch = report.get("native_batch_log")
    batch_path = run_root / "project" / "batch.log"
    raw, attestation = _stable_bytes(
        batch_path, maximum_bytes=4 * 1024 * 1024, required_root=run_root
    )
    text = raw.decode("utf-8", errors="replace")
    parsed_version = re.search(
        r"(?mi)^Ansys Electronics Desktop Version\s+([^,\r\n]+)", text
    )
    parsed_location = re.search(r"(?mi)^Location:\s*(.+?)\s*$", text)
    parsed_grpc_port = re.search(
        r"(?mi)GRPC server running on port:\s*(\d+)\b", text
    )
    _require(
        isinstance(batch, Mapping)
        and batch.get("schema") == "metaclaw.hfss_native_batch_log/1.0"
        and batch.get("run_id") == run_id
        and batch.get("accepted") is True
        and batch.get("identity_verified") is True
        and batch.get("transport") == transport
        and _same_path(batch.get("path", ""), batch_path)
        and batch.get("size_bytes") == attestation["size_bytes"]
        and batch.get("sha256") == attestation["sha256"]
        and batch.get("observed_version") == "2024.2.0"
        and os.path.normcase(str(batch.get("observed_location"))) == os.path.normcase(EXACT_AEDT_PATH)
        and batch.get("side_effects") == []
        and batch.get("external_side_effect_detected") is False
        and parsed_version is not None
        and parsed_version.group(1).strip() == "2024.2.0"
        and parsed_location is not None
        and os.path.normcase(parsed_location.group(1).strip())
        == os.path.normcase(EXACT_AEDT_PATH)
        and (
            (
                transport == GRPC_TRANSPORT
                and batch.get("observed_grpc_port") == ownership.get("grpc_port")
                and batch.get("grpc_server_log_entry_absent") is False
                and parsed_grpc_port is not None
                and int(parsed_grpc_port.group(1)) == ownership.get("grpc_port")
            )
            or (
                transport == COM_TRANSPORT
                and batch.get("observed_grpc_port") is None
                and batch.get("grpc_server_log_entry_absent") is True
                and parsed_grpc_port is None
                and ownership.get("no_grpc_listener_verified") is True
            )
        ),
        "native AEDT batch-log identity/side-effect evidence drift",
    )


def _verify_outputs(
    run_root: Path,
    report: Mapping[str, Any],
    case: Mapping[str, Any],
    run_id: str,
    manifest_sha: str,
    runner_sha: str,
) -> dict[str, Any]:
    output_path = run_root / "evidence" / "hfss-output-manifest.yaml"
    output, output_file = _read_yaml(output_path, required_root=run_root)
    _require(
        output.get("schema") == OUTPUT_MANIFEST_SCHEMA and output.get("encoding") == native_protocol.ENCODING
        and output.get("run_id") == run_id
        and output.get("bound_input_manifest_sha256") == manifest_sha
        and output.get("runner_sha256") == runner_sha
        and output.get("hydra_v2_design_binding")
        == report["bound_runtime"]["hydra_v2_design_binding"]
        and output.get("transport_exception_policy_id")
        == case["transport_exception_policy_id"]
        and output.get("transport") == case["transport"] == report.get("transport")
        and output.get("standard_production_compliant") is False,
        "HFSS output manifest run/runtime binding drift",
    )
    copied_keys = (
        "success",
        "status",
        "message",
        "input",
        "project",
        "simir_id",
        "stage",
        "project_created",
        "solver_api_completion_observed",
        "operational_completion_observed",
        "solver_execution_verified",
        "artifacts_verified",
        "convergence_verified",
        "license_checkout_verified",
        "result_semantics_verified",
        "solution_type",
        "model_units",
        "geometry_transforms",
        "geometry_readback",
        "geometry_booleans",
        "post_boolean_geometry_readback",
        "pec_boundaries",
        "port_excitations",
        "material_definitions",
        "mesh_refinements",
        "pre_union_mesh_selections",
        "native_mesh_readback",
        "mesh_policy_review",
        "setups",
        "frequency_sweeps",
        "release_desktop",
        "process_ownership",
        "native_batch_log",
        "aedt_transport_compatibility",
        "transport_policy",
        "transport_settings_restore",
        "com_import_probe",
        "com_operation_phase",
    )
    for key in copied_keys:
        _require(output.get(key) == report.get(key), f"output manifest/report cross-binding drift: {key}")
    selected_policy_key = (
        "com_transport_policy"
        if case["transport"] == COM_TRANSPORT
        else "grpc_transport_policy"
    )
    other_policy_key = (
        "grpc_transport_policy"
        if selected_policy_key == "com_transport_policy"
        else "com_transport_policy"
    )
    _require(
        output.get(selected_policy_key) == report.get(selected_policy_key)
        and output.get(other_policy_key, {}) == {}
        and report.get(other_policy_key) is None,
        "output manifest selected/nonselected transport-policy binding drift",
    )

    exports_root = run_root / "exports"
    artifacts = output.get("export_artifacts")
    _require(isinstance(artifacts, list) and artifacts, "output manifest has no export artifacts")
    retained_paths: list[Path] = []
    retained_relative: list[str] = []
    attestations: dict[str, dict[str, Any]] = {}
    for item in artifacts:
        _require(isinstance(item, Mapping), "export artifact record is malformed")
        relative = _safe_relative(item.get("relative_path"))
        path = exports_root.joinpath(*relative.parts)
        raw, attestation = _stable_bytes(
            path, maximum_bytes=MAX_ARTIFACT_BYTES, required_root=exports_root
        )
        _require(
            _same_path(item.get("path", ""), path)
            and item.get("sha256") == attestation["sha256"]
            and item.get("size_bytes") == attestation["size_bytes"],
            f"export artifact hash/path drift: {relative.as_posix()}",
        )
        retained_paths.append(path.resolve(strict=True))
        retained_relative.append(relative.as_posix())
        attestations[relative.as_posix()] = attestation
    _require(len(set(name.casefold() for name in retained_relative)) == len(retained_relative), "output manifest has duplicate export paths")
    actual_exports = {
        item.relative_to(exports_root).as_posix()
        for item in exports_root.rglob("*")
        if item.is_file()
    }
    _require(actual_exports == set(retained_relative), "exports directory contains stale or unmanifested files")
    reported_exports = report.get("exported_files")
    _require(
        isinstance(reported_exports, list)
        and len(reported_exports) == len(retained_paths)
        and len(
            {
                os.path.normcase(str(Path(item).resolve(strict=False)))
                for item in reported_exports
            }
        )
        == len(reported_exports)
        and {os.path.normcase(str(Path(item).resolve(strict=False))) for item in reported_exports}
        == {os.path.normcase(str(item)) for item in retained_paths},
        "runner export path roster differs from the hashed output manifest",
    )

    expected_touchstones = _expected_touchstone_names(case["simir"])
    touchstones = [
        exports_root / name for name in expected_touchstones
    ]
    _require(
        {path.name for path in retained_paths if path.suffix.casefold() == ".s2p"}
        == set(expected_touchstones)
        and all(path.resolve(strict=True) in retained_paths for path in touchstones),
        "manifest-declared Hydra Touchstone roster drift",
    )
    _require(
        not any(path.suffix.casefold().startswith(".s") and path.suffix.casefold() != ".s2p" for path in retained_paths),
        "non-two-port Touchstone export cannot enter Hydra promotion",
    )
    project_artifact = output.get("project_artifact")
    project_path = run_root / "project" / "hydra-r3d.aedt"
    _, project_file = _stable_bytes(
        project_path, maximum_bytes=MAX_ARTIFACT_BYTES, required_root=run_root
    )
    _require(
        isinstance(project_artifact, Mapping)
        and _same_path(project_artifact.get("path", ""), project_path)
        and project_artifact.get("sha256") == project_file["sha256"]
        and project_artifact.get("size_bytes") == project_file["size_bytes"],
        "post-solve native project artifact drift",
    )
    return {
        "record": output,
        "file": output_file,
        "touchstones": touchstones,
        "export_attestations": attestations,
        "project_file": project_file,
    }


@dataclass(frozen=True, slots=True)
class HydraBoundRunInspection:
    """An immutable summary returned only after all run-local gates recompute."""

    payload: Mapping[str, Any]
    touchstones: tuple[Path, ...]
    mesh_values_mm: Mapping[str, float]


def _inspect_hydra_bound_run_impl(run_root: str | Path) -> HydraBoundRunInspection:
    """Integrity-verify one solved Hydra run root without evaluating its RF mask.

    Interpolating diagnostic roots can pass this integrity inspection.  Their
    payload is marked ``promotion_eligible=False`` and the two-run promotion
    entry point will never send them to the electrical promotion evaluator.
    """

    requested = Path(run_root)
    _require(requested.is_absolute(), "Hydra run root must be absolute")
    _require(requested.exists() and requested.is_dir(), "Hydra run root is missing")
    _require(not _is_reparse(requested), "Hydra run root is symlink/reparse-backed")
    root = requested.resolve(strict=True)
    _scan_for_reparse_points(root)
    for name in ("bound-runtime", "evidence", "exports", "checkpoints", "project"):
        _require((root / name).is_dir() and not _is_reparse(root / name), f"Hydra run directory is missing: {name}")

    snapshot = _verify_snapshot(root)
    case = _verify_design_and_simir(snapshot)
    report_path = root / "evidence" / "hfss-run-report.yaml"
    report, report_file = _read_yaml(report_path, required_root=root)
    run_id = report.get("run_id")
    _require(
        report.get("schema") == RUN_REPORT_SCHEMA and report.get("encoding") == native_protocol.ENCODING
        and isinstance(run_id, str)
        and re.fullmatch(r"[A-Za-z0-9._:-]{1,128}", run_id) is not None
        and report.get("solve") is True
        # Solved runner reports omit ``preflight``; only the separate
        # preflight-report shape sets it to literal true.
        and report.get("preflight") is not True
        and report.get("version") == "2024.2"
        and isinstance(report.get("graphical"), bool)
        and report.get("success") is True
        and report.get("status") == "native_solve_verified_pending_result_semantics"
        and report.get("stage") == "native_solve_verified_pending_result_semantics"
        and report.get("transport") == case["transport"]
        and report.get("transport_exception_policy_id")
        == case["transport_exception_policy_id"]
        and report.get("standard_production_compliant") is False
        and report.get("exact_local_v242_base_transport_opt_in")
        is (case["transport"] == GRPC_TRANSPORT)
        and report.get("exact_local_v242_base_com_opt_in")
        is (case["transport"] == COM_TRANSPORT)
        and report.get("com_canary") is False
        and report.get("bound_input_manifest_sha256") == snapshot["manifest_sha256"]
        and _same_path(report.get("input", ""), root / "bound-runtime" / "hfss" / "simir_input.yaml")
        and _same_path(report.get("project", ""), root / "project" / "hydra-r3d.aedt"),
        "HFSS run report is not an exact successful bound solve",
    )
    _verify_report_bound_runtime(report, snapshot, case)
    path_gate = _verify_path_gate(root, report)
    authorization, authorization_file = _verify_authorization(
        root,
        run_id,
        snapshot["manifest_sha256"],
        case["transport_exception_policy_id"],
    )
    license_evidence = _verify_license(
        root,
        report,
        run_id,
        snapshot["manifest_sha256"],
        snapshot["files"]["hfss/runner.py"]["sha256"],
        authorization,
        case["transport_exception_policy_id"],
    )
    if case["transport"] == COM_TRANSPORT:
        _verify_com_import_probe(
            root,
            report,
            run_id,
            snapshot["manifest_sha256"],
            snapshot["files"]["hfss/runner.py"]["sha256"],
            authorization,
            license_evidence,
        )
    _verify_runtime_and_ownership(report, run_id, license_evidence, case)
    _verify_geometry_material_pec_ports(report, case)
    _verify_mesh_setup_convergence(report, case)
    checkpoint = _verify_checkpoint(
        root,
        report,
        run_id,
        snapshot["manifest_sha256"],
        snapshot["files"]["hfss/runner.py"]["sha256"],
    )
    _verify_release_and_batch(root, report, run_id, case["transport"])
    outputs = _verify_outputs(
        root,
        report,
        case,
        run_id,
        snapshot["manifest_sha256"],
        snapshot["files"]["hfss/runner.py"]["sha256"],
    )
    _require(
        report.get("project_created") is True
        and report.get("solver_api_completion_observed") is True
        and report.get("operational_completion_observed") is True
        and report.get("solver_execution_verified") is True
        and report.get("artifacts_verified") is True
        and report.get("convergence_verified") is True
        and report.get("license_checkout_verified") is True
        and report.get("result_semantics_verified") is False,
        "runner completion flags disagree with recomputed native evidence",
    )
    finished = _parse_utc(report.get("finished_at"), "runner finish")
    started = _parse_utc(report.get("started_at"), "runner start")
    _require(finished >= started, "runner finish precedes start")
    profile = case["profile"]
    promotion_eligible = profile == "production_discrete"
    touchstone_artifacts = []
    exports_root = root / "exports"
    for path in outputs["touchstones"]:
        relative = path.relative_to(exports_root).as_posix()
        attestation = outputs["export_attestations"][relative]
        touchstone_artifacts.append(
            {
                "path": str(path.resolve(strict=True)),
                "relative_path": relative,
                "sha256": attestation["sha256"],
                "size_bytes": attestation["size_bytes"],
            }
        )
    payload = {
        "schema": BOUND_RUN_INSPECTION_SCHEMA,
        "run_root": str(root),
        "run_id": run_id,
        "profile": profile,
        "transport": case["transport"],
        "transport_exception_policy_id": case["transport_exception_policy_id"],
        "integrity_verified": True,
        "native_solve_verified": True,
        "promotion_eligible": promotion_eligible,
        "nonpromotion_reason": (
            None
            if promotion_eligible
            else "Interpolating diagnostic profiles can be integrity-verified but never promoted."
        ),
        "bound_input_manifest_sha256": snapshot["manifest_sha256"],
        "runner_sha256": snapshot["files"]["hfss/runner.py"]["sha256"],
        "simir_sha256": case["simir_canonical_sha256"],
        "geometry_sha256": case["geometry_sha256"],
        "circuit_design_sha256": case["circuit_sha256"],
        "mesh_values_mm": dict(case["mesh_values_mm"]),
        "touchstone_paths": [str(path.resolve(strict=True)) for path in outputs["touchstones"]],
        "touchstone_artifacts": touchstone_artifacts,
        "evidence_files": {
            "run_report": report_file,
            "bound_manifest": snapshot["manifest_file"],
            "bootstrap": snapshot["bootstrap_file"],
            "path_budget": path_gate["file"],
            "authorization": authorization_file,
            "license_gate": license_evidence["file"],
            "checkpoint": checkpoint["file"],
            "checkpoint_project": checkpoint["checkpoint_file"],
            "output_manifest": outputs["file"],
            "native_project": outputs["project_file"],
        },
    }
    if case["transport"] == COM_TRANSPORT:
        _, com_probe_file = _read_yaml(
            root / "evidence" / "com-runtime-import-probe.yaml",
            required_root=root,
        )
        payload["evidence_files"]["com_import_probe"] = com_probe_file
    payload["encoding"] = ENCODING
    payload["inspection_sha256"] = artifact_identity(payload)
    return HydraBoundRunInspection(
        payload=payload,
        touchstones=tuple(outputs["touchstones"]),
        mesh_values_mm=dict(case["mesh_values_mm"]),
    )


def inspect_hydra_bound_run(run_root: str | Path) -> HydraBoundRunInspection:
    """Fail-closed public wrapper for one retained Hydra run root."""

    root = Path(run_root)
    if (root / "bound-runtime/bound-input-manifest.json").exists():
        raise HydraBoundEvidenceError("Original generation is integrity-only: use inspect_hydra_original_run; no current qualification")
    try:
        return _inspect_hydra_bound_run_impl(run_root)
    except HydraBoundEvidenceError:
        raise
    except (AttributeError, IndexError, KeyError, OSError, OverflowError, TypeError, ValueError) as exc:
        raise HydraBoundEvidenceError(
            f"malformed or unreadable Hydra bound evidence: {type(exc).__name__}: {exc}"
        ) from exc


def _evaluate_diagnostic_touchstone(
    path: Path, limits: HydraElectricalLimits
) -> dict[str, Any]:
    """Evaluate only the reviewed 101-point diagnostic grid.

    This intentionally does not call the production evaluator.  In particular,
    a 33 MHz Interpolating grid cannot substantiate the production passband
    spacing or 0.5 MHz transmission-zero sampling gates.
    """

    retained = _immutable_touchstone(path)
    frequencies = retained.pop("frequencies_hz")
    scattering = retained.pop("S")
    s11 = scattering[:, 0, 0]
    s12 = scattering[:, 0, 1]
    s21 = scattering[:, 1, 0]
    s22 = scattering[:, 1, 1]
    s11_db, s12_db, s21_db, s22_db = map(_db, (s11, s12, s21, s22))
    gates: list[dict[str, Any]] = []

    # Parsing the immutable artifact has already established ASCII Touchstone,
    # S-parameters, exactly two ports, finite values, and strict frequency
    # ordering.  Retain those concrete facts as a diagnostic gate rather than
    # accepting a producer assertion about them.
    gates.append(
        _gate(
            "diagnostic_immutable_two_port_touchstone",
            True,
            sha256=retained["sha256"],
            size_bytes=retained["size_bytes"],
            z0_ohm=retained["z0_ohm"],
            n_ports=2,
            finite_values=True,
            strictly_increasing_frequency=True,
        )
    )
    spacings = np.diff(frequencies)
    reviewed_spacing_hz = (limits.sweep_stop_hz - limits.sweep_start_hz) / 100.0
    reviewed_grid = bool(
        frequencies.size == 101
        and abs(float(frequencies[0]) - limits.sweep_start_hz) <= 1.0
        and abs(float(frequencies[-1]) - limits.sweep_stop_hz) <= 1.0
        and spacings.size == 100
        and float(np.max(np.abs(spacings - reviewed_spacing_hz))) <= 1.0
    )
    gates.append(
        _gate(
            "diagnostic_exact_101_point_interpolating_grid",
            reviewed_grid,
            observed_points=int(frequencies.size),
            observed_coverage_hz=[float(frequencies[0]), float(frequencies[-1])],
            expected_coverage_hz=[limits.sweep_start_hz, limits.sweep_stop_hz],
            expected_uniform_spacing_hz=reviewed_spacing_hz,
            maximum_spacing_error_hz=(
                float(np.max(np.abs(spacings - reviewed_spacing_hz)))
                if spacings.size
                else math.inf
            ),
        )
    )

    reciprocity = float(np.max(np.abs(s21 - s12)))
    gates.append(
        _gate(
            "diagnostic_reciprocity",
            reciprocity <= limits.reciprocity_max_abs,
            maximum_abs_error=reciprocity,
            tolerance=limits.reciprocity_max_abs,
        )
    )
    singular_values = np.linalg.svd(scattering, compute_uv=False)
    maximum_singular_value = float(np.max(singular_values))
    passivity_tolerance = 0.01
    gates.append(
        _gate(
            "diagnostic_passivity",
            maximum_singular_value <= 1.0 + passivity_tolerance,
            maximum_singular_value=maximum_singular_value,
            allowed_maximum=1.0 + passivity_tolerance,
        )
    )

    passband_mask = (
        (frequencies >= limits.passband_start_hz)
        & (frequencies <= limits.passband_stop_hz)
    )
    passband_indices = np.flatnonzero(passband_mask)
    _require(passband_indices.size >= 8, "diagnostic grid has too few passband samples")
    global_peak_index = int(np.argmax(np.abs(s21)))
    peak_frequency = float(frequencies[global_peak_index])
    peak_s21_db = float(s21_db[global_peak_index])
    center_index = _nearest_index(frequencies, limits.center_hz)
    center_frequency = float(frequencies[center_index])
    center_s21_db = float(s21_db[center_index])
    worst_s11_db = float(np.max(s11_db[passband_mask]))
    worst_s22_db = float(np.max(s22_db[passband_mask]))
    worst_return_loss_db = -max(worst_s11_db, worst_s22_db)
    coarse_location_passed = bool(
        limits.passband_start_hz <= peak_frequency <= limits.passband_stop_hz
    )
    gates.append(
        _gate(
            "diagnostic_coarse_passband_location",
            coarse_location_passed,
            peak_frequency_hz=peak_frequency,
            reviewed_passband_hz=[
                limits.passband_start_hz,
                limits.passband_stop_hz,
            ],
        )
    )
    gates.append(
        _gate(
            "diagnostic_coarse_peak_and_center_transmission",
            peak_s21_db >= -3.0
            and abs(center_frequency - limits.center_hz)
            <= reviewed_spacing_hz / 2.0 + 1.0
            and center_s21_db >= -3.0,
            peak_s21_db=peak_s21_db,
            center_sample_frequency_hz=center_frequency,
            center_offset_hz=abs(center_frequency - limits.center_hz),
            center_s21_db=center_s21_db,
            diagnostic_minimum_db=-3.0,
        )
    )
    gates.append(
        _gate(
            "diagnostic_coarse_worst_return_loss",
            worst_return_loss_db >= 8.0,
            worst_s11_db=worst_s11_db,
            worst_s22_db=worst_s22_db,
            worst_return_loss_db=worst_return_loss_db,
            diagnostic_minimum_return_loss_db=8.0,
        )
    )

    # These are nearest coarse minima only.  They carry no zero-frequency or
    # notch-depth pass/fail claim because the reviewed diagnostic spacing is
    # orders of magnitude coarser than the production notch grid.
    diagnostic_window_hz = 2.5 * reviewed_spacing_hz
    minima: list[dict[str, Any]] = []
    for target in limits.zero_targets_hz:
        mask = np.abs(frequencies - target) <= diagnostic_window_hz
        indices = np.flatnonzero(mask)
        _require(indices.size >= 3, "diagnostic zero window has fewer than three samples")
        found_index = int(indices[int(np.argmin(s21_db[mask]))])
        minima.append(
            {
                "target_hz": float(target),
                "window_half_width_hz": diagnostic_window_hz,
                "sample_count": int(indices.size),
                "nearest_coarse_minimum_hz": float(frequencies[found_index]),
                "offset_hz": abs(float(frequencies[found_index]) - float(target)),
                "s21_db": float(s21_db[found_index]),
                "production_zero_frequency_verified": False,
                "production_notch_depth_verified": False,
            }
        )
    gates.append(
        _gate(
            "diagnostic_four_coarse_minima_present",
            len(minima) == 4,
            coarse_minima=minima,
            production_notch_gate_applied=False,
        )
    )

    target_response = three_path_sparameters(
        synthesize_hydra6(), frequencies, limits.center_hz, limits.bandwidth_hz
    )
    target = np.empty_like(scattering)
    target[:, 0, 0] = target_response["S11"]
    target[:, 0, 1] = target_response["S12"]
    target[:, 1, 0] = target_response["S21"]
    target[:, 1, 1] = target_response["S22"]
    phase_fit = _deembed_wr90_and_fit_modal_phase_gauge(
        frequencies,
        scattering,
        target,
        passband_mask,
        port1_length_mm=limits.port1_wr90_deembed_length_mm,
        port2_length_mm=limits.port2_wr90_deembed_length_mm,
        broad_dimension_mm=limits.wr90_broad_dimension_mm,
    )
    diagnostic_complex_tolerance = 0.20
    gates.append(
        _gate(
            "diagnostic_complex_circuit_error_after_fixed_wr90_deembed_and_modal_gauge",
            phase_fit["optimizer_success"]
            and phase_fit["max_complex_error"] <= diagnostic_complex_tolerance,
            **phase_fit,
            diagnostic_tolerance=diagnostic_complex_tolerance,
            production_tolerance_applied=False,
        )
    )
    result = {
        "schema": BOUND_DIAGNOSTIC_SCHEMA,
        "scope": "integrity_bound_101_point_interpolating_geometry_iteration_only",
        "artifact": retained,
        "limits": limits.to_payload(),
        "gates": gates,
        "metrics": {
            "peak_frequency_hz": peak_frequency,
            "peak_s21_db": peak_s21_db,
            "center_sample_frequency_hz": center_frequency,
            "center_s21_db": center_s21_db,
            "worst_passband_s11_db": worst_s11_db,
            "worst_passband_s22_db": worst_s22_db,
            "worst_return_loss_db": worst_return_loss_db,
            "reciprocity_max_abs_error": reciprocity,
            "maximum_singular_value": maximum_singular_value,
            "coarse_minima": minima,
            "complex_target_phase_fit": phase_fit,
        },
        "diagnostic_checks_passed": all(item["passed"] for item in gates),
        "passed": all(item["passed"] for item in gates),
        "promotion_eligible": False,
        "fullwave_validated": False,
        "validation_class": "nonpromoting_interpolating_geometry_diagnostic",
        "production_spacing_gates_applied": False,
        "production_notch_gates_applied": False,
    }
    result["encoding"] = ENCODING
    result["diagnostic_sha256"] = artifact_identity(result)
    return result


def evaluate_hydra_bound_diagnostic_run(
    run_root: str | Path,
    *,
    limits: HydraElectricalLimits | None = None,
) -> dict[str, Any]:
    """Integrity-verify and evaluate one non-promoting Hydra diagnostic run."""

    inspection = inspect_hydra_bound_run(run_root)
    payload = dict(inspection.payload)
    _require(
        payload.get("profile") == "diagnostic_interpolating"
        and payload.get("promotion_eligible") is False
        and len(inspection.touchstones) == 1,
        "diagnostic evaluator requires the sole reviewed Interpolating Touchstone",
    )
    chosen = canonical_hydra_limits() if limits is None else limits
    _require(
        chosen == canonical_hydra_limits(),
        "diagnostic limits must equal the canonical Hydra review contract",
    )
    result = _evaluate_diagnostic_touchstone(
        inspection.touchstones[0],
        chosen,
    )
    declared = payload["touchstone_artifacts"]
    _require(
        len(declared) == 1
        and _same_path(declared[0].get("path", ""), result["artifact"]["path"])
        and declared[0].get("sha256") == result["artifact"]["sha256"]
        and declared[0].get("size_bytes") == result["artifact"]["size_bytes"],
        "diagnostic parser artifact no longer matches the bound output manifest",
    )
    result["bound_run"] = payload
    result["encoding"] = ENCODING
    result["bound_diagnostic_sha256"] = artifact_identity(result)
    return result


def _mesh_stability_gate(
    nominal: Mapping[str, Any],
    fine: Mapping[str, Any],
    limits: HydraElectricalLimits,
) -> dict[str, Any]:
    nominal_metrics = nominal["metrics"]
    fine_metrics = fine["metrics"]
    nominal_notches = nominal_metrics.get("notches", [])
    fine_notches = fine_metrics.get("notches", [])
    zero_shifts = [
        abs(float(left["found_hz"]) - float(right["found_hz"]))
        for left, right in zip(nominal_notches, fine_notches)
    ]
    metric_names = (
        "worst_passband_s11_db",
        "worst_passband_s22_db",
        "worst_passband_s21_db",
        "worst_passband_s12_db",
    )
    metric_shifts = {
        name: abs(float(nominal_metrics[name]) - float(fine_metrics[name]))
        for name in metric_names
    }
    passed = bool(
        nominal.get("passed") is True
        and fine.get("passed") is True
        and len(zero_shifts) == 4
        and max(zero_shifts) <= limits.fine_zero_shift_max_hz
        and max(metric_shifts.values()) <= limits.fine_metric_shift_max_db
    )
    return _gate(
        "independent_fine_mesh_stability",
        passed,
        zero_frequency_shifts_hz=zero_shifts,
        allowed_zero_shift_hz=limits.fine_zero_shift_max_hz,
        passband_metric_shifts_db=metric_shifts,
        allowed_metric_shift_db=limits.fine_metric_shift_max_db,
    )


def verify_hydra_bound_fullwave_runs(
    nominal_run_root: str | Path,
    fine_run_root: str | Path,
    *,
    limits: HydraElectricalLimits | None = None,
) -> dict[str, Any]:
    """Promote two filesystem-bound production solves or fail closed.

    Structural/tamper/path failures raise :class:`HydraBoundEvidenceError`.
    Structurally valid simulations that miss an RF or mesh-stability threshold
    return a normal result with ``passed=False``.
    """

    _require(
        not _same_path(nominal_run_root, fine_run_root),
        "nominal and fine solves use the same run root",
    )
    nominal = inspect_hydra_bound_run(nominal_run_root)
    fine = inspect_hydra_bound_run(fine_run_root)
    nominal_payload = dict(nominal.payload)
    fine_payload = dict(fine.payload)
    _require(nominal_payload["run_id"] != fine_payload["run_id"], "nominal and fine solve IDs are identical")
    _require(
        nominal_payload["bound_input_manifest_sha256"]
        != fine_payload["bound_input_manifest_sha256"],
        "nominal and fine bound-input manifests are identical",
    )
    _require(
        nominal_payload["geometry_sha256"] == fine_payload["geometry_sha256"]
        and nominal_payload["circuit_design_sha256"]
        == fine_payload["circuit_design_sha256"],
        "nominal and fine runs do not solve the same Hydra design",
    )
    _require(
        nominal_payload["transport"] == fine_payload["transport"]
        and nominal_payload["transport_exception_policy_id"]
        == fine_payload["transport_exception_policy_id"],
        "nominal and fine runs use different AEDT transport exceptions",
    )

    profiles_pass = bool(
        nominal_payload["promotion_eligible"] is True
        and fine_payload["promotion_eligible"] is True
        and nominal_payload["profile"] == fine_payload["profile"] == "production_discrete"
    )
    nominal_mesh = nominal.mesh_values_mm
    fine_mesh = fine.mesh_values_mm
    same_mesh_roster = set(nominal_mesh) == set(fine_mesh)
    stricter = bool(
        same_mesh_roster
        and nominal_mesh
        and all(float(fine_mesh[name]) < float(nominal_mesh[name]) for name in nominal_mesh)
    )
    gates = [
        _gate(
            "production_discrete_profiles",
            profiles_pass,
            nominal_profile=nominal_payload["profile"],
            fine_profile=fine_payload["profile"],
        ),
        _gate(
            "independent_run_and_manifest_identity",
            True,
            nominal_run_id=nominal_payload["run_id"],
            fine_run_id=fine_payload["run_id"],
            nominal_manifest_sha256=nominal_payload["bound_input_manifest_sha256"],
            fine_manifest_sha256=fine_payload["bound_input_manifest_sha256"],
        ),
        _gate(
            "fine_mesh_strictly_tighter_for_every_operation",
            stricter,
            same_mesh_roster=same_mesh_roster,
            nominal_mesh_values_mm=dict(nominal_mesh),
            fine_mesh_values_mm=dict(fine_mesh),
        ),
    ]

    chosen = canonical_hydra_limits() if limits is None else limits
    _require(
        chosen == canonical_hydra_limits(),
        "production electrical limits must equal the canonical Hydra review contract",
    )
    nominal_electrical = None
    fine_electrical = None
    if profiles_pass:
        nominal_electrical = evaluate_hydra_touchstone(
            list(nominal.touchstones), limits=chosen, ideal_pec=True
        )
        fine_electrical = evaluate_hydra_touchstone(
            list(fine.touchstones), limits=chosen, ideal_pec=True
        )
        for label, payload, electrical in (
            ("nominal", nominal_payload, nominal_electrical),
            ("fine", fine_payload, fine_electrical),
        ):
            declared = {
                os.path.normcase(str(Path(item["path"]).resolve(strict=False))): (
                    item["sha256"],
                    item["size_bytes"],
                )
                for item in payload["touchstone_artifacts"]
            }
            evaluated = {
                os.path.normcase(
                    str(Path(item["path"]).resolve(strict=False))
                ): (item["sha256"], item["size_bytes"])
                for item in electrical["artifact"]["members"]
            }
            _require(
                evaluated == declared,
                f"{label} electrical parser artifacts no longer match the bound output manifest",
            )
        gates.extend(
            [
                _gate(
                    "nominal_production_electrical_mask",
                    nominal_electrical["passed"],
                    bundle_sha256=nominal_electrical["artifact"]["bundle_sha256"],
                ),
                _gate(
                    "fine_production_electrical_mask",
                    fine_electrical["passed"],
                    bundle_sha256=fine_electrical["artifact"]["bundle_sha256"],
                ),
                _mesh_stability_gate(nominal_electrical, fine_electrical, chosen),
            ]
        )
    else:
        gates.extend(
            [
                _gate(
                    "nominal_production_electrical_mask",
                    False,
                    reason="diagnostic/interpolating evidence is integrity-only",
                ),
                _gate(
                    "fine_production_electrical_mask",
                    False,
                    reason="diagnostic/interpolating evidence is integrity-only",
                ),
                _gate(
                    "independent_fine_mesh_stability",
                    False,
                    reason="production electrical responses were not eligible for evaluation",
                ),
            ]
        )

    passed = all(item["passed"] for item in gates)
    result = {
        "schema": BOUND_VERIFICATION_SCHEMA,
        "scope": "exact_hash_bound_ideal_pec_hydra_v2_fullwave_model",
        "nominal_run": nominal_payload,
        "fine_run": fine_payload,
        "limits": chosen.to_payload(),
        "nominal_electrical": nominal_electrical,
        "fine_electrical": fine_electrical,
        "gates": gates,
        "passed": passed,
        "fullwave_validated": passed,
        "validation_class": (
            "exact_current_machine_v242_base_bound_ideal_pec_fullwave_validated"
            if passed
            else "not_validated"
        ),
        "standard_v242_transport_compliant": False,
        "engineering_loss_validated": False,
        "fabricated_hardware_validated": False,
        "nonclaims": [
            (
                "The exact local AEDT 2024.2.0.1 exception is nonstandard and is not "
                "2024.2 transport compliance."
            ),
            "Finite conductivity, roughness, seams, tolerance/yield, fabrication, and measurement remain unvalidated.",
        ],
    }
    result["encoding"] = ENCODING
    result["verification_sha256"] = artifact_identity(result)
    return result


# Descriptive alias for callers that name the nominal/fine evidence pair rather
# than the HFSS workflow.
verify_hydra_r3d_bound_evidence = verify_hydra_bound_fullwave_runs


__all__ = [
    "BOUND_DIAGNOSTIC_SCHEMA",
    "BOUND_RUN_INSPECTION_SCHEMA",
    "BOUND_VERIFICATION_SCHEMA",
    "HydraBoundEvidenceError",
    "HydraBoundRunInspection",
    "evaluate_hydra_bound_diagnostic_run",
    "inspect_hydra_bound_run",
    "verify_hydra_bound_fullwave_runs",
    "verify_hydra_r3d_bound_evidence",
]


def inspect_hydra_original_run(run_root: str | Path) -> dict[str, Any]:
    """Inspect original file bindings only; never reuse its authority or verdict."""
    from .hydra_r3d_legacy import inspect_original_bound_run
    return inspect_original_bound_run(Path(run_root))
